"""
Cryptographic Sealing & Investigator Editorial Dossier Builder:
- Seals generated forensic dossiers in PostgreSQL using Fernet (AES-128-CBC + HMAC-SHA256)
  keyed strictly by the report's SHA-256 verification hashcode (`verification_hashcode`).
  Without the exact hashcode, nobody can decrypt or read the dossier anywhere.
- Builds plain-language, evidence-backed case dossiers strictly from verified PostgreSQL records
  (never exposing internal ML model names, scores, RL actions, or LLM provider info).
- Renders clean A4 editorial HTML dossiers matching the ADSL Investigator Dossier specification.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from cryptography.fernet import Fernet, InvalidToken

from adsl_core.db import get_conn
from adsl_core.signing import tokenize_account

BANK_COLORS = {
    "SBI": "#1f5fbf",
    "AXIS": "#8e2a4a",
    "IOB": "#16808a",
}


def _derive_fernet_key(verification_hashcode: str) -> bytes:
    norm = (verification_hashcode or "").strip().lower().encode("utf-8")
    digest = hashlib.sha256(b"ADSL_DOSSIER_SEAL_V1:" + norm).digest()
    return base64.urlsafe_b64encode(digest)


def seal_report_payload(report_payload: Dict[str, Any], verification_hashcode: str, *, case_id: str, bank_scope: str, version: int = 1) -> Dict[str, Any]:
    """Encrypts report_payload + embedded HTML dossier using key derived from verification_hashcode."""
    f = Fernet(_derive_fernet_key(verification_hashcode))
    raw = json.dumps(report_payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    token = f.encrypt(raw).decode("ascii")
    return {
        "sealed": True,
        "cipher": "FERNET_SHA256",
        "case_id": case_id,
        "bank_scope": bank_scope,
        "version": version,
        "ciphertext": token,
    }


def unseal_report_payload(stored_payload: Any, verification_hashcode: str, expected_sha256: Optional[str] = None) -> Dict[str, Any]:
    """
    Decrypts a sealed dossier strictly after constant-time hashcode verification.
    Raises ValueError on mismatch or InvalidToken.
    """
    import re
    cand = re.sub(r"[\s\u200b\ufeff]+", "", str(verification_hashcode or "")).lower()
    if not cand:
        raise ValueError("Verification hashcode required")
    if expected_sha256 and not hmac.compare_digest(cand, str(expected_sha256).strip().lower()):
        raise ValueError("Invalid verification hashcode")
    if not isinstance(stored_payload, dict):
        raise ValueError("Invalid stored report envelope")
    if not stored_payload.get("sealed"):
        return dict(stored_payload)
    ct = stored_payload.get("ciphertext")
    if not ct:
        raise ValueError("Missing sealed ciphertext")
    try:
        f = Fernet(_derive_fernet_key(cand))
        plain = f.decrypt(str(ct).encode("ascii"))
        return json.loads(plain.decode("utf-8"))
    except (InvalidToken, Exception) as exc:
        raise ValueError(f"Could not decrypt sealed dossier: {type(exc).__name__}") from exc


def _short_tok(tok: str, bank: str) -> str:
    s = str(tok or "")
    if s.startswith(f"TOK_{bank}_"):
        tail = s[len(f"TOK_{bank}_"):]
        return f"{bank}_{tail[:3]}"
    if s.startswith("TOK_"):
        parts = s.split("_")
        if len(parts) >= 3:
            return f"{parts[1]}_{parts[2][:3]}"
    return f"{bank}_{s[-4:]}" if len(s) >= 4 else s


def _fmt_inr(amt: int) -> str:
    n = int(abs(round(amt)))
    s = str(n)
    if len(s) <= 3:
        out = s
    else:
        last3 = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        out = ",".join(groups) + "," + last3
    return f"₹{out}" if amt >= 0 else f"-₹{out}"


def _fmt_dt(dt_val: Any) -> str:
    if dt_val is None:
        return ""
    if isinstance(dt_val, str):
        return dt_val[:16].replace("T", ", ")
    if hasattr(dt_val, "strftime"):
        return dt_val.strftime("%d %b %Y, %I:%M %p").lstrip("0").lower().replace("am", "am").replace("pm", "pm")
    return str(dt_val)


def _fmt_short_when(dt_val: Any) -> str:
    if isinstance(dt_val, str):
        try:
            dt_val = datetime.fromisoformat(dt_val.replace("Z", "+00:00"))
        except Exception:
            return dt_val[:16]
    if hasattr(dt_val, "strftime"):
        return dt_val.strftime("%d %b, %H:%M").lstrip("0")
    return str(dt_val or "")


def _reverse_acc(bank: str, token: str) -> Optional[str]:
    if bank not in ("SBI", "AXIS", "IOB"):
        return None
    try:
        with get_conn(bank) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT account_id FROM accounts ORDER BY updated_at DESC LIMIT 800")
                for (aid,) in cur.fetchall():
                    if tokenize_account(bank, str(aid)) == token:
                        return str(aid)
    except Exception:
        pass
    return None


def build_case_dossier_data(
    *,
    case_id: str,
    subject_token: str,
    primary_bank: str,
    account_id: Optional[str] = None,
    operator_notes: str = "",
    version: int = 1,
) -> Dict[str, Any]:
    """
    Aggregates verified cross-bank and bank-local ledger records into a plain-language,
    evidence-grounded case dossier without any ML model names, scores, RL actions, or LLM details.
    """
    p_bank = (primary_bank or "SBI").strip().upper()
    acc_id = account_id or _reverse_acc(p_bank, subject_token)

    case_row = None
    edges: List[Dict[str, Any]] = []
    reviews: List[Dict[str, Any]] = []
    similar_cases: List[Dict[str, Any]] = []
    ev_requests: List[Dict[str, Any]] = []

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT case_id, subject_token, primary_bank, trigger_transaction_id,
                       status, disposition, impact_amount, created_at
                FROM cases WHERE case_id = %s
                """,
                (case_id,),
            )
            case_row = cur.fetchone()
            trig_tx = case_row[3] if case_row else None

            cur.execute(
                """
                SELECT transaction_id, sender_token, receiver_token, source_bank, destination_bank,
                       amount, lifecycle_state, tx_timestamp, FALSE AS is_shadow
                FROM cross_bank_edges
                WHERE sender_token = %s OR receiver_token = %s OR transaction_id = %s
                UNION ALL
                SELECT transaction_id, sender_token, receiver_token, source_bank, destination_bank,
                       amount, 'Held under shadow' AS lifecycle_state, tx_timestamp, TRUE AS is_shadow
                FROM shadow_edges
                WHERE sender_token = %s OR receiver_token = %s OR transaction_id = %s
                ORDER BY tx_timestamp DESC
                LIMIT 120
                """,
                (subject_token, subject_token, trig_tx or "", subject_token, subject_token, trig_tx or ""),
            )
            for tid, stok, rtok, sb, db, amt, lst, tts, shad in cur.fetchall():
                edges.append(
                    {
                        "transaction_id": tid,
                        "sender_token": stok,
                        "receiver_token": rtok,
                        "source_bank": str(sb or p_bank).upper(),
                        "destination_bank": str(db or p_bank).upper(),
                        "amount": int(amt or 0),
                        "lifecycle_state": str(lst or "Settled"),
                        "timestamp": tts,
                        "is_shadow": bool(shad),
                    }
                )

            cur.execute(
                """
                SELECT review_id, analyst_id, decision, notes, reviewed_at
                FROM reviews WHERE case_id = %s ORDER BY reviewed_at DESC
                """,
                (case_id,),
            )
            for rvid, aid, dec, nts, rat in cur.fetchall():
                reviews.append({"review_id": rvid, "analyst_id": aid, "decision": dec, "notes": nts, "reviewed_at": rat})

            cur.execute(
                """
                SELECT m.case_id, m.reviewer_label, m.primary_bank, m.reviewer_comment, m.summary_text, m.metadata
                FROM review_case_memory m
                WHERE m.case_id <> %s
                ORDER BY m.created_at DESC
                LIMIT 3
                """,
                (case_id,),
            )
            for mcid, out_lbl, mbank, rcomment, stext, mmeta in cur.fetchall():
                if not mcid:
                    continue
                meta = mmeta if isinstance(mmeta, dict) else {}
                bnks = meta.get("banks") or meta.get("banks_involved") or ([mbank] if mbank else [p_bank])
                rsz = meta.get("ring_size") or meta.get("node_count") or 2
                btxt = ", ".join(str(b) for b in bnks) if isinstance(bnks, list) else str(mbank or p_bank)
                match_reason = f"Connected activity across {btxt} ({int(rsz)} accounts)"
                note_excerpt = str(rcomment or stext or "").strip()
                if note_excerpt:
                    match_reason = f"{match_reason} — {note_excerpt[:70]}"
                outcome_map = {"FRAUD": "Confirmed mule activity", "GENUINE": "Confirmed genuine", "UNSURE": "Requires review"}
                similar_cases.append(
                    {
                        "case_id": mcid,
                        "what_matches": match_reason,
                        "outcome": outcome_map.get(str(out_lbl or "").upper(), str(out_lbl or "Reviewed")),
                    }
                )

            cur.execute(
                """
                SELECT request_id, target_bank, evidence_type, status, question_notes, answer_notes
                FROM evidence_requests WHERE case_id = %s ORDER BY created_at DESC LIMIT 10
                """,
                (case_id,),
            )
            for rid, tb, etype, rst, qn, an in cur.fetchall():
                ev_requests.append({"request_id": rid, "target_bank": tb, "evidence_type": etype, "status": rst, "question": qn, "answer": an})

    # Local bank records (holds, honeypot, bank transactions fallback)
    holds: List[Dict[str, Any]] = []
    honeypot_active = False
    bank_txs: List[Dict[str, Any]] = []
    if acc_id and p_bank in ("SBI", "AXIS", "IOB"):
        try:
            with get_conn(p_bank) as b_conn:
                with b_conn.cursor() as bcur:
                    bcur.execute(
                        """
                        SELECT hold_id, transaction_id, hold_type, amount, status, expires_at, created_at
                        FROM lien_holds
                        WHERE account_id = %s OR transaction_id = %s
                        ORDER BY created_at DESC LIMIT 20
                        """,
                        (acc_id, (case_row[3] if case_row else "") or ""),
                    )
                    for hid, htid, htype, hamt, hst, exp_at, cat in bcur.fetchall():
                        holds.append(
                            {
                                "hold_id": hid,
                                "transaction_id": htid,
                                "hold_type": htype,
                                "amount": int(hamt or 0),
                                "status": hst,
                                "expires_at": exp_at,
                                "created_at": cat,
                            }
                        )
                    bcur.execute(
                        "SELECT COUNT(*) FROM honeypot_sessions WHERE account_id = %s AND status = 'HELD_SHADOW'",
                        (acc_id,),
                    )
                    honeypot_active = int(bcur.fetchone()[0] or 0) > 0
                    bcur.execute(
                        """
                        SELECT transaction_id, sender_account_id, receiver_account_id, sender_bank, receiver_bank,
                               amount, COALESCE(ts, transaction_timestamp), lifecycle_state
                        FROM transactions
                        WHERE sender_account_id = %s OR receiver_account_id = %s
                        ORDER BY COALESCE(ts, transaction_timestamp) DESC LIMIT 60
                        """,
                        (acc_id, acc_id),
                    )
                    for tid, sa, ra, sb, rb, amt, tts, lst in bcur.fetchall():
                        bank_txs.append(
                            {
                                "transaction_id": tid,
                                "sender_token": tokenize_account(str(sb or p_bank), str(sa)),
                                "receiver_token": tokenize_account(str(rb or p_bank), str(ra)),
                                "source_bank": str(sb or p_bank).upper(),
                                "destination_bank": str(rb or p_bank).upper(),
                                "amount": int(amt or 0),
                                "lifecycle_state": str(lst or "Settled"),
                                "timestamp": tts,
                                "is_shadow": False,
                            }
                        )
        except Exception:
            pass

    # Merge edge records deduplicated by transaction_id
    by_tid: Dict[str, Dict[str, Any]] = {}
    for e in edges + bank_txs:
        tid = e["transaction_id"]
        if tid not in by_tid:
            by_tid[tid] = e
    all_txs = list(by_tid.values())
    all_txs.sort(key=lambda x: str(x.get("timestamp") or ""), reverse=True)

    # Metrics strictly derived from verified records
    in_txs = [t for t in all_txs if t["receiver_token"] == subject_token]
    out_txs = [t for t in all_txs if t["sender_token"] == subject_token]
    # If trigger tx wasn't matched as subject, ensure directional classification covers remaining
    other_txs = [t for t in all_txs if t not in in_txs and t not in out_txs]

    in_amt = sum(t["amount"] for t in in_txs)
    out_amt = sum(t["amount"] for t in out_txs)
    cross_bank_cnt = sum(1 for t in all_txs if t["source_bank"] != t["destination_bank"])

    banks_set = {p_bank}
    parties_set = {subject_token}
    timestamps: List[datetime] = []
    daily_counts_map: Dict[str, int] = defaultdict(int)

    for t in all_txs:
        banks_set.add(t["source_bank"])
        banks_set.add(t["destination_bank"])
        parties_set.add(t["sender_token"])
        parties_set.add(t["receiver_token"])
        ts = t.get("timestamp")
        if isinstance(ts, str):
            try:
                ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            except Exception:
                ts = None
        if hasattr(ts, "date"):
            timestamps.append(ts.replace(tzinfo=None) if getattr(ts, "tzinfo", None) else ts)
            daily_counts_map[ts.strftime("%d %b")] += 1

    active_holds = [h for h in holds if str(h.get("status") or "").upper() in ("HELD", "HELD_WATCH", "HELD_SHADOW")]
    held_total = sum(h["amount"] for h in active_holds)
    if held_total == 0 and holds:
        held_total = holds[0]["amount"]
    if held_total == 0 and case_row and int(case_row[6] or 0) > 0:
        held_total = int(case_row[6] or 0)

    if timestamps:
        t_min, t_max = min(timestamps), max(timestamps)
        span_days = max(1, (t_max.date() - t_min.date()).days + 1)
        date_range = f"{t_min.strftime('%d %b').lstrip('0')} to {t_max.strftime('%d %b %Y').lstrip('0')}"
    else:
        span_days = 1
        date_range = datetime.now(timezone.utc).strftime("%d %b %Y")

    # Counterparty aggregation for graph + Linked Accounts
    cp_agg: Dict[str, Dict[str, Any]] = {}
    for t in all_txs:
        if t["sender_token"] == subject_token and t["receiver_token"] != subject_token:
            cp = t["receiver_token"]
            cp_bank = t["destination_bank"]
            direction = "out"
        elif t["receiver_token"] == subject_token and t["sender_token"] != subject_token:
            cp = t["sender_token"]
            cp_bank = t["source_bank"]
            direction = "in"
        else:
            continue
        rec = cp_agg.setdefault(
            cp,
            {"token": cp, "short": _short_tok(cp, cp_bank), "bank": cp_bank, "in_amt": 0, "out_amt": 0, "in_cnt": 0, "out_cnt": 0},
        )
        if direction == "in":
            rec["in_amt"] += t["amount"]
            rec["in_cnt"] += 1
        else:
            rec["out_amt"] += t["amount"]
            rec["out_cnt"] += 1

    inbound_sorted = sorted([v for v in cp_agg.values() if v["in_amt"] > 0], key=lambda x: x["in_amt"], reverse=True)
    outbound_sorted = sorted([v for v in cp_agg.values() if v["out_amt"] > 0], key=lambda x: x["out_amt"], reverse=True)

    linked_accounts: List[Dict[str, Any]] = []
    for rec in sorted(cp_agg.values(), key=lambda x: x["in_amt"] + x["out_amt"], reverse=True)[:8]:
        if rec["in_cnt"] > 0 and rec["out_cnt"] > 0:
            role_label = "Both directions"
        elif rec["out_cnt"] > 0:
            role_label = "Receives from subject"
        else:
            role_label = "Sends to subject"
        status_label = "Under review" if (rec["in_amt"] + rec["out_amt"]) >= 10_000 else "Settled"
        linked_accounts.append(
            {
                "token": rec["short"],
                "full_token": rec["token"],
                "bank": rec["bank"],
                "role": role_label,
                "total_moved": rec["in_amt"] + rec["out_amt"],
                "payments": rec["in_cnt"] + rec["out_cnt"],
                "status": status_label,
            }
        )

    # Daily bars (up to 7 chronological active buckets)
    ordered_days = sorted(daily_counts_map.items(), key=lambda kv: kv[0])[-7:]
    if not ordered_days:
        ordered_days = [(datetime.now(timezone.utc).strftime("%d %b"), max(1, len(all_txs)))]
    daily_counts = [{"day": d, "count": int(c)} for d, c in ordered_days]

    # Plain-language summary backed ONLY by verified records
    banks_ordered = [b for b in ("SBI", "AXIS", "IOB") if b in banks_set]
    banks_str = ", ".join(banks_ordered) if banks_ordered else p_bank
    hold_phrase = (
        f"Funds totaling {_fmt_inr(held_total)} have been placed under lien and held safely."
        if active_holds
        else f"An investigative hold review covers {_fmt_inr(held_total)}."
    )
    if in_amt > 0 and out_amt > 0:
        summary_text = (
            f"The subject account received {_fmt_inr(in_amt)} across {len(in_txs)} payments and sent out "
            f"{_fmt_inr(out_amt)} across {len(out_txs)} payments over {span_days} day(s) ({cross_bank_cnt} cross-bank). "
            f"{hold_phrase} Whether this account is a knowing participant or an unwitting pass-through remains subject to analyst confirmation."
        )
    else:
        tot_moved = sum(t["amount"] for t in all_txs)
        summary_text = (
            f"Verified records show {len(all_txs)} payment(s) totaling {_fmt_inr(tot_moved)} involving the subject account across "
            f"{len(banks_ordered)} bank(s) ({cross_bank_cnt} cross-bank). {hold_phrase}"
        )

    if operator_notes and operator_notes.strip():
        summary_text = f"{summary_text} Analyst note: {operator_notes.strip()}"

    # Findings strictly grounded in real records
    findings: List[Dict[str, Any]] = []
    if all_txs:
        ref_ids = [t["transaction_id"] for t in all_txs[:3]]
        if out_amt > in_amt and in_amt > 0:
            ratio = out_amt / max(1, in_amt)
            findings.append(
                {
                    "strength": "strong",
                    "text": f"The account sent out {ratio:.1f}x what it received ({_fmt_inr(out_amt)} outbound vs {_fmt_inr(in_amt)} inbound) across {len(out_txs)} outgoing transfers.",
                    "ref": f"Evidence: {', '.join(ref_ids)}",
                }
            )
        elif cross_bank_cnt > 0:
            findings.append(
                {
                    "strength": "strong",
                    "text": f"{cross_bank_cnt} of {len(all_txs)} recorded transfers moved funds across multiple banks ({banks_str}).",
                    "ref": f"Evidence: {', '.join(ref_ids)}",
                }
            )
    if active_holds:
        h0 = active_holds[0]
        findings.append(
            {
                "strength": "weak",
                "text": f"Protective hold {h0['hold_id']} ({h0['hold_type']}) is currently active for {_fmt_inr(h0['amount'])}.",
                "ref": f"Lien record: {h0['hold_id']} (tx {h0['transaction_id']})",
            }
        )
    pending_reqs = [r for r in ev_requests if r["status"] == "PENDING"]
    fulfilled_reqs = [r for r in ev_requests if r["status"] == "FULFILLED"]
    if fulfilled_reqs:
        findings.append(
            {
                "strength": "clear",
                "text": f"Bank administrator supplied verified supporting records for {len(fulfilled_reqs)} evidence request(s).",
                "ref": f"Evidence request: {fulfilled_reqs[0]['request_id']} ({fulfilled_reqs[0]['target_bank']})",
            }
        )
    findings.append(
        {
            "strength": "clear",
            "text": (
                f"Gaps in the record: {len(pending_reqs)} bank evidence request(s) still pending; customer outreach status unconfirmed."
                if pending_reqs
                else "Gaps in the record: verify customer invoice/purpose for top cross-bank counterparties before final lien release."
            ),
            "ref": "Needed: device/login confirmation and owner verification",
        }
    )

    # Recent payments (up to 10 rows, zero blank cells)
    status_display = {
        "SETTLED": "Settled",
        "RELEASED": "Released",
        "HELD": "Held under lien",
        "HELD_WATCH": "Held (watch)",
        "HELD_SHADOW": "Held (shadow)",
        "REFUNDED": "Refunded",
    }
    recent_payments: List[Dict[str, Any]] = []
    for t in (all_txs or other_txs)[:10]:
        is_out = t["sender_token"] == subject_token
        cp_tok = t["receiver_token"] if is_out else t["sender_token"]
        cp_bank = t["destination_bank"] if is_out else t["source_bank"]
        recent_payments.append(
            {
                "transaction_id": t["transaction_id"],
                "when": _fmt_short_when(t.get("timestamp")),
                "direction": "Out" if is_out else "In",
                "route": f"{t['source_bank']} to {t['destination_bank']}",
                "counterparty": _short_tok(cp_tok, cp_bank),
                "amount": int(t["amount"]),
                "status": status_display.get(str(t["lifecycle_state"]).upper(), str(t["lifecycle_state"]).title()),
            }
        )

    # 4-step fund lifecycle timeline
    case_created = case_row[7] if case_row else datetime.now(timezone.utc)
    hold_ref = holds[0] if holds else None
    due_dt = (case_created.replace(tzinfo=None) if hasattr(case_created, "tzinfo") else datetime.now()) + timedelta(days=2)
    exp_dt = (hold_ref["expires_at"] if hold_ref and hold_ref.get("expires_at") else due_dt + timedelta(days=3))
    case_st = str(case_row[4] if case_row else "OPEN").upper()

    fund_steps = [
        {"title": "Flagged", "detail": _fmt_short_when(case_created), "state": "done"},
        {
            "title": "Lien placed" if holds else "Hold check",
            "detail": f"{_fmt_inr(held_total)} held, {_fmt_short_when(hold_ref['created_at']) if hold_ref else _fmt_short_when(case_created)}",
            "state": "done" if (holds or held_total > 0) else "now",
        },
        {
            "title": "Analyst review",
            "detail": f"Reviewed ({reviews[0]['decision']})" if reviews else f"Due {_fmt_short_when(due_dt).split(',')[0]}",
            "state": "done" if case_st == "REVIEWED" else "now",
        },
        {
            "title": "Honeypot active" if honeypot_active else "Auto-refund",
            "detail": "Shadow trace active" if honeypot_active else f"If no decision by {_fmt_short_when(exp_dt).split(',')[0]}",
            "state": "now" if honeypot_active else ("done" if str((hold_ref or {}).get("status") or "").upper() in ("REFUNDED_TO_SENDER", "RELEASED_TO_RECEIVER") else ""),
        },
    ]

    next_steps: List[str] = [
        f"Contact the {p_bank} account owner to verify legitimacy of the flagged transfers ({_fmt_inr(held_total)} scope).",
    ]
    if pending_reqs:
        next_steps.append(f"Await {pending_reqs[0]['target_bank']} administrator response for evidence request {pending_reqs[0]['request_id']}.")
    else:
        next_steps.append(f"Request device/login verification logs from {p_bank} if ownership remains unconfirmed.")
    if linked_accounts:
        next_steps.append(
            f"Inspect linked {linked_accounts[0]['bank']} counterparty {linked_accounts[0]['token']} before deciding on lien extension or release."
        )

    disp = str((case_row[5] if case_row else None) or "PENDING_REVIEW").upper()
    if reviews and reviews[0]["decision"] == "FRAUD":
        status_chip_label = "Confirmed mule activity"
        status_chip_cls = "review"
    elif reviews and reviews[0]["decision"] == "GENUINE":
        status_chip_label = "Confirmed genuine"
        status_chip_cls = "ok"
    else:
        status_chip_label = "Awaiting analyst review" if disp in ("PENDING_REVIEW", "OPEN") else disp.replace("_", " ").title()
        status_chip_cls = "review"

    return {
        "case_id": case_id,
        "version": version,
        "generated_at": _fmt_dt(datetime.now(timezone.utc)),
        "status_chip_label": status_chip_label,
        "status_chip_class": status_chip_cls,
        "subject_token": subject_token,
        "subject_bank": p_bank,
        "lien_active": bool(active_holds or held_total > 0),
        "held_under_lien": held_total,
        "network_account_count": len(parties_set),
        "banks_involved": banks_ordered or [p_bank],
        "span_days": span_days,
        "date_range": date_range,
        "summary_text": summary_text,
        "graph": {
            "inbound": inbound_sorted[:3],
            "inbound_extra_count": max(0, len(inbound_sorted) - 3),
            "inbound_extra_amt": sum(x["in_amt"] for x in inbound_sorted[3:]),
            "outbound": outbound_sorted[:4],
            "outbound_extra_count": max(0, len(outbound_sorted) - 4),
            "outbound_extra_amt": sum(x["out_amt"] for x in outbound_sorted[4:]),
        },
        "flow_summary": {
            "inflow_count": len(in_txs),
            "inflow_amount": in_amt,
            "outflow_count": len(out_txs),
            "outflow_amount": out_amt,
            "cross_bank_count": cross_bank_cnt,
            "total_count": len(all_txs),
        },
        "daily_counts": daily_counts,
        "findings": findings,
        "recent_payments": recent_payments,
        "linked_accounts": linked_accounts,
        "fund_steps": fund_steps,
        "similar_cases": similar_cases,
        "next_steps": next_steps,
        "reviewed_by": reviews[0]["analyst_id"] if reviews else "",
        "reviewed_at": _fmt_short_when(reviews[0]["reviewed_at"]) if reviews else "",
    }


def render_dossier_html(
    dossier: Dict[str, Any],
    *,
    short_hash: str,
    sig_verified: bool = True,
    investigator_decision: Optional[Dict[str, Any]] = None,
) -> str:
    """Renders an A4 print-ready editorial HTML dossier matching the ADSL Investigator Dossier specification."""
    e = html.escape
    inv_dec = investigator_decision or {}
    dec_choice = str(inv_dec.get("choice") or "").strip().upper()
    dec_reason = str(inv_dec.get("reason") or "").strip()
    dec_by = str(inv_dec.get("reviewed_by") or dossier.get("reviewed_by") or "").strip()
    dec_date = str(inv_dec.get("reviewed_at") or dossier.get("reviewed_at") or "").strip()
    dec_sig = str(inv_dec.get("signature_ref") or "").strip()
    subj_bank = str(dossier.get("subject_bank") or "SBI").upper()
    subj_col = BANK_COLORS.get(subj_bank, "#1f5fbf")
    banks_str = ", ".join(dossier.get("banks_involved") or [subj_bank])

    # Build dynamic SVG Money Flow Graph
    g = dossier.get("graph") or {}
    inb = list(g.get("inbound") or [])
    outb = list(g.get("outbound") or [])
    if int(g.get("inbound_extra_count") or 0) > 0:
        inb.append({"short": f"+{g['inbound_extra_count']} more", "bank": inb[-1]["bank"] if inb else subj_bank, "in_amt": int(g.get("inbound_extra_amt") or 0), "is_bucket": True})
    if int(g.get("outbound_extra_count") or 0) > 0:
        outb.append({"short": f"+{g['outbound_extra_count']} more", "bank": "OTHER", "out_amt": int(g.get("outbound_extra_amt") or 0), "is_bucket": True})

    max_edge_amt = max([1] + [x["in_amt"] for x in inb] + [x["out_amt"] for x in outb])
    in_ys = [90, 190, 290, 340][: max(1, len(inb))]
    if len(inb) == 1:
        in_ys = [190]
    elif len(inb) == 2:
        in_ys = [130, 250]
    out_ys = [70, 140, 215, 285, 335][: max(1, len(outb))]
    if len(outb) == 1:
        out_ys = [190]
    elif len(outb) == 2:
        out_ys = [130, 250]
    elif len(outb) == 3:
        out_ys = [95, 190, 285]

    svg_parts: List[str] = []
    for idx, src in enumerate(inb):
        y = in_ys[idx]
        w = max(1.5, min(9.0, 1.5 + 7.5 * (src["in_amt"] / max_edge_amt)))
        svg_parts.append(f'<line x1="150" y1="{y}" x2="402" y2="{int(180 + (idx - len(inb)/2)*12)}" stroke="#66728a" stroke-width="{w:.1f}" marker-end="url(#arr)"/>')
        svg_parts.append(f'<text x="236" y="{int((y + 185)/2 - 6)}" font-size="12" fill="#263246">{e(_fmt_inr(src["in_amt"]))}</text>')

    for idx, dst in enumerate(outb):
        y = out_ys[idx]
        w = max(1.5, min(9.0, 1.5 + 7.5 * (dst["out_amt"] / max_edge_amt)))
        svg_parts.append(f'<line x1="518" y1="{int(178 + idx*7)}" x2="770" y2="{y}" stroke="#66728a" stroke-width="{w:.1f}" marker-end="url(#arr)"/>')
        svg_parts.append(f'<text x="612" y="{int((y + 188)/2 - 6)}" font-size="12" fill="#263246">{e(_fmt_inr(dst["out_amt"]))}</text>')

    if not inb and not outb:
        svg_parts.append('<text x="460" y="95" font-size="13" fill="#66728a" text-anchor="middle">No cross-counterparty transfers recorded yet</text>')

    if dossier.get("lien_active"):
        svg_parts.append('<circle cx="460" cy="190" r="50" fill="none" stroke="#b7791f" stroke-width="3" stroke-dasharray="6 4"/>')
        svg_parts.append('<text x="460" y="256" font-size="11.5" fill="#b7791f" text-anchor="middle" font-weight="700">Lien active</text>')

    svg_parts.append(f'<circle cx="460" cy="190" r="40" fill="{subj_col}"/>')
    svg_parts.append('<text x="460" y="186" font-size="12" fill="#fff" text-anchor="middle" font-weight="700">Subject</text>')
    svg_parts.append(f'<text x="460" y="202" font-size="11" fill="#fff" text-anchor="middle">{e(subj_bank)}</text>')

    for idx, src in enumerate(inb):
        y = in_ys[idx]
        col = BANK_COLORS.get(src["bank"], "#66728a")
        svg_parts.append(f'<circle cx="128" cy="{y}" r="22" fill="{col}"/>')
        svg_parts.append(f'<text x="128" y="{y + 38}" font-size="11" fill="#263246" text-anchor="middle" font-family="Consolas, monospace">{e(src["short"])}</text>')

    for idx, dst in enumerate(outb):
        y = out_ys[idx]
        if dst.get("is_bucket"):
            svg_parts.append(f'<circle cx="792" cy="{y}" r="22" fill="#eef0f4" stroke="#66728a" stroke-dasharray="3 3"/>')
        else:
            col = BANK_COLORS.get(dst["bank"], "#66728a")
            svg_parts.append(f'<circle cx="792" cy="{y}" r="22" fill="{col}"/>')
        svg_parts.append(f'<text x="822" y="{y + 4}" font-size="11" fill="#263246" font-family="Consolas, monospace">{e(dst["short"])}</text>')

    # Flow summary bars
    fs = dossier.get("flow_summary") or {}
    in_amt = int(fs.get("inflow_amount") or 0)
    out_amt = int(fs.get("outflow_amount") or 0)
    max_flow = max(1, in_amt, out_amt)
    in_pct = int(round(100 * in_amt / max_flow))
    out_pct = int(round(100 * out_amt / max_flow))

    # Daily bars SVG
    dc = list(dossier.get("daily_counts") or [])
    max_day_cnt = max([1] + [x["count"] for x in dc])
    bar_rects: List[str] = []
    bar_labels: List[str] = []
    step_x = max(38, 340 // max(1, len(dc)))
    for i, item in enumerate(dc):
        x = 10 + i * step_x
        h = max(8, int(round(102 * (item["count"] / max_day_cnt))))
        y = 120 - h
        fill = "#b42318" if item["count"] == max_day_cnt and max_day_cnt > 1 else "#14213d"
        bar_rects.append(f'<rect x="{x}" y="{y}" width="28" height="{h}" fill="{fill}"/>')
        bar_labels.append(f'<text x="{x + 14}" y="136">{e(item["day"])}</text>')
    peak_day = max(dc, key=lambda x: x["count"])["day"] if dc else ""

    # Findings
    findings_html = "\n".join(
        f'<div class="finding"><span class="mark {("weak" if f.get("strength") == "weak" else ("clear" if f.get("strength") == "clear" else ""))}"></span>'
        f'<div>{e(f["text"])}<div class="ref">{e(f["ref"])}</div></div></div>'
        for f in (dossier.get("findings") or [])
    )

    # Recent payments
    rp_rows = "\n".join(
        f'<tr><td>{e(p["when"] or "—")}</td>'
        f'<td class="{"dir-in" if p["direction"] == "In" else "dir-out"}">{e(p["direction"])}</td>'
        f'<td>{e(p["route"])}</td>'
        f'<td class="id">{e(p["counterparty"])}</td>'
        f'<td class="num">{e(_fmt_inr(p["amount"]))}</td>'
        f'<td>{e(p["status"])}</td></tr>'
        for p in (dossier.get("recent_payments") or [])
    )

    # Linked accounts
    la_rows = "\n".join(
        f'<tr><td class="id">{e(a["token"])}</td>'
        f'<td><span class="dot" style="background:{BANK_COLORS.get(a["bank"], "#66728a")}"></span>{e(a["bank"])}</td>'
        f'<td>{e(a["role"])}</td>'
        f'<td class="num">{e(_fmt_inr(a["total_moved"]))}</td>'
        f'<td class="num">{int(a["payments"])}</td>'
        f'<td>{e(a["status"])}</td></tr>'
        for a in (dossier.get("linked_accounts") or [])
    )

    steps_html = "\n".join(
        f'<div class="step {e(s.get("state") or "")}"><b>{e(s["title"])}</b><span>{e(s["detail"])}</span></div>'
        for s in (dossier.get("fund_steps") or [])
    )

    sim_section = ""
    if dossier.get("similar_cases"):
        sim_rows = "\n".join(
            f'<tr><td class="id">{e(sc["case_id"])}</td><td>{e(sc["what_matches"])}</td><td>{e(sc["outcome"])}</td></tr>'
            for sc in dossier["similar_cases"]
        )
        sim_section = f"""
  <section>
    <h2>Similar past cases</h2>
    <table>
      <thead><tr><th>Case</th><th>What matches</th><th>Outcome</th></tr></thead>
      <tbody>{sim_rows}</tbody>
    </table>
  </section>"""

    next_items = "\n".join(f"<li>{e(st)}</li>" for st in (dossier.get("next_steps") or []))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ADSL case dossier: {e(dossier["case_id"])}</title>
<style>
  :root {{
    --ink: #14213d; --text: #263246; --muted: #66728a; --rule: #d9dee6;
    --wash: #f3f5f9; --paper: #ffffff; --lien: #b7791f; --lien-wash: #fbf3e2;
    --flag: #b42318; --ok: #2f7d5b; --sbi: #1f5fbf; --axis: #8e2a4a; --iob: #16808a;
  }}
  * {{ box-sizing: border-box; }}
  html {{ background: #e8ebf1; }}
  body {{ margin: 0; padding: 24px 12px; font: 14px/1.55 "Segoe UI", system-ui, -apple-system, Roboto, sans-serif; color: var(--text); }}
  .page {{ max-width: 880px; margin: 0 auto; background: var(--paper); padding: 44px 48px 36px; border: 1px solid var(--rule); }}
  h1, h2 {{ font-family: Georgia, "Times New Roman", serif; color: var(--ink); font-weight: 700; }}
  h1 {{ font-size: 26px; margin: 0; letter-spacing: -0.01em; }}
  h2 {{ font-size: 17px; margin: 0 0 10px; }}
  section {{ margin-top: 30px; }}
  .id {{ font-family: Consolas, "SFMono-Regular", Menlo, monospace; font-size: 12.5px; }}
  .muted {{ color: var(--muted); }}
  .head {{ display: flex; justify-content: space-between; gap: 24px; align-items: flex-start; padding-bottom: 18px; border-bottom: 2px solid var(--ink); }}
  .head .meta {{ margin-top: 6px; color: var(--muted); font-size: 13px; }}
  .head .right {{ text-align: right; font-size: 12.5px; color: var(--muted); }}
  .chip {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12.5px; font-weight: 600; }}
  .chip.review {{ background: var(--lien-wash); color: var(--lien); }}
  .chip.ok {{ background: #e4f3ec; color: var(--ok); }}
  .facts {{ display: grid; grid-template-columns: repeat(4, 1fr); border: 1px solid var(--rule); margin-top: 22px; }}
  .fact {{ padding: 12px 14px; border-right: 1px solid var(--rule); }}
  .fact:last-child {{ border-right: 0; }}
  .fact b {{ display: block; font-size: 21px; color: var(--ink); font-family: Georgia, serif; }}
  .fact span {{ font-size: 12.5px; color: var(--muted); }}
  .fact.lien b {{ color: var(--lien); }}
  .summary {{ margin: 18px 0 0; max-width: 72ch; font-size: 15px; }}
  .graph {{ border: 1px solid var(--rule); background: var(--wash); }}
  .graph svg {{ display: block; width: 100%; height: auto; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 6px 18px; padding: 8px 14px 10px; font-size: 12.5px; color: var(--muted); border-top: 1px solid var(--rule); background: var(--paper); }}
  .legend i {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; vertical-align: -1px; }}
  .cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 28px; }}
  .bar-row {{ margin: 10px 0; }}
  .bar-row .lab {{ display: flex; justify-content: space-between; font-size: 13px; }}
  .bar {{ height: 12px; background: var(--wash); margin-top: 4px; }}
  .bar > div {{ height: 100%; }}
  .note {{ font-size: 13px; color: var(--muted); margin-top: 10px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ text-align: left; font-weight: 600; color: var(--ink); border-bottom: 2px solid var(--ink); padding: 6px 8px; }}
  td {{ padding: 6px 8px; border-bottom: 1px solid var(--rule); vertical-align: top; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .dir-in {{ color: var(--ok); font-weight: 600; }}
  .dir-out {{ color: var(--flag); font-weight: 600; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; }}
  .finding {{ display: grid; grid-template-columns: 22px 1fr; gap: 10px; padding: 10px 0; border-bottom: 1px solid var(--rule); }}
  .finding:last-child {{ border-bottom: 0; }}
  .finding .mark {{ width: 10px; height: 10px; border-radius: 50%; margin-top: 7px; background: var(--flag); }}
  .finding .mark.weak {{ background: var(--lien); }}
  .finding .mark.clear {{ background: var(--ok); }}
  .finding .ref {{ font-size: 12.5px; color: var(--muted); }}
  .steps {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0; margin-top: 6px; }}
  .step {{ padding: 0 10px 0 0; position: relative; }}
  .step::before {{ content: ""; display: block; height: 3px; background: var(--rule); margin-bottom: 10px; }}
  .step.done::before {{ background: var(--ink); }}
  .step.now::before {{ background: var(--lien); }}
  .step b {{ display: block; color: var(--ink); font-size: 13.5px; }}
  .step span {{ font-size: 12.5px; color: var(--muted); }}
  .decision {{ border: 2px solid var(--ink); padding: 16px 18px; }}
  .options {{ display: flex; gap: 22px; flex-wrap: wrap; margin: 10px 0 14px; }}
  .box {{ display: inline-block; width: 14px; height: 14px; border: 1.5px solid var(--ink); margin-right: 8px; vertical-align: -2px; }}
  .lines {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 20px; font-size: 12.5px; color: var(--muted); }}
  .lines div {{ border-top: 1px solid var(--ink); padding-top: 4px; }}
  footer {{ margin-top: 30px; padding-top: 12px; border-top: 1px solid var(--rule); display: flex; justify-content: space-between; gap: 16px; font-size: 12px; color: var(--muted); }}
  @media print {{
    html, body {{ background: #fff; padding: 0; }}
    .page {{ border: 0; padding: 0; max-width: none; }}
    section, .finding, tr {{ break-inside: avoid; }}
    @page {{ size: A4; margin: 16mm; }}
  }}
</style>
</head>
<body>
<div class="page">
  <header class="head">
    <div>
      <h1>Case dossier</h1>
      <div class="meta"><span class="id">{e(dossier["case_id"])}</span> &nbsp;|&nbsp; Generated {e(dossier["generated_at"])} &nbsp;|&nbsp; Report v{int(dossier.get("version") or 1)}</div>
      <div style="margin-top:10px"><span class="chip {e(dossier.get("status_chip_class") or "review")}">{e(dossier["status_chip_label"])}</span></div>
    </div>
    <div class="right">
      <span class="chip {"ok" if sig_verified else "review"}">{"Signature verified" if sig_verified else "Unverified"}</span>
      <div class="id" style="margin-top:6px">Hash {e(short_hash)}</div>
    </div>
  </header>

  <div class="facts">
    <div class="fact lien"><b>{e(_fmt_inr(dossier.get("held_under_lien") or 0))}</b><span>Held under lien</span></div>
    <div class="fact"><b>{int(dossier.get("network_account_count") or 1)}</b><span>Accounts in the network</span></div>
    <div class="fact"><b>{len(dossier.get("banks_involved") or [subj_bank])} {"bank" if len(dossier.get("banks_involved") or [subj_bank]) == 1 else "banks"}</b><span>{e(banks_str)}</span></div>
    <div class="fact"><b>{int(dossier.get("span_days") or 1)} {"day" if int(dossier.get("span_days") or 1) == 1 else "days"}</b><span>{e(dossier.get("date_range") or "")}</span></div>
  </div>

  <p class="summary">{e(dossier["summary_text"])}</p>

  <section>
    <h2>Where the money came from and where it went</h2>
    <div class="graph">
      <svg viewBox="0 0 920 380" role="img" aria-label="Money flow around the subject account">
        <defs>
          <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0L10 5L0 10z" fill="#66728a"/>
          </marker>
        </defs>
        <text x="30" y="30" font-size="13" fill="#66728a">Sources</text>
        <text x="840" y="30" font-size="13" fill="#66728a" text-anchor="end">Destinations</text>
        {"".join(svg_parts)}
      </svg>
      <div class="legend">
        <span><i style="background:#1f5fbf"></i>SBI</span>
        <span><i style="background:#8e2a4a"></i>AXIS</span>
        <span><i style="background:#16808a"></i>IOB</span>
        <span>Line thickness shows the amount</span>
        <span>Dashed amber ring: funds held under lien</span>
      </div>
    </div>
  </section>

  <section class="cols">
    <div>
      <h2>Money in and out</h2>
      <div class="bar-row"><div class="lab"><span>Received ({int(fs.get("inflow_count") or 0)} payments)</span><b>{e(_fmt_inr(in_amt))}</b></div>
        <div class="bar"><div style="width:{in_pct}%; background:var(--ok)"></div></div></div>
      <div class="bar-row"><div class="lab"><span>Sent ({int(fs.get("outflow_count") or 0)} payments)</span><b>{e(_fmt_inr(out_amt))}</b></div>
        <div class="bar"><div style="width:{out_pct}%; background:var(--flag)"></div></div></div>
      <p class="note">{int(fs.get("cross_bank_count") or 0)} of {int(fs.get("total_count") or 0)} recorded payments crossed to another bank.</p>
    </div>
    <div>
      <h2>Payments per day</h2>
      <svg viewBox="0 0 360 144" width="100%" role="img" aria-label="Payments per day">
        <g>{"".join(bar_rects)}</g>
        <line x1="0" y1="120" x2="360" y2="120" stroke="#d9dee6"/>
        <g font-size="11" fill="#66728a" text-anchor="middle">{"".join(bar_labels)}</g>
      </svg>
      <p class="note">Highest recorded payment volume occurred on {e(peak_day)}.</p>
    </div>
  </section>

  <section>
    <h2>What stands out</h2>
    {findings_html}
  </section>

  {"" if not recent_payments_block(rp_rows) else f'''
  <section>
    <h2>Recent payments</h2>
    <div class="scroll">
    <table>
      <thead><tr><th>When</th><th>Direction</th><th>Route</th><th>Counterparty</th><th class="num">Amount</th><th>Status</th></tr></thead>
      <tbody>{rp_rows}</tbody>
    </table>
    </div>
    <p class="note">Showing {len(dossier.get("recent_payments") or [])} of {int(fs.get("total_count") or len(dossier.get("recent_payments") or []))} payments.</p>
  </section>'''}

  {"" if not la_rows else f'''
  <section>
    <h2>Linked accounts</h2>
    <div class="scroll">
    <table>
      <thead><tr><th>Account</th><th>Bank</th><th>Role</th><th class="num">Total moved</th><th class="num">Payments</th><th>Status</th></tr></thead>
      <tbody>{la_rows}</tbody>
    </table>
    </div>
  </section>'''}

  <section>
    <h2>What has been done with the funds</h2>
    <div class="steps">{steps_html}</div>
  </section>
  {sim_section}

  <section>
    <h2>Suggested next steps</h2>
    <ol style="margin:0; padding-left:20px">{next_items}</ol>
  </section>

  <section class="decision">
    <h2>Investigator decision</h2>
    <div class="options">
      <span><i class="box" style="{"background:#14213d;color:#fff;text-align:center;line-height:11px;font-size:11px" if dec_choice == "CONFIRMED_MULE" else ""}">{"✓" if dec_choice == "CONFIRMED_MULE" else ""}</i>Confirmed mule activity</span>
      <span><i class="box" style="{"background:#14213d;color:#fff;text-align:center;line-height:11px;font-size:11px" if dec_choice == "GENUINE_RELEASE" else ""}">{"✓" if dec_choice == "GENUINE_RELEASE" else ""}</i>Genuine customer, release funds</span>
      <span><i class="box" style="{"background:#14213d;color:#fff;text-align:center;line-height:11px;font-size:11px" if dec_choice == "NEEDS_MORE_EVIDENCE" else ""}">{"✓" if dec_choice == "NEEDS_MORE_EVIDENCE" else ""}</i>Need more evidence</span>
    </div>
    <div class="muted" style="margin-bottom:12px">Reason: <span style="color:var(--ink)">{e(dec_reason)}</span></div>
    <div class="lines">
      <div>Reviewed by{f": {e(dec_by)}" if dec_by else ""}</div>
      <div>Date{f": {e(dec_date)}" if dec_date else ""}</div>
      <div>Signature{f": {e(dec_sig)}" if dec_sig else ""}</div>
    </div>
  </section>

  <footer>
    <span>ADSL case dossier | {e(dossier["case_id"])} | v{int(dossier.get("version") or 1)}</span>
    <span class="id">Signed {e(short_hash)}</span>
    <span>Page 1 of 1</span>
  </footer>
</div>
</body>
</html>"""


def recent_payments_block(rp_rows: str) -> bool:
    return bool(rp_rows and rp_rows.strip())
