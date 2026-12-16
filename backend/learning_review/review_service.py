"""
Phase 6 Extended Human Review Queue, Case Memory Retrieval, Policy Reward Feedback,
and Extended Case Reporting.
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from adsl_core.audit import append_audit_log_with_conn
from adsl_core.db import get_conn
from adsl_core.errors import NotFoundError, ValidationError
from coordinator_v2.bayesian_belief import GLOBAL_BELIEF_TRACKER
from coordinator_v2.orchestrator import PHASE5_COORDINATOR
from coordinator_v2.policy_engine import GLOBAL_POLICY_MANAGER, compute_policy_reward
from safety_layer import get_transitions_for_transaction

from .online_learner import GLOBAL_ONLINE_LEARNER

VALID_REVIEW_LABELS = frozenset({"FRAUD", "GENUINE", "UNSURE"})


def compute_priority_metrics(
    *,
    meta_prob: float,
    conformal_label: str,
    amount: int,
    cumulative_chain_score: float = 0.0,
) -> Dict[str, float]:
    """Computes uncertainty-first + impact priority score in [0.0, 1.5] for review ordering."""
    # Maximum uncertainty occurs near p=0.5 or when MAPIE prediction set abstains as UNCERTAIN
    base_unc = 1.0 - abs(2.0 * max(0.0, min(1.0, float(meta_prob))) - 1.0)
    if conformal_label == "UNCERTAIN":
        uncertainty = min(1.0, 0.55 + 0.45 * base_unc)
    else:
        uncertainty = base_unc * 0.70

    impact_norm = min(1.0, math.log1p(max(0, int(amount))) / 14.5) * (1.0 + 0.35 * max(0.0, min(1.0, float(cumulative_chain_score))))
    priority = 0.60 * uncertainty + 0.40 * impact_norm
    return {
        "uncertainty_score": round(uncertainty, 6),
        "impact_score": round(impact_norm, 6),
        "priority_score": round(priority, 6),
    }


def _cosine_sim(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def enqueue_review_case(
    *,
    transaction_id: str,
    sender_account_id: str,
    receiver_account_id: str,
    source_bank: str,
    destination_bank: str,
    amount: int,
    meta_prob: float,
    conformal_label: str,
    policy_action: str,
    predicted_role: str = "normal",
    cumulative_chain_score: float = 0.0,
    subject_token: str = "",
    channel: str = "UPI",
) -> Dict[str, Any]:
    """Creates or refreshes a prioritized review queue item in CENTRAL.cases."""
    from adsl_core.signing import tokenize_account

    s_bank = source_bank.strip().upper()
    d_bank = destination_bank.strip().upper()
    tok = subject_token or tokenize_account(s_bank, sender_account_id)
    metrics = compute_priority_metrics(
        meta_prob=meta_prob,
        conformal_label=conformal_label,
        amount=amount,
        cumulative_chain_score=cumulative_chain_score,
    )
    case_id = f"CASE_{transaction_id}"
    ev_summary = {
        "sender_account_id": sender_account_id,
        "receiver_account_id": receiver_account_id,
        "source_bank": s_bank,
        "destination_bank": d_bank,
        "channel": channel,
        "meta_prob": round(float(meta_prob), 6),
        "cumulative_chain_score": round(float(cumulative_chain_score), 6),
    }

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO cases (
                    case_id, subject_token, primary_bank, trigger_transaction_id,
                    status, disposition, model_confidence, evidence_summary,
                    uncertainty_score, impact_amount, priority_score,
                    conformal_label, policy_action, predicted_role
                ) VALUES (
                    %s, %s, %s, %s,
                    'OPEN', 'PENDING_REVIEW', %s, %s::jsonb,
                    %s, %s, %s,
                    %s, %s, %s
                )
                ON CONFLICT (case_id) DO UPDATE SET
                    model_confidence = EXCLUDED.model_confidence,
                    uncertainty_score = EXCLUDED.uncertainty_score,
                    impact_amount = EXCLUDED.impact_amount,
                    priority_score = EXCLUDED.priority_score,
                    conformal_label = EXCLUDED.conformal_label,
                    policy_action = EXCLUDED.policy_action,
                    predicted_role = EXCLUDED.predicted_role,
                    evidence_summary = EXCLUDED.evidence_summary,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    case_id, tok, s_bank, transaction_id,
                    round(float(meta_prob), 6), json.dumps(ev_summary),
                    metrics["uncertainty_score"], int(amount), metrics["priority_score"],
                    conformal_label, policy_action, predicted_role,
                ),
            )
        c_conn.commit()

    return {
        "case_id": case_id,
        "transaction_id": transaction_id,
        "primary_bank": s_bank,
        "policy_action": policy_action,
        "impact_amount": int(amount),
        **metrics,
    }


def get_prioritized_review_queue(
    *,
    status: str = "OPEN",
    bank: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """Returns review queue strictly ordered by priority (uncertainty + impact) descending."""
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            where = ["1=1"]
            params: List[Any] = []
            if status and status.upper() != "ALL":
                if status.upper() == "PENDING":
                    where.append("status IN ('OPEN', 'NEEDS_MORE_EVIDENCE')")
                else:
                    where.append("status = %s")
                    params.append(status.upper())
            if bank and bank.upper() in ("SBI", "AXIS", "IOB"):
                where.append("primary_bank = %s")
                params.append(bank.upper())
            params.append(limit)
            cur.execute(
                f"""
                SELECT case_id, subject_token, primary_bank, trigger_transaction_id,
                       status, disposition, model_confidence, uncertainty_score,
                       impact_amount, priority_score, conformal_label, policy_action,
                       predicted_role, evidence_summary, created_at
                FROM cases
                WHERE {' AND '.join(where)}
                ORDER BY priority_score DESC, uncertainty_score DESC, impact_amount DESC, created_at DESC
                LIMIT %s
                """,
                tuple(params),
            )
            rows = cur.fetchall()

    return [
        {
            "case_id": r[0],
            "subject_token": r[1],
            "primary_bank": r[2],
            "trigger_transaction_id": r[3],
            "status": r[4],
            "disposition": r[5],
            "model_confidence": float(r[6] or 0.0),
            "uncertainty_score": float(r[7] or 0.0),
            "impact_amount": int(r[8] or 0),
            "priority_score": float(r[9] or 0.0),
            "conformal_label": r[10],
            "policy_action": r[11],
            "predicted_role": r[12],
            "evidence_summary": dict(r[13] or {}),
            "created_at": r[14].isoformat() if r[14] else None,
        }
        for r in rows
    ]


def submit_reviewer_label(
    *,
    case_id: str,
    label: str,
    comment: str = "",
    reviewer_id: str = "SOC_REVIEWER_01",
    run_online_update: bool = True,
    corrupt_candidate_for_test: bool = False,
) -> Dict[str, Any]:
    """
    Processes human reviewer label ('FRAUD' | 'GENUINE' | 'UNSURE') + comment:
      (a) Records replay-buffer training sample with elevated weight & triggers online fine-tuning + shadow gate
      (b) Rewards/penalizes RL action policy (wrongly held genuine account -> large negative reward) + updates Bayesian belief
      (c) Saves anonymized reviewed case into review_case_memory for future similarity retrieval
    """
    lbl = label.strip().upper()
    if lbl not in VALID_REVIEW_LABELS:
        raise ValidationError(f"Reviewer label must be one of {sorted(VALID_REVIEW_LABELS)}, got {label!r}")

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT subject_token, primary_bank, trigger_transaction_id, model_confidence,
                       uncertainty_score, impact_amount, policy_action, predicted_role, evidence_summary
                FROM cases
                WHERE case_id = %s
                """,
                (case_id,),
            )
            crow = cur.fetchone()
            if not crow:
                raise NotFoundError(f"Review case {case_id} not found")
            (
                subj_tok, p_bank, tx_id, model_conf,
                unc_score, imp_amt, pol_action, pred_role, ev_sum
            ) = crow

            ev_dict = dict(ev_sum or {})
            s_acc = ev_dict.get("sender_account_id") or ""
            r_acc = ev_dict.get("receiver_account_id") or ""
            d_bank = ev_dict.get("destination_bank") or p_bank
            ch = ev_dict.get("channel") or "UPI"
            prob_before = float(ev_dict.get("meta_prob", model_conf or 0.5))

            cur.execute(
                """
                SELECT state_vector, action FROM coordinator_policy_experiences
                WHERE transaction_id = %s
                ORDER BY exp_id DESC LIMIT 1
                """,
                (tx_id,),
            )
            exprow = cur.fetchone()

    # Fallback lookup from bank transactions if sender_account_id wasn't cached in evidence_summary
    if not s_acc and tx_id:
        with get_conn(p_bank) as b_conn:
            with b_conn.cursor() as bcur:
                bcur.execute(
                    "SELECT sender_account_id, receiver_account_id, receiver_bank, COALESCE(channel, transaction_type) FROM transactions WHERE transaction_id = %s",
                    (tx_id,),
                )
                trow = bcur.fetchone()
                if trow:
                    s_acc, r_acc, d_bank, ch = str(trow[0]), str(trow[1]), str(trow[2]), str(trow[3])

    # Determine if prediction/action was a mistake (wrong hold on genuine, or missed hold on fraud)
    is_mistake = False
    policy_reward = 0.0
    if lbl == "GENUINE":
        if pol_action in ("WATCH", "CHALLENGE", "LIEN", "HONEYPOT") or prob_before >= 0.50:
            is_mistake = True
        # Explicit penalty for wrongly held/honeypotted genuine account (large negative reward)
        if pol_action == "HONEYPOT":
            policy_reward = -25.0
        elif pol_action in ("LIEN", "WATCH", "CHALLENGE"):
            policy_reward = -15.0
        else:
            policy_reward = compute_policy_reward(action=pol_action, true_role="normal", amount=int(imp_amt or 0))
    elif lbl == "FRAUD":
        if pol_action == "ALLOW" or prob_before < 0.50:
            is_mistake = True
        policy_reward = compute_policy_reward(action=pol_action, true_role="mule", amount=int(imp_amt or 0), extra_ring_accounts_discovered=1 if pol_action == "HONEYPOT" else 0)
    else:  # UNSURE
        policy_reward = -0.5 if pol_action in ("LIEN", "HONEYPOT") else 0.0

    sample_weight = 8.0 if is_mistake else (4.5 if lbl in ("FRAUD", "GENUINE") else 1.0)
    review_id = f"REV_{uuid.uuid4().hex[:12].upper()}"
    new_case_status = "NEEDS_MORE_EVIDENCE" if lbl == "UNSURE" else "REVIEWED"
    new_disp = f"ANALYST_{lbl}"

    # ── Persist review record & update case status ────────────────────────────
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO reviews (
                    review_id, case_id, analyst_id, decision, notes, confidence,
                    is_mistake, policy_reward, sample_weight
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (review_id, case_id, reviewer_id, lbl, comment, 0.95 if lbl != "UNSURE" else 0.50, is_mistake, policy_reward, sample_weight),
            )
            cur.execute(
                "UPDATE cases SET status = %s, disposition = %s, updated_at = CURRENT_TIMESTAMP WHERE case_id = %s",
                (new_case_status, new_disp, case_id),
            )
            append_audit_log_with_conn(
                c_conn,
                actor=reviewer_id,
                action=f"CASE_REVIEW_{lbl}",
                resource_type="CASE",
                resource_id=case_id,
                bank_scope=p_bank,
                payload={"review_id": review_id, "is_mistake": is_mistake, "policy_reward": policy_reward, "comment": comment[:200]},
            )
        c_conn.commit()

    # ── (c) Persist to Case Memory for future retrieval ──────────────────────
    descriptor_vec = [
        round(min(1.0, float(model_conf or 0.5)), 4),
        round(min(1.0, float(unc_score or 0.5)), 4),
        round(min(1.0, math.log1p(max(0, int(imp_amt or 0))) / 14.5), 4),
        round(float(ev_dict.get("cumulative_chain_score", 0.0)), 4),
        1.0 if p_bank != d_bank else 0.0,
        1.0 if lbl == "FRAUD" else (0.0 if lbl == "GENUINE" else 0.5),
        1.0 if pol_action == "HONEYPOT" else (0.7 if pol_action == "LIEN" else 0.2),
        1.0 if is_mistake else 0.0,
    ]
    memory_id = f"CMEM_{uuid.uuid4().hex[:12].upper()}"
    summary_text = (
        f"Bank={p_bank}, Verdict={lbl}, Action={pol_action}, Role={pred_role}, "
        f"Mistake={is_mistake}, Impact={imp_amt}, Comment={comment}"
    )
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO review_case_memory (
                    memory_id, case_id, subject_token, primary_bank, reviewer_label,
                    reviewer_comment, summary_text, policy_action, predicted_role,
                    descriptor_vector, metadata
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (case_id) DO UPDATE SET
                    reviewer_label = EXCLUDED.reviewer_label,
                    reviewer_comment = EXCLUDED.reviewer_comment,
                    summary_text = EXCLUDED.summary_text,
                    descriptor_vector = EXCLUDED.descriptor_vector,
                    metadata = EXCLUDED.metadata,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    memory_id, case_id, subj_tok, p_bank, lbl,
                    comment, summary_text, pol_action, pred_role,
                    descriptor_vec, json.dumps({"review_id": review_id, "is_mistake": is_mistake}),
                ),
            )
        c_conn.commit()

    # ── (b) Update RL Policy reward & Sequential Bayesian Belief ─────────────
    verdict_map = {"FRAUD": "CONFIRMED_MULE", "GENUINE": "CONFIRMED_GENUINE", "UNSURE": "INCONCLUSIVE"}
    verdict_strength = {"FRAUD": (1.0, "mule"), "GENUINE": (0.02, "normal"), "UNSURE": (0.5, None)}[lbl]
    updated_belief = GLOBAL_BELIEF_TRACKER.update_belief(
        account_token=subj_tok,
        bank_name=p_bank,
        evidence_type="analyst_label",
        strength=verdict_strength[0],
        predicted_role=verdict_strength[1],
        evidence_ref=review_id,
    )
    if exprow:
        state_vec, logged_act = list(exprow[0]), str(exprow[1])
        GLOBAL_POLICY_MANAGER.record_outcome_feedback(state_vector=state_vec, action=logged_act, reward=policy_reward)
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO coordinator_policy_experiences (
                        transaction_id, policy_source, state_vector, action, reward, outcome_metadata
                    ) VALUES (%s, 'ANALYST_FEEDBACK', %s::jsonb, %s, %s, %s::jsonb)
                    """,
                    (tx_id, json.dumps(state_vec), logged_act, policy_reward, json.dumps({"label": lbl, "is_mistake": is_mistake})),
                )
            c_conn.commit()

    # ── (a) Replay Buffer & Weighted Online Update (bank, graph, meta) ───────
    replay_rec = None
    online_res = None
    if lbl in ("FRAUD", "GENUINE") and s_acc:
        bin_y = 1 if lbl == "FRAUD" else 0
        replay_rec = GLOBAL_ONLINE_LEARNER.record_feedback_sample(
            transaction_id=tx_id or case_id,
            source_bank=p_bank,
            account_id=s_acc,
            destination_bank=d_bank,
            amount=int(imp_amt or 5000),
            channel=ch,
            counterpart_id=r_acc,
            binary_label=bin_y,
            label_source="MISTAKE_CORRECTION" if is_mistake else f"ANALYST_{lbl}",
            prob_before=prob_before,
            sample_weight=sample_weight,
            is_mistake=is_mistake,
        )
        if run_online_update:
            online_res = GLOBAL_ONLINE_LEARNER.run_online_update_cycle(
                target_bank=p_bank,
                trigger_source=f"REVIEW_{lbl}_{review_id}",
                corrupt_candidate_for_test=corrupt_candidate_for_test,
            )

    return {
        "review_id": review_id,
        "case_id": case_id,
        "label": lbl,
        "comment": comment,
        "case_status": new_case_status,
        "is_mistake": is_mistake,
        "sample_weight": sample_weight,
        "policy_reward": round(policy_reward, 4),
        "updated_belief": updated_belief,
        "memory_id": memory_id,
        "replay_sample": replay_rec,
        "online_update": online_res,
    }


def retrieve_similar_review_cases(
    *,
    descriptor_vector: Optional[List[float]] = None,
    case_id: Optional[str] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Retrieves top-k reviewed cases from CENTRAL.review_case_memory by cosine similarity."""
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            if descriptor_vector is None and case_id is not None:
                cur.execute(
                    "SELECT model_confidence, uncertainty_score, impact_amount, conformal_label, policy_action FROM cases WHERE case_id = %s",
                    (case_id,),
                )
                r = cur.fetchone()
                if r:
                    descriptor_vector = [
                        float(r[0] or 0.5),
                        float(r[1] or 0.5),
                        min(1.0, math.log1p(max(0, int(r[2] or 0))) / 14.5),
                        0.5, 0.5, 0.5,
                        1.0 if r[4] == "HONEYPOT" else (0.7 if r[4] == "LIEN" else 0.2),
                        0.0,
                    ]
            cur.execute(
                """
                SELECT memory_id, case_id, primary_bank, reviewer_label, reviewer_comment,
                       summary_text, policy_action, predicted_role, descriptor_vector, created_at
                FROM review_case_memory
                WHERE (%s IS NULL OR case_id <> %s)
                ORDER BY created_at DESC LIMIT 200
                """,
                (case_id, case_id),
            )
            rows = cur.fetchall()

    q_vec = descriptor_vector or [0.5] * 8
    scored = []
    for r in rows:
        sim = _cosine_sim(q_vec, list(r[8] or []))
        scored.append(
            {
                "memory_id": r[0],
                "case_id": r[1],
                "primary_bank": r[2],
                "reviewer_label": r[3],
                "reviewer_comment": r[4],
                "summary_text": r[5],
                "policy_action": r[6],
                "predicted_role": r[7],
                "similarity_score": round(sim, 4),
                "created_at": r[9].isoformat() if r[9] else None,
            }
        )
    scored.sort(key=lambda x: x["similarity_score"], reverse=True)
    return scored[:top_k]


def record_honeypot_outcome(
    *,
    transaction_id: str,
    source_bank: str,
    sender_account_id: str,
    destination_bank: str,
    receiver_account_id: str,
    amount: int,
    confirmed_fraud: bool = True,
    extra_ring_accounts: int = 1,
    run_online_update: bool = True,
) -> Dict[str, Any]:
    """Captures honeypot outcome -> feeds replay buffer + policy reward + Bayesian belief + online update."""
    from adsl_core.signing import tokenize_account

    s_tok = tokenize_account(source_bank, sender_account_id)
    r_tok = tokenize_account(destination_bank, receiver_account_id)
    bel = GLOBAL_BELIEF_TRACKER.update_belief(
        account_token=r_tok,
        bank_name=destination_bank.upper(),
        evidence_type="honeypot_observation",
        strength=1.0 if confirmed_fraud else 0.1,
        predicted_role="mule" if confirmed_fraud else "normal",
        evidence_ref=transaction_id,
    )
    reward = compute_policy_reward(
        action="HONEYPOT",
        true_role="mule" if confirmed_fraud else "normal",
        amount=amount,
        extra_ring_accounts_discovered=extra_ring_accounts,
    )
    replay_rec = GLOBAL_ONLINE_LEARNER.record_feedback_sample(
        transaction_id=transaction_id,
        source_bank=source_bank,
        account_id=sender_account_id,
        destination_bank=destination_bank,
        amount=amount,
        counterpart_id=receiver_account_id,
        binary_label=1 if confirmed_fraud else 0,
        label_source="HONEYPOT_OUTCOME",
        sample_weight=7.0,
        is_mistake=not confirmed_fraud,
    )
    online_res = (
        GLOBAL_ONLINE_LEARNER.run_online_update_cycle(target_bank=source_bank, trigger_source="HONEYPOT_OUTCOME")
        if run_online_update
        else None
    )
    return {
        "transaction_id": transaction_id,
        "subject_token": s_tok,
        "receiver_belief": bel,
        "policy_reward": round(reward, 4),
        "replay_sample": replay_rec,
        "online_update": online_res,
    }


def generate_extended_case_report(case_id: str) -> Dict[str, Any]:
    """Generates and persists an extended Phase 6 case report uniting safety, coordinator_v2, reviews, and similar cases."""
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT subject_token, primary_bank, trigger_transaction_id, status, disposition,
                       model_confidence, uncertainty_score, impact_amount, priority_score,
                       conformal_label, policy_action, predicted_role, evidence_summary
                FROM cases WHERE case_id = %s
                """,
                (case_id,),
            )
            crow = cur.fetchone()
            if not crow:
                raise NotFoundError(f"Case {case_id} not found")
            (
                subj_tok, p_bank, tx_id, status, disp, m_conf,
                unc, imp, prio, conf_lbl, pol_act, p_role, ev_sum
            ) = crow

            cur.execute(
                "SELECT hop_score, cumulative_chain_score, latency_breakdown_ms, chain_id FROM coordinator_v2_decisions WHERE transaction_id = %s",
                (tx_id,),
            )
            coord_row = cur.fetchone()
            cur.execute(
                "SELECT review_id, analyst_id, decision, notes, is_mistake, policy_reward, reviewed_at FROM reviews WHERE case_id = %s ORDER BY reviewed_at DESC",
                (case_id,),
            )
            rev_rows = [
                {
                    "review_id": r[0],
                    "analyst_id": r[1],
                    "label": r[2],
                    "comment": r[3],
                    "is_mistake": bool(r[4]),
                    "policy_reward": float(r[5]),
                    "reviewed_at": r[6].isoformat() if r[6] else None,
                }
                for r in cur.fetchall()
            ]
            cur.execute("SELECT eval_id, component_name, candidate_version, decision, reason FROM shadow_model_evaluations ORDER BY created_at DESC LIMIT 5")
            eval_rows = [{"eval_id": r[0], "component": r[1], "candidate": r[2], "decision": r[3], "reason": r[4]} for r in cur.fetchall()]

    safety_transitions = get_transitions_for_transaction(p_bank, tx_id) if tx_id else []
    belief = GLOBAL_BELIEF_TRACKER.get_belief(subj_tok, bank_name=p_bank)
    similar = retrieve_similar_review_cases(case_id=case_id, top_k=4)

    report_id = f"REPV2_{uuid.uuid4().hex[:10].upper()}"
    payload = {
        "report_id": report_id,
        "case_id": case_id,
        "primary_bank": p_bank,
        "subject_token": subj_tok,
        "status": status,
        "disposition": disp,
        "priority": {"priority_score": float(prio), "uncertainty_score": float(unc), "impact_amount": int(imp)},
        "decision_summary": {
            "policy_action": pol_act,
            "conformal_label": conf_lbl,
            "predicted_role": p_role,
            "meta_probability": float(m_conf or 0.0),
            "hop_score": float(coord_row[0]) if coord_row else None,
            "cumulative_chain_score": float(coord_row[1]) if coord_row else None,
            "latency_breakdown_ms": dict(coord_row[2] or {}) if coord_row else {},
        },
        "bayesian_belief": belief,
        "safety_transitions": safety_transitions,
        "reviews": rev_rows,
        "similar_reviewed_cases": similar,
        "recent_shadow_evaluations": eval_rows,
    }

    canonical_report_body = dict(payload)
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO reports (report_id, case_id, bank_scope, version, status, payload)
                VALUES (%s, %s, %s, 1, 'DRAFT', %s::jsonb)
                """,
                (report_id, case_id, p_bank, json.dumps(canonical_report_body, default=str)),
            )
            append_audit_log_with_conn(
                c_conn,
                actor="REPORT_SERVICE",
                action="REPORT_GENERATED",
                resource_type="REPORT",
                resource_id=report_id,
                bank_scope=p_bank,
                payload={"case_id": case_id},
            )
        c_conn.commit()

    try:
        from security_v2.ed25519_signer import sign_report

        sig_meta = sign_report(
            report_id=report_id,
            case_id=case_id,
            report_payload=canonical_report_body,
            signer_actor="EXTENDED_REPORT_SERVICE",
        )
        payload["signature"] = sig_meta
    except Exception:
        pass
    return payload
