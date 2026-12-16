"""
Phase 4 Verification Suite — Refactored Money-Safety Layer:
1. LIEN: internal suspense double-entry, HELD / RELEASED_TO_RECEIVER / REFUNDED_TO_SENDER / EXPIRED_REFUND,
   blocks withdrawal & transfer, exclusive control-service release/reversal, timeout default refund.
2. WATCH: credit-with-lien visible to receiver, blocks real withdrawal & transfer, learned duration,
   hard maximum exposure cap escalation, expiry refund.
3. HONEYPOT: illusory pending/credited view, onward multi-bank attempts routed strictly to SHADOW LEDGER
   without touching real balances, recorded in shadow_edges with timestamps, extends cross-bank ring graph.
4. Immutable state-transition log across every state change (DB trigger rejects UPDATE/DELETE).
5. Full ledger conservation (SUM(DEBIT) == SUM(CREDIT)) & receiver credited ONLY in settle / release.
"""

from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timedelta

import psycopg2
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.db import get_conn
from adsl_core.errors import AuthorizationError, ValidationError
from adsl_core.signing import tokenize_account
from safety_layer import (
    CONTROL_SERVICE,
    get_extended_ring_graph,
    get_transitions_for_transaction,
    suspense_account_id,
    verify_double_entry_conservation,
)
from simulator.submission_pipeline import (
    DecisionOutcome,
    SubmitTransactionRequest,
    UnifiedSubmissionPipeline,
)


def _make_account(bank: str, acc_id: str, suffix: str, bal: int):
    with get_conn(bank) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO accounts (
                    account_id, account_number, customer_name, phone_number,
                    account_type, persona, current_balance, held_balance,
                    account_created_date, home_location
                ) VALUES (%s, %s, %s, %s, 'SAVINGS', 'salaried', %s, 0, CURRENT_DATE, 'Chennai')
                """,
                (acc_id, suffix, f"Safety {acc_id}", suffix, bal),
            )
            cur.execute("INSERT INTO account_behavior_profile (account_id, bank_name) VALUES (%s, %s)", (acc_id, bank))


def _cleanup(banks_accs: list[tuple[str, str]], tx_prefix: str):
    for bank, acc in banks_accs:
        with get_conn(bank) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM ledger_entries WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
                cur.execute("DELETE FROM shadow_ledger_entries WHERE sender_account_id = %s OR receiver_account_id = %s", (acc, acc))
                cur.execute("DELETE FROM honeypot_sessions WHERE transaction_id LIKE %s OR account_id = %s OR target_account_id = %s", (f"{tx_prefix}%", acc, acc))
                cur.execute("DELETE FROM lien_holds WHERE transaction_id LIKE %s OR account_id = %s", (f"{tx_prefix}%", acc))
                cur.execute("DELETE FROM transactions WHERE transaction_id LIKE %s OR sender_account_id = %s OR receiver_account_id = %s", (f"{tx_prefix}%", acc, acc))
                cur.execute("DELETE FROM accounts WHERE account_id = %s", (acc,))
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as ccur:
            ccur.execute("DELETE FROM cross_bank_edges WHERE transaction_id LIKE %s", (f"{tx_prefix}%",))
            ccur.execute("DELETE FROM shadow_edges WHERE transaction_id LIKE %s OR parent_transaction_id LIKE %s", (f"{tx_prefix}%", f"{tx_prefix}%"))


def _get_bal(bank: str, acc_id: str) -> tuple[int, int, int, int]:
    with get_conn(bank) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT current_balance, held_balance,
                       COALESCE(watch_credited_balance, 0),
                       COALESCE(honeypot_illusory_balance, 0)
                FROM accounts WHERE account_id = %s
                """,
                (acc_id,),
            )
            r = cur.fetchone()
            return int(r[0]), int(r[1]), int(r[2]), int(r[3])


def test_lien_suspense_blocking_control_service_and_conservation():
    uid = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P4L-{uid}-S"
    r_acc = f"SBI-P4L-{uid}-R"
    tx_prefix = f"TXN_P4L_{uid}"
    _make_account("SBI", s_acc, f"41{uid}", 100_000)
    _make_account("SBI", r_acc, f"42{uid}", 20_000)

    susp_acc = suspense_account_id("SBI")
    pipe = UnifiedSubmissionPipeline(
        scoring_callback=lambda _p: DecisionOutcome(decision="LIEN", model_version="p4-lien-test")
    )

    try:
        # Ensure suspense initialized and capture baseline sum
        with get_conn("SBI") as c:
            with c.cursor() as cur:
                from safety_layer import ensure_bank_suspense_account
                ensure_bank_suspense_account(cur, "SBI")
            c.commit()
        susp_before = _get_bal("SBI", susp_acc)[0]

        # 1. Place LIEN with account-level blocking -> HELD, funds moved into SUSPENSE_SBI
        tx1 = f"{tx_prefix}_1"
        rec1 = pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx1,
                sender_bank="SBI",
                sender_account_id=s_acc,
                receiver_bank="SBI",
                receiver_account_id=r_acc,
                amount=35_000,
                channel="IMPS",
                block_sender_outflow=True,
            )
        )
        assert rec1.lifecycle_state == "HELD"
        assert rec1.receiver_credited is False
        assert rec1.sender_balance_after == 65_000
        assert rec1.sender_held_after == 35_000
        assert _get_bal("SBI", susp_acc)[0] == susp_before + 35_000
        # Receiver balance untouched while HELD
        assert _get_bal("SBI", r_acc)[0] == 20_000

        # 2. LIEN blocks BOTH withdrawal AND transfer
        with pytest.raises(ValidationError):
            CONTROL_SERVICE.withdraw_funds(bank="SBI", account_id=s_acc, amount=5_000, channel="ATM")
        with pytest.raises(ValidationError):
            pipe.submit_transaction(
                SubmitTransactionRequest(
                    transaction_id=f"{tx_prefix}_BLOCKED_TX",
                    sender_bank="SBI",
                    sender_account_id=s_acc,
                    receiver_bank="SBI",
                    receiver_account_id=r_acc,
                    amount=5_000,
                    channel="UPI",
                )
            )

        # 3. Non-control actors CANNOT release or refund
        with pytest.raises(AuthorizationError):
            CONTROL_SERVICE.release_to_receiver("SBI", tx1, actor="UNAUTHORIZED_CLIENT")
        with pytest.raises(AuthorizationError):
            CONTROL_SERVICE.refund_to_sender("SBI", tx1, actor="SENDER_USER")

        # 4. Control service releases to receiver -> RELEASED_TO_RECEIVER
        rel = CONTROL_SERVICE.release_to_receiver("SBI", tx1, actor="CONTROL_SERVICE", reason="Verified legitimate invoice")
        assert rel["lifecycle_state"] == "RELEASED_TO_RECEIVER"
        assert _get_bal("SBI", susp_acc)[0] == susp_before
        assert _get_bal("SBI", s_acc)[:2] == (65_000, 0)
        assert _get_bal("SBI", r_acc)[0] == 55_000  # Now receiver is credited for real!

        # Account block lifted upon control release; now sender can withdraw normally
        wd = CONTROL_SERVICE.withdraw_funds(bank="SBI", account_id=s_acc, amount=5_000, channel="ATM")
        assert wd["balance_after"] == 60_000

        # 5. Place 2nd LIEN and refund via control service -> REFUNDED_TO_SENDER
        tx2 = f"{tx_prefix}_2"
        rec2 = pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx2,
                sender_bank="SBI",
                sender_account_id=s_acc,
                receiver_bank="SBI",
                receiver_account_id=r_acc,
                amount=15_000,
                channel="NEFT",
            )
        )
        assert rec2.lifecycle_state == "HELD"
        assert _get_bal("SBI", susp_acc)[0] == susp_before + 15_000
        ref = CONTROL_SERVICE.refund_to_sender("SBI", tx2, actor="CONTROL_SERVICE")
        assert ref["lifecycle_state"] == "REFUNDED_TO_SENDER"
        assert _get_bal("SBI", s_acc)[:2] == (60_000, 0)
        assert _get_bal("SBI", susp_acc)[0] == susp_before
        assert _get_bal("SBI", r_acc)[0] == 55_000

        # 6. Verify ledger conservation across every group
        with get_conn("SBI") as sconn:
            cons = verify_double_entry_conservation(
                sconn, tx_group_ids=[f"GRP_HOLD_{tx1}", f"GRP_REL_{tx1}", f"GRP_HOLD_{tx2}", f"GRP_REF_{tx2}"]
            )
            assert cons["conserved"] is True

        # 7. Verify immutable state transition history recorded accurately
        tr1 = get_transitions_for_transaction("SBI", tx1)
        assert [t["to_state"] for t in tr1] == ["HELD", "RELEASED_TO_RECEIVER"]
        tr2 = get_transitions_for_transaction("SBI", tx2)
        assert [t["to_state"] for t in tr2] == ["HELD", "REFUNDED_TO_SENDER"]
    finally:
        _cleanup([("SBI", s_acc), ("SBI", r_acc)], tx_prefix)


def test_watch_credit_with_lien_exposure_cap_and_timeout_refund():
    uid = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P4W-{uid}-S"
    r_acc = f"AXIS-P4W-{uid}-R"
    tx_prefix = f"TXN_P4W_{uid}"
    _make_account("SBI", s_acc, f"43{uid}", 150_000)
    _make_account("AXIS", r_acc, f"44{uid}", 5_000)

    susp_sbi = suspense_account_id("SBI")
    with get_conn("SBI") as c:
        with c.cursor() as cur:
            from safety_layer import ensure_bank_suspense_account
            ensure_bank_suspense_account(cur, "SBI")
        c.commit()
    t0 = datetime(2026, 12, 14, 12, 0, 0)
    # Flush any pre-existing expired holds in shared DB so susp_before delta isolates only rec1 & rec2
    CONTROL_SERVICE.expire_due_holds(bank="SBI", as_of_ts=t0 + timedelta(seconds=300), actor="SYSTEM_TIMEOUT")
    susp_before = _get_bal("SBI", susp_sbi)[0]

    pipe = UnifiedSubmissionPipeline(
        scoring_callback=lambda _p: DecisionOutcome(decision="WATCH", model_version="p4-watch-test")
    )

    try:
        # 1. WATCH places credit-with-lien: receiver sees 35k+5k=40k displayed, but real spendable remains 5k
        tx1 = f"{tx_prefix}_1"
        rec1 = pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx1,
                sender_bank="SBI",
                sender_account_id=s_acc,
                receiver_bank="AXIS",
                receiver_account_id=r_acc,
                amount=35_000,
                channel="IMPS",
                tx_timestamp=t0,
                watch_duration_seconds=120,
                max_watch_exposure_cap=50_000,
            )
        )
        assert rec1.lifecycle_state == "HELD_WATCH"
        assert rec1.receiver_credited is False

        r_bals = CONTROL_SERVICE.get_account_safety_balances("AXIS", r_acc)
        assert r_bals["real_available_balance"] == 5_000
        assert r_bals["watch_credited_balance"] == 35_000
        assert r_bals["displayed_balance"] == 40_000
        assert r_bals["withdrawable_balance"] == 5_000

        # 2. Receiver CANNOT withdraw or transfer the credit-with-lien funds in reality
        with pytest.raises(ValidationError):
            CONTROL_SERVICE.withdraw_funds(bank="AXIS", account_id=r_acc, amount=15_000, channel="ATM")
        with pytest.raises(ValidationError):
            pipe.submit_transaction(
                SubmitTransactionRequest(
                    transaction_id=f"{tx_prefix}_WATCH_BLOCK",
                    sender_bank="AXIS",
                    sender_account_id=r_acc,
                    receiver_bank="SBI",
                    receiver_account_id=s_acc,
                    amount=15_000,
                    channel="UPI",
                )
            )

        # 3. Hard exposure cap check: 2nd WATCH pushing total > 50,000 escalates fail-safe to LIEN (HELD)
        tx2 = f"{tx_prefix}_2"
        rec2 = pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx2,
                sender_bank="SBI",
                sender_account_id=s_acc,
                receiver_bank="AXIS",
                receiver_account_id=r_acc,
                amount=25_000,
                channel="NEFT",
                tx_timestamp=t0,
                watch_duration_seconds=120,
                max_watch_exposure_cap=50_000,
            )
        )
        assert rec2.lifecycle_state == "HELD"
        assert _get_bal("AXIS", r_acc)[2] == 35_000  # Watch credit cap not exceeded!
        assert _get_bal("SBI", susp_sbi)[0] == susp_before + 60_000

        # 4. Timeout past duration -> EXPIRED_REFUND for both, clearing watch credit & refunding sender
        exp = CONTROL_SERVICE.expire_due_holds(bank="SBI", as_of_ts=t0 + timedelta(seconds=300), actor="SYSTEM_TIMEOUT")
        assert rec1.hold_id in exp["SBI"]
        assert rec2.hold_id in exp["SBI"]
        assert _get_bal("SBI", s_acc)[:2] == (150_000, 0)
        assert _get_bal("SBI", susp_sbi)[0] == susp_before
        assert _get_bal("AXIS", r_acc)[:3] == (5_000, 0, 0)

        with get_conn("SBI") as sconn:
            assert verify_double_entry_conservation(sconn, tx_group_ids=[f"GRP_HOLD_{tx1}", f"GRP_HOLD_{tx2}", f"GRP_EXPIRE_{rec1.hold_id}", f"GRP_EXPIRE_{rec2.hold_id}"])["conserved"]
    finally:
        _cleanup([("SBI", s_acc), ("AXIS", r_acc)], tx_prefix)


def test_honeypot_shadow_ledger_and_cross_bank_ring_graph():
    uid = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-P4H-{uid}-S"
    m1_acc = f"AXIS-P4H-{uid}-M1"
    m2_acc = f"IOB-P4H-{uid}-M2"
    tx_prefix = f"TXN_P4H_{uid}"
    _make_account("SBI", s_acc, f"45{uid}", 120_000)
    _make_account("AXIS", m1_acc, f"46{uid}", 10_000)
    _make_account("IOB", m2_acc, f"47{uid}", 15_000)

    t0 = datetime(2026, 12, 14, 15, 0, 0)
    pipe = UnifiedSubmissionPipeline(
        scoring_callback=lambda _p: DecisionOutcome(decision="HONEYPOT", model_version="p4-hp-test")
    )

    try:
        # 1. Suspicious flow S(SBI) -> M1(AXIS) diverted into HONEYPOT
        tx1 = f"{tx_prefix}_1"
        rec1 = pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx1,
                sender_bank="SBI",
                sender_account_id=s_acc,
                receiver_bank="AXIS",
                receiver_account_id=m1_acc,
                amount=40_000,
                channel="IMPS",
                tx_timestamp=t0,
                hold_ttl_seconds=600,
            )
        )
        assert rec1.lifecycle_state == "HELD_SHADOW"
        assert rec1.receiver_credited is False

        # M1 sees illusory 40k + real 10k = 50k, while real balance remains strictly 10k
        m1_view = CONTROL_SERVICE.get_account_safety_balances("AXIS", m1_acc)
        assert m1_view["real_available_balance"] == 10_000
        assert m1_view["honeypot_illusory_balance"] == 40_000
        assert m1_view["displayed_balance"] == 50_000
        assert m1_view["is_honeypot_trapped"] is True

        # Snapshot real balances before attacker attempts onward hops
        s_real_before = _get_bal("SBI", s_acc)[0]
        m1_real_before = _get_bal("AXIS", m1_acc)[0]
        m2_real_before = _get_bal("IOB", m2_acc)[0]

        # 2. Attacker attempts cross-bank onward ring transfers from trapped accounts:
        # M1(AXIS) -> M2(IOB) -> S(SBI) (closes 3-bank ring!), plus ATM withdrawal attempt
        tx_hop1 = f"{tx_prefix}_SHAD1"
        hop1 = pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx_hop1,
                sender_bank="AXIS",
                sender_account_id=m1_acc,
                receiver_bank="IOB",
                receiver_account_id=m2_acc,
                amount=35_000,
                channel="IMPS",
                tx_timestamp=t0 + timedelta(seconds=45),
            )
        )
        assert hop1.lifecycle_state == "SHADOW_ROUTED"
        assert hop1.receiver_credited is False

        tx_hop2 = f"{tx_prefix}_SHAD2"
        hop2 = pipe.submit_transaction(
            SubmitTransactionRequest(
                transaction_id=tx_hop2,
                sender_bank="IOB",
                sender_account_id=m2_acc,
                receiver_bank="SBI",
                receiver_account_id=s_acc,
                amount=30_000,
                channel="UPI",
                tx_timestamp=t0 + timedelta(seconds=90),
            )
        )
        assert hop2.lifecycle_state == "SHADOW_ROUTED"
        assert hop2.receiver_credited is False

        wd_shadow = CONTROL_SERVICE.withdraw_funds(
            bank="AXIS", account_id=m1_acc, amount=5_000, channel="ATM", tx_ts=t0 + timedelta(seconds=120)
        )
        assert wd_shadow["lifecycle_state"] == "SHADOW_ROUTED"

        # 3. CRITICAL INVARIANT: Real balances NEVER changed across ANY bank during shadow hops!
        assert _get_bal("SBI", s_acc)[0] == s_real_before
        assert _get_bal("AXIS", m1_acc)[0] == m1_real_before
        assert _get_bal("IOB", m2_acc)[0] == m2_real_before

        # 4. Ring graph extended across SBI <-> AXIS <-> IOB in shadow_edges
        m1_tok = tokenize_account("AXIS", m1_acc)
        ring_info = get_extended_ring_graph(account_token=m1_tok)
        assert ring_info["has_ring"] is True
        assert any(len(c) == 3 for c in ring_info["rings"])

        # 5. Expire honeypot timeout -> EXPIRED_REFUND restores real S balance & clears traps
        CONTROL_SERVICE.expire_due_holds(bank="SBI", as_of_ts=t0 + timedelta(seconds=900), actor="SYSTEM_TIMEOUT")
        assert _get_bal("SBI", s_acc)[:2] == (120_000, 0)
        assert _get_bal("AXIS", m1_acc)[0] == 10_000
    finally:
        # Clear trap flags on m2 before deletion if needed (acc deletion removes row)
        _cleanup([("SBI", s_acc), ("AXIS", m1_acc), ("IOB", m2_acc)], tx_prefix)


def test_safety_transitions_immutability_trigger_and_routes():
    import main
    import coordinator_api

    with get_conn("SBI") as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO safety_state_transitions (
                    event_uid, transaction_id, bank_name, safety_mode,
                    from_state, to_state, actor, reason, amount
                ) VALUES (%s, %s, 'SBI', 'LIEN', 'SCORING', 'HELD', 'CONTROL_SERVICE', 'probe', 100)
                """,
                (f"TRN_IMMUT_{uuid.uuid4().hex[:8]}", f"TXN_IMM_{uuid.uuid4().hex[:8]}"),
            )
            with pytest.raises(psycopg2.Error):
                cur.execute("UPDATE safety_state_transitions SET to_state = 'TAMPERED' WHERE actor = 'CONTROL_SERVICE'")
        conn.rollback()

    for app_obj in (main.app, coordinator_api.app):
        client = TestClient(app_obj)
        res = client.get("/api/safety/honeypot/ring-graph")
        assert res.status_code == 200
        assert "shadow_edges" in res.json()
