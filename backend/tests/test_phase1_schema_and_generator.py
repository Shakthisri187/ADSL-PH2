"""
Phase 1 Verification Tests:
- Non-destructive additive schemas across sbi_db, axis_db, iob_db, postgres
- Double-entry ledger conservation & non-negative balance invariants
- Lien/Watch timeout default-to-refund safety invariant
- Tamper-evident hash-chained audit_log verification
- Live account_behavior_profile rolling update correctness
- Distinct bank characters (SBI retail/low-ticket vs AXIS young/UPI/bursty/new vs IOB business/cash-like)
- Seeded generator reproducibility & 6-month history + hard negatives + separate ground_truth
"""

from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timedelta

import pytest

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.audit import append_audit_log, verify_audit_chain
from adsl_core.config import get_settings
from adsl_core.db import get_conn
from adsl_core.ledger import (
    execute_double_entry_settlement,
    expire_due_holds_to_refund,
    place_lien_or_watch_hold,
)
from adsl_core.signing import tokenize_account
from simulator.persona_generator import SeededPersonaGenerator


REQUIRED_BANK_TABLES = {
    "customers",
    "accounts",
    "devices",
    "transactions",
    "account_behavior_profile",
    "lien_holds",
    "ledger_entries",
    "honeypot_sessions",
}

REQUIRED_CENTRAL_TABLES = {
    "cross_bank_edges",
    "shadow_edges",
    "cases",
    "reviews",
    "model_registry",
    "audit_log",
    "reports",
    "evidence_requests",
    "ground_truth",
}


def test_phase1_tables_and_existing_data_preserved():
    settings = get_settings()
    for bank in settings.bank_names:
        with get_conn(bank) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
                )
                tables = {r[0] for r in cur.fetchall()}
                missing = REQUIRED_BANK_TABLES - tables
                assert not missing, f"{bank} missing tables: {missing}"

                # Existing pre-Phase1 1000 accounts preserved + Phase 1 persona accounts added
                cur.execute("SELECT COUNT(*) FROM accounts")
                acc_cnt = cur.fetchone()[0]
                assert acc_cnt > 1000, f"{bank} expected >1000 preserved+new accounts, got {acc_cnt}"

                # Ensure no ground_truth table leaks into isolated bank DBs
                assert "ground_truth" not in tables

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'")
            ctables = {r[0] for r in cur.fetchall()}
            missing_c = REQUIRED_CENTRAL_TABLES - ctables
            assert not missing_c, f"Central DB missing tables: {missing_c}"


def test_ledger_double_entry_conservation_and_non_negative_balances():
    settings = get_settings()
    for bank in settings.bank_names:
        with get_conn(bank) as conn:
            with conn.cursor() as cur:
                # Every balance must be non-negative
                cur.execute("SELECT COUNT(*) FROM accounts WHERE current_balance < 0 OR held_balance < 0")
                assert cur.fetchone()[0] == 0

                cur.execute("SELECT COUNT(*) FROM ledger_entries WHERE balance_after < 0 OR amount <= 0")
                assert cur.fetchone()[0] == 0

                # Every tx_group_id must conserve funds: SUM(DEBIT) == SUM(CREDIT)
                cur.execute(
                    """
                    SELECT tx_group_id,
                           SUM(CASE WHEN entry_side = 'DEBIT' THEN amount ELSE 0 END) AS debits,
                           SUM(CASE WHEN entry_side = 'CREDIT' THEN amount ELSE 0 END) AS credits
                    FROM ledger_entries
                    GROUP BY tx_group_id
                    HAVING SUM(CASE WHEN entry_side = 'DEBIT' THEN amount ELSE 0 END)
                        <> SUM(CASE WHEN entry_side = 'CREDIT' THEN amount ELSE 0 END)
                    """
                )
                imbalanced = cur.fetchall()
                assert len(imbalanced) == 0, f"{bank} imbalanced ledger groups: {imbalanced[:5]}"


def test_live_settlement_profile_update_and_hold_timeout_refund():
    """
    Tests live single-transaction double-entry settlement, incremental account_behavior_profile
    updates, and lien_holds TTL timeout default-to-refund inside test accounts that are cleaned up.
    """
    suffix = uuid.uuid4().hex[:8].upper()
    s_acc = f"SBI-TEST-{suffix}-S"
    r_acc = f"AXIS-TEST-{suffix}-R"
    tx_id = f"TXN_TEST_{suffix}"

    with get_conn("SBI") as sconn:
        with sconn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO accounts (account_id, account_number, customer_name, phone_number, account_type, current_balance, held_balance, account_created_date, home_location)
                VALUES (%s, %s, 'Test Sender', %s, 'SAVINGS', 100000, 0, CURRENT_DATE, 'Chennai')
                """,
                (s_acc, f"88{suffix[:8]}", f"77{suffix[:8]}"),
            )
            cur.execute("INSERT INTO account_behavior_profile (account_id, bank_name) VALUES (%s, 'SBI')", (s_acc,))

    with get_conn("AXIS") as rconn:
        with rconn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO accounts (account_id, account_number, customer_name, phone_number, account_type, current_balance, held_balance, account_created_date, home_location)
                VALUES (%s, %s, 'Test Receiver', %s, 'SAVINGS', 20000, 0, CURRENT_DATE, 'Bengaluru')
                """,
                (r_acc, f"99{suffix[:8]}", f"66{suffix[:8]}"),
            )
            cur.execute("INSERT INTO account_behavior_profile (account_id, bank_name) VALUES (%s, 'AXIS')", (r_acc,))

    try:
        with get_conn("SBI") as sconn, get_conn("AXIS") as rconn, get_conn("CENTRAL") as cconn:
            now_ts = datetime.utcnow().replace(microsecond=0)
            res = execute_double_entry_settlement(
                {"SBI": sconn, "AXIS": rconn},
                transaction_id=tx_id,
                sender_bank="SBI",
                sender_account_id=s_acc,
                receiver_bank="AXIS",
                receiver_account_id=r_acc,
                amount=12500,
                channel="UPI",
                tx_ts=now_ts,
                device_id=None,
                device_ip="Mobile:103.1.2.3",
                location="Chennai",
                recipient_is_new=True,
                simulation_source="PYTEST_PHASE1",
                central_conn=cconn,
            )
            assert res["sender_balance_after"] == 87500
            assert res["receiver_balance_after"] == 32500
            assert res["sender_token"] == tokenize_account("SBI", s_acc)

            # Verify rolling behavior profile updated
            with sconn.cursor() as scur:
                scur.execute(
                    "SELECT tx_count_total, sent_count, total_sent, upi_count, cross_bank_count, fan_out_unique FROM account_behavior_profile WHERE account_id = %s",
                    (s_acc,),
                )
                s_prof = scur.fetchone()
                assert s_prof == (1, 1, 12500, 1, 1, 1)

            with rconn.cursor() as rcur:
                rcur.execute(
                    "SELECT tx_count_total, received_count, total_received, fan_in_unique FROM account_behavior_profile WHERE account_id = %s",
                    (r_acc,),
                )
                r_prof = rcur.fetchone()
                assert r_prof == (1, 1, 12500, 1)

            # Verify tokenized edge in central DB
            with cconn.cursor() as ccur:
                ccur.execute("SELECT sender_token, receiver_token, amount FROM cross_bank_edges WHERE transaction_id = %s", (tx_id,))
                edge = ccur.fetchone()
                assert edge == (tokenize_account("SBI", s_acc), tokenize_account("AXIS", r_acc), 12500)

            # Verify hold + expiration default refund
            hold_res = place_lien_or_watch_hold(
                sconn,
                transaction_id=f"{tx_id}_H",
                account_id=s_acc,
                bank_name="SBI",
                amount=10000,
                hold_type="WATCH",
                ttl_seconds=60,
                now_ts=now_ts,
            )
            assert hold_res["available_after"] == 77500
            assert hold_res["held_after"] == 10000

            refunded = expire_due_holds_to_refund(sconn, as_of_ts=now_ts + timedelta(seconds=120))
            assert hold_res["hold_id"] in refunded

            with sconn.cursor() as scur:
                scur.execute("SELECT current_balance, held_balance FROM accounts WHERE account_id = %s", (s_acc,))
                assert scur.fetchone() == (87500, 0)
                scur.execute("SELECT status FROM lien_holds WHERE hold_id = %s", (hold_res["hold_id"],))
                assert scur.fetchone()[0] == "EXPIRED_REFUND"
    finally:
        with get_conn("SBI") as sconn:
            with sconn.cursor() as scur:
                scur.execute("DELETE FROM ledger_entries WHERE transaction_id LIKE %s", (f"{tx_id}%",))
                scur.execute("DELETE FROM transactions WHERE transaction_id = %s", (tx_id,))
                scur.execute("DELETE FROM accounts WHERE account_id = %s", (s_acc,))
        with get_conn("AXIS") as rconn:
            with rconn.cursor() as rcur:
                rcur.execute("DELETE FROM ledger_entries WHERE transaction_id LIKE %s", (f"{tx_id}%",))
                rcur.execute("DELETE FROM transactions WHERE transaction_id = %s", (tx_id,))
                rcur.execute("DELETE FROM accounts WHERE account_id = %s", (r_acc,))
        with get_conn("CENTRAL") as cconn:
            with cconn.cursor() as ccur:
                ccur.execute("DELETE FROM cross_bank_edges WHERE transaction_id = %s", (tx_id,))


def test_audit_log_tamper_evidence():
    entry = append_audit_log(
        actor="pytest_phase1",
        action="VERIFY_HASH_CHAIN",
        resource_type="TEST",
        resource_id=uuid.uuid4().hex[:8],
    )
    assert len(entry["entry_hash"]) == 64

    with get_conn("CENTRAL") as conn:
        ok, err = verify_audit_chain(conn)
        assert ok is True, err

        # Simulate in-transaction tamper (temporarily bypassing Phase 8 trigger in-tx), verify detection, then rollback
        with conn.cursor() as cur:
            cur.execute(
                """
                DO $$
                BEGIN
                    IF EXISTS (SELECT 1 FROM pg_trigger WHERE tgname = 'trg_prevent_audit_log_mutation') THEN
                        ALTER TABLE audit_log DISABLE TRIGGER trg_prevent_audit_log_mutation;
                    END IF;
                END $$;
                """
            )
            cur.execute("UPDATE audit_log SET action = 'TAMPERED' WHERE audit_id = %s", (entry["audit_id"],))
            ok_tamper, msg_tamper = verify_audit_chain(conn)
            assert ok_tamper is False
            assert "mismatch" in (msg_tamper or "")
        conn.rollback()


def test_bank_character_differentiation_and_persona_stats_sane():
    stats = {}
    for bank in ("SBI", "AXIS", "IOB"):
        with get_conn(bank) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        COUNT(*) AS n_accs,
                        AVG(CASE WHEN persona IN ('salaried', 'pensioner') THEN 1.0 ELSE 0.0 END) AS retail_sal_pen_share,
                        AVG(CASE WHEN persona IN ('merchant', 'small_business') THEN 1.0 ELSE 0.0 END) AS biz_share,
                        AVG(CASE WHEN account_created_date >= DATE '2026-10-15' THEN 1.0 ELSE 0.0 END) AS new_acc_share,
                        SUM(CASE WHEN is_dormant THEN 1 ELSE 0 END) AS dormant_cnt
                    FROM accounts
                    WHERE account_id LIKE %s
                    """,
                    (f"{bank}-P1-%",),
                )
                n_accs, sal_pen, biz, new_sh, dormant = cur.fetchone()

                cur.execute(
                    """
                    SELECT
                        AVG(CASE WHEN age_band IN ('18_25', '26_35') THEN 1.0 ELSE 0.0 END) AS young_share
                    FROM customers
                    WHERE customer_id LIKE %s
                    """,
                    (f"CUST_{bank}_%",),
                )
                young_sh = cur.fetchone()[0]

                cur.execute(
                    """
                    SELECT
                        COUNT(*) AS tx_cnt,
                        AVG(amount) AS avg_amt,
                        AVG(CASE WHEN channel = 'UPI' THEN 1.0 ELSE 0.0 END) AS upi_share,
                        AVG(CASE WHEN channel IN ('CASH_AGENT', 'CASH_DEPOSIT', 'CASH_WITHDRAWAL', 'ATM') THEN 1.0 ELSE 0.0 END) AS cash_share,
                        EXTRACT(EPOCH FROM (MAX(ts) - MIN(ts))) / 86400.0 AS span_days
                    FROM transactions
                    WHERE seed_tag = 'P1_SEED_20261214' AND sender_bank = %s
                    """,
                    (bank,),
                )
                tx_cnt, avg_amt, upi_sh, cash_sh, span_days = cur.fetchone()

                cur.execute("SELECT COUNT(*) FROM account_behavior_profile WHERE account_id LIKE %s AND tx_count_total > 0", (f"{bank}-P1-%",))
                active_profs = cur.fetchone()[0]

                stats[bank] = {
                    "n_accs": int(n_accs),
                    "sal_pen_share": float(sal_pen),
                    "biz_share": float(biz),
                    "new_acc_share": float(new_sh),
                    "dormant_cnt": int(dormant),
                    "young_share": float(young_sh),
                    "tx_cnt": int(tx_cnt),
                    "avg_amt": float(avg_amt),
                    "upi_share": float(upi_sh),
                    "cash_share": float(cash_sh),
                    "span_days": float(span_days),
                    "active_profs": int(active_profs),
                }

    # Deliberately different bank characters verified statistically:
    # 1. SBI: largest retail base + salaried/pension heavy + smaller average ticket than IOB
    assert stats["SBI"]["n_accs"] > stats["AXIS"]["n_accs"] > stats["IOB"]["n_accs"]
    assert stats["SBI"]["sal_pen_share"] > 0.55
    assert stats["SBI"]["tx_cnt"] > stats["IOB"]["tx_cnt"]

    # 2. AXIS: young urban digital, highest UPI ratio, highest new-account fraction
    assert stats["AXIS"]["young_share"] > stats["SBI"]["young_share"]
    assert stats["AXIS"]["young_share"] > stats["IOB"]["young_share"]
    assert stats["AXIS"]["upi_share"] > 0.70
    assert stats["AXIS"]["upi_share"] > stats["SBI"]["upi_share"] > stats["IOB"]["upi_share"]
    assert stats["AXIS"]["new_acc_share"] > stats["SBI"]["new_acc_share"]

    # 3. IOB: smaller volume, business/merchant heavy, cash-like heavy, higher ticket amount
    assert stats["IOB"]["biz_share"] > 0.50
    assert stats["IOB"]["cash_share"] > stats["SBI"]["cash_share"]
    assert stats["IOB"]["cash_share"] > stats["AXIS"]["cash_share"]
    assert stats["IOB"]["avg_amt"] > stats["SBI"]["avg_amt"]

    # 4. 6-month (~180 days) span & dormant accounts present
    for bank in ("SBI", "AXIS", "IOB"):
        assert stats[bank]["span_days"] >= 165.0
        assert stats[bank]["dormant_cnt"] >= 1
        assert stats[bank]["active_profs"] >= 10


def test_ground_truth_hard_negatives_and_seed_determinism():
    with get_conn("CENTRAL") as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT pattern_type, COUNT(*)
                FROM ground_truth
                WHERE seed_tag = 'P1_SEED_20261214' AND is_hard_negative = TRUE
                GROUP BY pattern_type
                """
            )
            hn = dict(cur.fetchall())
            for expected_pattern in ("PAYROLL_FANOUT", "RENT_COLLECTION", "BUSINESS_FANIN", "GENUINE_LARGE_EMERGENCY"):
                assert hn.get(expected_pattern, 0) > 0, f"Missing hard negative {expected_pattern}"

            cur.execute(
                "SELECT COUNT(*) FROM ground_truth WHERE seed_tag = 'P1_SEED_20261214' AND label = 'MULE'"
            )
            assert cur.fetchone()[0] > 0

    # Seed determinism sanity check (skip_if_seeded idempotency + identical deterministic IDs for same seed)
    g1 = SeededPersonaGenerator(seed=777, seed_tag="DET_CHECK")
    g2 = SeededPersonaGenerator(seed=777, seed_tag="DET_CHECK")
    assert g1._det_id("TXN", "A") == g2._det_id("TXN", "A")
    assert g1._led_id() == g2._led_id()
    assert g1._weighted_choice({"a": 0.4, "b": 0.6}) == g2._weighted_choice({"a": 0.4, "b": 0.6})
