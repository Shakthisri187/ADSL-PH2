"""
Idempotent additive Phase 1 migration & non-destructive backfill script.
Applies plain SQL migrations to sbi_db, axis_db, iob_db, and central postgres DB,
then safely backfills new columns/tables for existing rows without deleting or altering
existing ledger history.
"""

from __future__ import annotations

import os
import sys
import hashlib
import json

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.config import get_settings
from adsl_core.db import apply_sql_migrations, get_conn
from adsl_core.logging import get_logger, set_request_id
from adsl_core.signing import tokenize_account
from adsl_core.audit import append_audit_log

logger = get_logger(__name__)

BANK_MIGRATIONS_DIR = os.path.join(BACKEND_DIR, "migrations", "bank")
CENTRAL_MIGRATIONS_DIR = os.path.join(BACKEND_DIR, "migrations", "central")

BANK_DEFAULT_PROFILE = {
    "SBI": ("salaried", "RETAIL", "FULL_KYC", "36_50"),
    "AXIS": ("freelancer", "DIGITAL_URBAN", "FULL_KYC", "26_35"),
    "IOB": ("merchant", "REGIONAL_COMMERCIAL", "ENHANCED_KYC", "36_50"),
}


def backfill_existing_bank_data(bank_name: str) -> dict:
    default_persona, default_segment, default_kyc, default_age = BANK_DEFAULT_PROFILE[bank_name]
    stats = {"customers_created": 0, "devices_created": 0, "tx_backfilled": 0, "profiles_seeded": 0}

    with get_conn(bank_name) as conn:
        with conn.cursor() as cur:
            # 1. Ensure existing accounts have a customer record + customer_id
            cur.execute(
                """
                SELECT a.account_id, a.customer_name, COALESCE(a.home_location, 'Chennai'),
                       a.account_type, a.account_created_date,
                       p.occupation
                FROM accounts a
                LEFT JOIN personal_profiles p ON p.account_id = a.account_id
                WHERE a.customer_id IS NULL
                """
            )
            acc_rows = cur.fetchall()
            for acc_id, cust_name, city, acc_type, created_dt, occ in acc_rows:
                cust_id = f"CUST_{bank_name}_{hashlib.sha1(acc_id.encode()).hexdigest()[:10].upper()}"
                persona = "merchant" if (acc_type or "").upper() == "BUSINESS" else default_persona
                occupation = occ or ("Business Owner" if persona == "merchant" else "Salaried Employee")
                cur.execute(
                    """
                    INSERT INTO customers (
                        customer_id, full_name, kyc_tier, age_band, occupation, city, persona, segment
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (customer_id) DO NOTHING
                    """,
                    (cust_id, cust_name, default_kyc, default_age, occupation, city, persona, default_segment),
                )
                cur.execute(
                    """
                    UPDATE accounts
                    SET customer_id = %s,
                        persona = COALESCE(persona, %s),
                        kyc_tier = COALESCE(kyc_tier, %s),
                        opened_at = COALESCE(opened_at, account_created_date::timestamp)
                    WHERE account_id = %s
                    """,
                    (cust_id, persona, default_kyc, acc_id),
                )
                stats["customers_created"] += 1

            # 2. Ensure every account has at least one baseline trusted device
            cur.execute(
                """
                SELECT a.account_id
                FROM accounts a
                LEFT JOIN devices d ON d.account_id = a.account_id
                WHERE d.device_id IS NULL
                """
            )
            no_dev = [r[0] for r in cur.fetchall()]
            for acc_id in no_dev:
                dev_id = f"DEV_{bank_name}_{hashlib.sha1(acc_id.encode()).hexdigest()[:10].upper()}"
                fp = f"FP_{hashlib.sha256((acc_id + ':primary').encode()).hexdigest()[:16]}"
                cur.execute(
                    """
                    INSERT INTO devices (
                        device_id, account_id, device_fingerprint, device_type, os_family, is_trusted
                    ) VALUES (%s, %s, %s, 'Mobile', 'Android', TRUE)
                    ON CONFLICT (device_id) DO NOTHING
                    """,
                    (dev_id, acc_id, fp),
                )
                stats["devices_created"] += 1

            # 3. Backfill additive transaction columns where missing
            cur.execute(
                """
                UPDATE transactions
                SET channel = COALESCE(channel, transaction_type),
                    ts = COALESCE(ts, transaction_timestamp),
                    lifecycle_state = CASE
                        WHEN transaction_status = 'COMPLETED' THEN 'SETTLED'
                        WHEN transaction_status = 'HONEYPOT' THEN 'HELD_SHADOW'
                        WHEN transaction_status = 'LIEN_APPLIED' THEN 'HELD'
                        WHEN transaction_status = 'MONITORING' THEN 'HELD_WATCH'
                        ELSE COALESCE(lifecycle_state, 'SETTLED')
                    END
                WHERE channel IS NULL OR ts IS NULL
                """
            )
            stats["tx_backfilled"] = cur.rowcount

            # Fill counterpart_token for rows without it (batch by distinct counterpart)
            cur.execute(
                """
                SELECT id, sender_account_id, sender_bank, receiver_account_id, receiver_bank
                FROM transactions
                WHERE counterpart_token IS NULL
                """
            )
            missing_tok_rows = cur.fetchall()
            for tx_pk, s_acc, s_bk, r_acc, r_bk in missing_tok_rows:
                cp_bank, cp_acc = (r_bk, r_acc) if s_bk == bank_name else (s_bk, s_acc)
                tok = tokenize_account(cp_bank, cp_acc)
                cur.execute("UPDATE transactions SET counterpart_token = %s WHERE id = %s", (tok, tx_pk))

            # 4. Seed initial account_behavior_profile rows from existing transaction aggregates
            cur.execute(
                """
                INSERT INTO account_behavior_profile (
                    account_id, bank_name, tx_count_total, sent_count, received_count,
                    total_sent, total_received, rolling_avg_amount, rolling_max_amount,
                    upi_count, cross_bank_count, night_tx_count, last_tx_ts
                )
                SELECT
                    a.account_id,
                    %s,
                    COALESCE(agg.tx_cnt, 0),
                    COALESCE(agg.sent_cnt, 0),
                    COALESCE(agg.recv_cnt, 0),
                    COALESCE(agg.tot_sent, 0),
                    COALESCE(agg.tot_recv, 0),
                    COALESCE(agg.avg_amt, 0.0),
                    COALESCE(agg.max_amt, 0),
                    COALESCE(agg.upi_cnt, 0),
                    COALESCE(agg.xb_cnt, 0),
                    COALESCE(agg.night_cnt, 0),
                    agg.last_ts
                FROM accounts a
                LEFT JOIN (
                    SELECT
                        acc_id,
                        COUNT(*) AS tx_cnt,
                        COUNT(*) FILTER (WHERE role = 'S') AS sent_cnt,
                        COUNT(*) FILTER (WHERE role = 'R') AS recv_cnt,
                        COALESCE(SUM(amount) FILTER (WHERE role = 'S'), 0) AS tot_sent,
                        COALESCE(SUM(amount) FILTER (WHERE role = 'R'), 0) AS tot_recv,
                        COALESCE(AVG(amount), 0.0) AS avg_amt,
                        COALESCE(MAX(amount), 0) AS max_amt,
                        COUNT(*) FILTER (WHERE ch = 'UPI') AS upi_cnt,
                        COUNT(*) FILTER (WHERE is_xb) AS xb_cnt,
                        COUNT(*) FILTER (WHERE hr >= 22 OR hr < 6) AS night_cnt,
                        MAX(tx_ts) AS last_ts
                    FROM (
                        SELECT sender_account_id AS acc_id, 'S' AS role, amount,
                               COALESCE(channel, transaction_type) AS ch,
                               (sender_bank <> receiver_bank) AS is_xb,
                               EXTRACT(HOUR FROM COALESCE(ts, transaction_timestamp)) AS hr,
                               COALESCE(ts, transaction_timestamp) AS tx_ts
                        FROM transactions
                        WHERE sender_bank = %s
                        UNION ALL
                        SELECT receiver_account_id AS acc_id, 'R' AS role, amount,
                               COALESCE(channel, transaction_type) AS ch,
                               (sender_bank <> receiver_bank) AS is_xb,
                               EXTRACT(HOUR FROM COALESCE(ts, transaction_timestamp)) AS hr,
                               COALESCE(ts, transaction_timestamp) AS tx_ts
                        FROM transactions
                        WHERE receiver_bank = %s
                    ) t
                    GROUP BY acc_id
                ) agg ON agg.acc_id = a.account_id
                ON CONFLICT (account_id) DO NOTHING
                """,
                (bank_name, bank_name, bank_name),
            )
            stats["profiles_seeded"] = cur.rowcount

            # Update derived ratios on newly seeded rows where ratios are 0 and tx_count_total > 0
            cur.execute(
                """
                UPDATE account_behavior_profile
                SET upi_ratio = ROUND((upi_count::numeric / tx_count_total), 4),
                    cross_bank_ratio = ROUND((cross_bank_count::numeric / tx_count_total), 4),
                    night_tx_ratio = ROUND((night_tx_count::numeric / tx_count_total), 4)
                WHERE tx_count_total > 0 AND upi_ratio = 0 AND cross_bank_ratio = 0 AND night_tx_ratio = 0
                """
            )

    return stats


def run_phase1_migrations() -> dict:
    set_request_id("phase1_migrate")
    settings = get_settings()
    summary = {"central": {}, "banks": {}}

    central_applied = apply_sql_migrations("CENTRAL", CENTRAL_MIGRATIONS_DIR)
    summary["central"]["applied"] = central_applied

    for bank in settings.bank_names:
        applied = apply_sql_migrations(bank, BANK_MIGRATIONS_DIR)
        backfill_stats = backfill_existing_bank_data(bank)
        summary["banks"][bank] = {"applied": applied, "backfill": backfill_stats}

    audit_res = append_audit_log(
        actor="phase1_migration_runner",
        action="APPLY_ADDITIVE_MIGRATIONS",
        resource_type="SCHEMA",
        resource_id="phase1_001",
        bank_scope="CONSORTIUM",
        payload=summary,
    )
    summary["audit_event"] = audit_res["event_id"]
    logger.info("Phase 1 migrations complete", extra={"extra_fields": summary})
    return summary


if __name__ == "__main__":
    res = run_phase1_migrations()
    print(json.dumps(res, indent=2, default=str))
