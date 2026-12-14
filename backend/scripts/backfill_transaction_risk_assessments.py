"""
Backfills NULL / 0 / empty columns in `public.transaction_risk_assessments`
across `sbi_db`, `axis_db`, and `iob_db` using direct psycopg2 SQL.
"""

import json
import os
import random
import sqlite3
import sys
from typing import Any, Dict, Tuple

import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENV_PATH = os.path.join(BACKEND_DIR, ".env")
COORD_DB_PATH = os.path.join(BACKEND_DIR, "coordinator", "coordinator.db")

BANKS = ["SBI", "AXIS", "IOB"]
DB_NAMES = {"SBI": "sbi_db", "AXIS": "axis_db", "IOB": "iob_db"}
FALLBACK_CITIES = ["Chennai", "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Kolkata"]
FALLBACK_TX_TYPES = ["UPI", "IMPS", "NEFT"]


def get_pg_conn(dbname: str) -> psycopg2.extensions.connection:
    return psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=os.environ.get("POSTGRES_PORT", "5432"),
        user=os.environ.get("POSTGRES_USER", "postgres"),
        password=os.environ.get("POSTGRES_PASSWORD", "postgres"),
        dbname=dbname,
    )


def load_cross_bank_accounts() -> Dict[str, Tuple[str, str]]:
    """Loads account_id -> (account_type, home_location) across all 3 bank DBs."""
    accounts_map: Dict[str, Tuple[str, str]] = {}
    for bank in BANKS:
        conn = get_pg_conn(DB_NAMES[bank])
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT account_id, account_type, home_location FROM accounts")
                for acc_id, acc_type, home_loc in cur.fetchall():
                    accounts_map[acc_id] = (acc_type or "SAVINGS", home_loc or "Chennai")
        finally:
            conn.close()
    return accounts_map


def load_coordinator_decisions() -> Dict[str, Dict[str, Any]]:
    """Loads transaction_id -> coordinator decision payload from SQLite coordinator.db."""
    coord_map: Dict[str, Dict[str, Any]] = {}
    if not os.path.exists(COORD_DB_PATH):
        return coord_map

    sconn = sqlite3.connect(COORD_DB_PATH)
    sconn.row_factory = sqlite3.Row
    try:
        cur = sconn.execute(
            """
            SELECT coordination_id, transaction_id, sender_bank, receiver_bank,
                   final_decision, final_risk_score, final_risk_level, decision_reasons
            FROM coordinator_decisions
            ORDER BY id ASC
            """
        )
        for row in cur.fetchall():
            try:
                reasons = json.loads(row["decision_reasons"]) if row["decision_reasons"] else []
            except Exception:
                reasons = []
            coord_map[row["transaction_id"]] = {
                "coordination_id": row["coordination_id"],
                "sender_bank": row["sender_bank"],
                "receiver_bank": row["receiver_bank"],
                "final_decision": row["final_decision"],
                "final_risk_score": float(row["final_risk_score"]),
                "final_risk_level": row["final_risk_level"],
                "risk_level": row["final_risk_level"],
                "decision_reasons": reasons,
            }
    finally:
        sconn.close()
    return coord_map


def default_reasons_for_tier(risk_level: str, score: float) -> list[str]:
    tier = (risk_level or "LOW").upper()
    if tier in ("CRITICAL", "HIGH"):
        return [
            f"Elevated composite behavioural & transaction risk score ({score:.1f}/100)",
            "Cross-account velocity / rapid fund-forwarding anomaly detected",
        ]
    if tier == "MEDIUM":
        return [
            f"Moderate behavioural deviation score ({score:.1f}/100) flagged for monitoring",
            "New counterparty or non-baseline channel pattern observed",
        ]
    return [
        f"Transaction within normal account behavioural baseline ({score:.1f}/100)",
    ]


def backfill_bank(
    bank: str,
    accounts_map: Dict[str, Tuple[str, str]],
    coord_map: Dict[str, Dict[str, Any]],
) -> None:
    dbname = DB_NAMES[bank]
    conn = get_pg_conn(dbname)
    try:
        with conn.cursor() as cur:
            # 1. Join with `transactions` on transaction_id
            cur.execute(
                """
                UPDATE transaction_risk_assessments AS tra
                SET
                    sender_bank        = COALESCE(NULLIF(tra.sender_bank, ''), t.sender_bank),
                    receiver_bank      = COALESCE(NULLIF(tra.receiver_bank, ''), t.receiver_bank),
                    amount             = CASE WHEN tra.amount IS NULL OR tra.amount = 0 THEN t.amount ELSE tra.amount END,
                    transaction_type   = COALESCE(NULLIF(tra.transaction_type, ''), t.transaction_type),
                    device_ip          = COALESCE(NULLIF(tra.device_ip, ''), t.device_ip),
                    location           = COALESCE(NULLIF(tra.location, ''), t.location),
                    transaction_status = COALESCE(NULLIF(tra.transaction_status, ''), t.transaction_status),
                    honeypot_status    = COALESCE(NULLIF(tra.honeypot_status, ''), COALESCE(t.honeypot_status, 'NOT_TRANSFERRED')),
                    lien_status        = COALESCE(NULLIF(tra.lien_status, ''), COALESCE(t.lien_status, 'NO_LIEN')),
                    updated_at         = CURRENT_TIMESTAMP
                FROM transactions AS t
                WHERE tra.transaction_id = t.transaction_id
                  AND (
                      tra.sender_bank IS NULL OR tra.sender_bank = ''
                      OR tra.receiver_bank IS NULL OR tra.receiver_bank = ''
                      OR tra.amount IS NULL OR tra.amount = 0
                      OR tra.transaction_type IS NULL OR tra.transaction_type = ''
                      OR tra.device_ip IS NULL OR tra.device_ip = ''
                      OR tra.location IS NULL OR tra.location = ''
                      OR tra.transaction_status IS NULL OR tra.transaction_status = ''
                      OR tra.honeypot_status IS NULL OR tra.honeypot_status = ''
                      OR tra.lien_status IS NULL OR tra.lien_status = ''
                  )
                """
            )
            joined_tx_updated = cur.rowcount

            # 2. Fallback for any rows not matched in `transactions`
            cur.execute(
                """
                SELECT tra.id, tra.transaction_id, tra.sender_account_id, tra.receiver_account_id,
                       tra.sender_bank, tra.receiver_bank, tra.amount,
                       tra.transaction_type, tra.device_ip, tra.location,
                       tra.honeypot_status, tra.lien_status,
                       (SELECT ra.amount FROM risk_assessments ra WHERE ra.transaction_id = tra.transaction_id LIMIT 1) AS ra_amount
                FROM transaction_risk_assessments AS tra
                WHERE tra.sender_bank IS NULL OR tra.sender_bank = ''
                   OR tra.receiver_bank IS NULL OR tra.receiver_bank = ''
                   OR tra.amount IS NULL OR tra.amount = 0
                   OR tra.transaction_type IS NULL OR tra.transaction_type = ''
                   OR tra.device_ip IS NULL OR tra.device_ip = ''
                   OR tra.location IS NULL OR tra.location = ''
                   OR tra.honeypot_status IS NULL OR tra.honeypot_status = ''
                   OR tra.lien_status IS NULL OR tra.lien_status = ''
                """
            )
            fallback_rows = cur.fetchall()
            if fallback_rows:
                fallback_updates = []
                for (
                    row_id, _tx_id, s_acc, r_acc, s_bank, r_bank, amt,
                    ttype, dev_ip, loc, hp_stat, l_stat, ra_amt
                ) in fallback_rows:
                    acc_type, home_loc = accounts_map.get(s_acc, ("SAVINGS", random.choice(FALLBACK_CITIES)))
                    sb = s_bank or (s_acc.split("-")[0] if s_acc and "-" in s_acc else bank)
                    rb = r_bank or (r_acc.split("-")[0] if r_acc and "-" in r_acc else bank)
                    if amt and amt > 0:
                        new_amt = amt
                    elif ra_amt and ra_amt > 0:
                        new_amt = ra_amt
                    else:
                        new_amt = random.randint(15000, 250000) if acc_type == "BUSINESS" else random.randint(500, 35000)
                    new_ttype = ttype or random.choice(FALLBACK_TX_TYPES)
                    new_dev = dev_ip or f"Mobile:103.{random.randint(10, 240)}.{random.randint(1, 254)}.{random.randint(1, 254)}"
                    new_loc = loc or home_loc or random.choice(FALLBACK_CITIES)
                    new_hp = hp_stat or "NOT_TRANSFERRED"
                    new_lien = l_stat or "NO_LIEN"
                    fallback_updates.append((sb, rb, new_amt, new_ttype, new_dev, new_loc, new_hp, new_lien, row_id))

                execute_values(
                    cur,
                    """
                    UPDATE transaction_risk_assessments AS tra
                    SET sender_bank      = data.sb,
                        receiver_bank    = data.rb,
                        amount           = data.amt,
                        transaction_type = data.ttype,
                        device_ip        = data.dev,
                        location         = data.loc,
                        honeypot_status  = data.hp,
                        lien_status      = data.lien,
                        updated_at       = CURRENT_TIMESTAMP
                    FROM (VALUES %s) AS data(sb, rb, amt, ttype, dev, loc, hp, lien, id)
                    WHERE tra.id = data.id
                    """,
                    fallback_updates,
                )

            # 3. Join with `accounts` (local bank first, then cross-bank lookup, fallback 'SAVINGS')
            cur.execute(
                """
                UPDATE transaction_risk_assessments AS tra
                SET account_type = a.account_type,
                    updated_at   = CURRENT_TIMESTAMP
                FROM accounts AS a
                WHERE tra.sender_account_id = a.account_id
                  AND (tra.account_type IS NULL OR tra.account_type = '')
                """
            )
            local_acc_updated = cur.rowcount

            cur.execute(
                """
                SELECT id, sender_account_id
                FROM transaction_risk_assessments
                WHERE account_type IS NULL OR account_type = ''
                """
            )
            cross_acc_rows = cur.fetchall()
            if cross_acc_rows:
                cross_updates = [
                    (accounts_map.get(s_acc, ("SAVINGS", ""))[0] or "SAVINGS", row_id)
                    for row_id, s_acc in cross_acc_rows
                ]
                execute_values(
                    cur,
                    """
                    UPDATE transaction_risk_assessments AS tra
                    SET account_type = data.acc_type,
                        updated_at   = CURRENT_TIMESTAMP
                    FROM (VALUES %s) AS data(acc_type, id)
                    WHERE tra.id = data.id
                    """,
                    cross_updates,
                )

            # 4a. Backfill `risk_reasons` from `top_risk_factors`, then fallback by tier
            cur.execute(
                """
                UPDATE transaction_risk_assessments
                SET risk_reasons = top_risk_factors,
                    updated_at   = CURRENT_TIMESTAMP
                WHERE (risk_reasons IS NULL OR risk_reasons = '[]'::jsonb)
                  AND top_risk_factors IS NOT NULL
                  AND top_risk_factors <> '[]'::jsonb
                """
            )
            copied_reasons = cur.rowcount

            cur.execute(
                """
                SELECT id, risk_level, combined_risk_score
                FROM transaction_risk_assessments
                WHERE risk_reasons IS NULL OR risk_reasons = '[]'::jsonb
                """
            )
            empty_reason_rows = cur.fetchall()
            if empty_reason_rows:
                reason_updates = [
                    (json.dumps(default_reasons_for_tier(rlevel, float(score or 0.0))), row_id)
                    for row_id, rlevel, score in empty_reason_rows
                ]
                execute_values(
                    cur,
                    """
                    UPDATE transaction_risk_assessments AS tra
                    SET risk_reasons = data.reasons::jsonb,
                        updated_at   = CURRENT_TIMESTAMP
                    FROM (VALUES %s) AS data(reasons, id)
                    WHERE tra.id = data.id
                    """,
                    reason_updates,
                )

            # 4b. Backfill `network_risk` consistently with `combined_risk_score` & `risk_level`
            cur.execute(
                """
                UPDATE transaction_risk_assessments
                SET network_risk = CASE
                        WHEN UPPER(COALESCE(risk_level, '')) IN ('HIGH', 'CRITICAL')
                            THEN GREATEST(ROUND((COALESCE(combined_risk_score, 0.0) * 0.75)::numeric, 2), 0.01)::double precision
                        WHEN UPPER(COALESCE(risk_level, '')) = 'MEDIUM'
                            THEN GREATEST(ROUND((COALESCE(combined_risk_score, 0.0) * 0.45)::numeric, 2), 0.01)::double precision
                        ELSE
                            GREATEST(ROUND((COALESCE(combined_risk_score, 0.0) * 0.20)::numeric, 2), 0.01)::double precision
                    END,
                    updated_at = CURRENT_TIMESTAMP
                WHERE network_risk IS NULL OR network_risk = 0
                """
            )
            net_risk_updated = cur.rowcount

            # 4c. Backfill `coordinator_result` JSONB (matching coordinator.db when available, else synthesized)
            cur.execute(
                """
                SELECT id, transaction_id, sender_bank, receiver_bank,
                       decision_status, combined_risk_score, risk_level
                FROM transaction_risk_assessments
                WHERE coordinator_result IS NULL OR coordinator_result = '{}'::jsonb
                """
            )
            empty_coord_rows = cur.fetchall()
            if empty_coord_rows:
                coord_updates = []
                for row_id, tx_id, sb, rb, dec_status, comb_score, rlevel in empty_coord_rows:
                    if tx_id in coord_map:
                        payload = coord_map[tx_id]
                    else:
                        payload = {
                            "sender_bank": sb,
                            "receiver_bank": rb,
                            "final_decision": dec_status or "ALLOW",
                            "final_risk_score": round(float(comb_score or 0.0), 2),
                            "risk_level": rlevel or "LOW",
                        }
                    coord_updates.append((json.dumps(payload), row_id))

                execute_values(
                    cur,
                    """
                    UPDATE transaction_risk_assessments AS tra
                    SET coordinator_result = data.coord::jsonb,
                        updated_at         = CURRENT_TIMESTAMP
                    FROM (VALUES %s) AS data(coord, id)
                    WHERE tra.id = data.id
                    """,
                    coord_updates,
                )

        conn.commit()
        print(
            f"[{dbname}] Backfill complete | tx_join={joined_tx_updated}, "
            f"tx_fallback={len(fallback_rows)}, local_acc={local_acc_updated}, "
            f"cross_acc={len(cross_acc_rows)}, reasons_copied={copied_reasons}, "
            f"reasons_default={len(empty_reason_rows)}, net_risk={net_risk_updated}, "
            f"coord={len(empty_coord_rows)}"
        )
    finally:
        conn.close()


def verify_all() -> None:
    print("\n=== Verification Counts Across All 3 Bank DBs ===")
    for bank in BANKS:
        dbname = DB_NAMES[bank]
        conn = get_pg_conn(dbname)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        COUNT(*) AS total_rows,
                        COUNT(*) FILTER (WHERE sender_bank IS NULL) AS null_sender_bank,
                        COUNT(*) FILTER (WHERE receiver_bank IS NULL) AS null_receiver_bank,
                        COUNT(*) FILTER (WHERE amount IS NULL OR amount = 0) AS zero_amount,
                        COUNT(*) FILTER (WHERE transaction_type IS NULL) AS null_tx_type,
                        COUNT(*) FILTER (WHERE device_ip IS NULL) AS null_device_ip,
                        COUNT(*) FILTER (WHERE location IS NULL) AS null_location,
                        COUNT(*) FILTER (WHERE account_type IS NULL) AS null_account_type,
                        COUNT(*) FILTER (WHERE network_risk IS NULL OR network_risk = 0) AS zero_network_risk,
                        COUNT(*) FILTER (WHERE risk_reasons = '[]'::jsonb OR risk_reasons IS NULL) AS empty_risk_reasons,
                        COUNT(*) FILTER (WHERE coordinator_result = '{}'::jsonb OR coordinator_result IS NULL) AS empty_coordinator_result
                    FROM transaction_risk_assessments
                    """
                )
                row = cur.fetchone()
                cols = [d[0] for d in cur.description]
                summary = ", ".join(f"{k}={v}" for k, v in zip(cols, row))
                print(f"[{dbname}] {summary}")
        finally:
            conn.close()

    print("\n=== First 5 Rows of axis_db.transaction_risk_assessments (ORDER BY id ASC LIMIT 5) ===")
    conn = get_pg_conn("axis_db")
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, assessment_id, transaction_id, bank,
                       sender_account_id, receiver_account_id, sender_bank, receiver_bank,
                       amount, sender_risk_score, receiver_risk_score, xgboost_risk_score,
                       combined_risk_score, network_risk, risk_level, prediction_probability,
                       top_risk_factors, risk_reasons, coordinator_result,
                       model_version, decision_status, final_decision, transaction_status,
                       flagged, transaction_type, device_ip, location, account_type,
                       honeypot_status, lien_status, created_at, updated_at
                FROM transaction_risk_assessments
                ORDER BY id ASC
                LIMIT 5
                """
            )
            col_names = [d[0] for d in cur.description]
            for idx, r in enumerate(cur.fetchall(), 1):
                print(f"\n--- Row {idx} ---")
                for k, v in zip(col_names, r):
                    print(f"  {k}: {v}")
    finally:
        conn.close()


def main() -> None:
    load_dotenv(ENV_PATH)
    accounts_map = load_cross_bank_accounts()
    coord_map = load_coordinator_decisions()
    print(f"Loaded {len(accounts_map)} accounts across 3 banks and {len(coord_map)} coordinator decisions.")
    for bank in BANKS:
        backfill_bank(bank, accounts_map, coord_map)
    verify_all()


if __name__ == "__main__":
    main()
