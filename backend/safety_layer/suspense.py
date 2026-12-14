"""
Internal Suspense Account Provisioning and Double-Entry Ledger Conservation Verification.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

import psycopg2

from adsl_core.errors import AccountingInvariantError

SUSPENSE_META = {
    "SBI": ("SUSPENSE_SBI", "999900000001", "9999000001", "Mumbai"),
    "AXIS": ("SUSPENSE_AXIS", "999900000002", "9999000002", "Bengaluru"),
    "IOB": ("SUSPENSE_IOB", "999900000003", "9999000003", "Chennai"),
}


def suspense_account_id(bank_name: str) -> str:
    b = bank_name.strip().upper()
    if b not in SUSPENSE_META:
        raise ValueError(f"Unsupported bank for suspense account: {bank_name}")
    return SUSPENSE_META[b][0]


def ensure_bank_suspense_account(cur: psycopg2.extensions.cursor, bank_name: str) -> str:
    """
    Idempotently guarantees the bank's internal suspense escrow account exists in accounts.
    Used for double-entry conservation of LIEN / WATCH / HONEYPOT escrowed funds.
    """
    b = bank_name.strip().upper()
    acc_id, acc_num, phone, city = SUSPENSE_META[b]
    cur.execute(
        """
        INSERT INTO accounts (
            account_id, account_number, customer_name, phone_number,
            account_type, current_balance, held_balance,
            account_created_date, home_location, account_status, account_classification
        ) VALUES (
            %s, %s, %s, %s,
            'BUSINESS', 0, 0,
            %s, %s, 'ACTIVE', 'BUSINESS'
        )
        ON CONFLICT (account_id) DO NOTHING
        """,
        (acc_id, acc_num, f"{b} Internal Suspense Account", phone, date(2020, 1, 1), city),
    )
    return acc_id


def verify_double_entry_conservation(
    conn: psycopg2.extensions.connection,
    *,
    tx_group_ids: Optional[List[str]] = None,
    raise_on_violation: bool = True,
) -> Dict[str, Any]:
    """
    Verifies accounting conservation across ledger_entries & accounts:
    1. Every tx_group_id balances SUM(DEBIT) == SUM(CREDIT).
    2. No account has negative current_balance, held_balance, watch_credited_balance, or honeypot_illusory_balance.
    """
    with conn.cursor() as cur:
        if tx_group_ids:
            cur.execute(
                """
                SELECT tx_group_id,
                       COALESCE(SUM(CASE WHEN entry_side = 'DEBIT' THEN amount ELSE 0 END), 0) AS debits,
                       COALESCE(SUM(CASE WHEN entry_side = 'CREDIT' THEN amount ELSE 0 END), 0) AS credits
                FROM ledger_entries
                WHERE tx_group_id = ANY(%s)
                GROUP BY tx_group_id
                HAVING COALESCE(SUM(CASE WHEN entry_side = 'DEBIT' THEN amount ELSE 0 END), 0)
                    <> COALESCE(SUM(CASE WHEN entry_side = 'CREDIT' THEN amount ELSE 0 END), 0)
                """,
                (tx_group_ids,),
            )
        else:
            cur.execute(
                """
                SELECT tx_group_id,
                       COALESCE(SUM(CASE WHEN entry_side = 'DEBIT' THEN amount ELSE 0 END), 0) AS debits,
                       COALESCE(SUM(CASE WHEN entry_side = 'CREDIT' THEN amount ELSE 0 END), 0) AS credits
                FROM ledger_entries
                GROUP BY tx_group_id
                HAVING COALESCE(SUM(CASE WHEN entry_side = 'DEBIT' THEN amount ELSE 0 END), 0)
                    <> COALESCE(SUM(CASE WHEN entry_side = 'CREDIT' THEN amount ELSE 0 END), 0)
                """
            )
        imbalanced = [{"tx_group_id": r[0], "debits": int(r[1]), "credits": int(r[2])} for r in cur.fetchall()]

        cur.execute(
            """
            SELECT account_id
            FROM accounts
            WHERE current_balance < 0 OR held_balance < 0
               OR watch_credited_balance < 0 OR honeypot_illusory_balance < 0
            """
        )
        negative_accounts = [r[0] for r in cur.fetchall()]

    conserved = (len(imbalanced) == 0) and (len(negative_accounts) == 0)
    if raise_on_violation and not conserved:
        raise AccountingInvariantError(
            "Ledger conservation check failed",
            details={"imbalanced_groups": imbalanced, "negative_accounts": negative_accounts},
        )
    return {
        "conserved": conserved,
        "imbalanced_groups": imbalanced,
        "negative_accounts": negative_accounts,
    }
