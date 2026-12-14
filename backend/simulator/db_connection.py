"""
# TODO(cleanup): DEPRECATED duplicate DB helper — migrate callers to adsl_core.db.get_conn().
Database connection manager for multi-bank simulation.
"""

from datetime import datetime
from typing import Dict
import psycopg2
from adsl_core.config import get_settings

BANK_NAMES = ["SBI", "AXIS", "IOB"]


def get_bank_connection(bank_name: str) -> psycopg2.extensions.connection:
    b = bank_name.upper()
    if b not in BANK_NAMES:
        raise ValueError(f"Unknown bank '{bank_name}'. Must be one of {BANK_NAMES}")
    return psycopg2.connect(get_settings().bank_dsn(b))


def get_all_bank_connections() -> Dict[str, psycopg2.extensions.connection]:
    """
    Returns active connections for all 3 bank databases: sbi_db, axis_db, and iob_db.
    """
    return {
        "SBI": get_bank_connection("SBI"),
        "AXIS": get_bank_connection("AXIS"),
        "IOB": get_bank_connection("IOB"),
    }


def fetch_latest_transaction_timestamp(conns: Dict[str, psycopg2.extensions.connection]) -> datetime:
    """
    Finds the maximum transaction_timestamp recorded across all 3 databases
    to establish the chronological baseline for new live transactions.
    """
    max_ts = None
    for bank, conn in conns.items():
        with conn.cursor() as cur:
            cur.execute("SELECT MAX(transaction_timestamp) FROM transactions")
            row = cur.fetchone()
            if row and row[0]:
                if max_ts is None or row[0] > max_ts:
                    max_ts = row[0]

    return max_ts or datetime.now()
