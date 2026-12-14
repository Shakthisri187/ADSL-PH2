"""
Database connectivity helpers for PostgreSQL bank databases.
Uses unified adsl_core configuration.
"""

from typing import Dict
from datetime import datetime
import psycopg2
from adsl_core.config import get_settings


def get_connection(bank_name: str) -> psycopg2.extensions.connection:
    """
    Returns a psycopg2 connection for the specified bank (SBI, AXIS, IOB).
    """
    return psycopg2.connect(get_settings().bank_dsn(bank_name))


def get_all_connections() -> Dict[str, psycopg2.extensions.connection]:
    """
    Returns open connections for all 3 bank databases.
    """
    return {
        "SBI": get_connection("SBI"),
        "AXIS": get_connection("AXIS"),
        "IOB": get_connection("IOB"),
    }


def fetch_global_max_timestamp(conns: Dict[str, psycopg2.extensions.connection]) -> datetime:
    """
    Finds the latest transaction_timestamp across all 3 databases.
    """
    max_ts = None
    for bank, conn in conns.items():
        with conn.cursor() as cur:
            cur.execute("SELECT MAX(transaction_timestamp) FROM transactions")
            res = cur.fetchone()[0]
            if res:
                if max_ts is None or res > max_ts:
                    max_ts = res
    if max_ts is None:
        max_ts = datetime.now()
    return max_ts
