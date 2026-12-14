"""
PostgreSQL ThreadedConnectionPool registry and plain SQL migration runner.
No ORM; direct psycopg2 SQL only.
"""

from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from threading import Lock
from typing import Dict, Iterator, List, Optional

import psycopg2
from psycopg2.pool import ThreadedConnectionPool

from .config import get_settings
from .logging import get_logger

logger = get_logger(__name__)

_POOL_LOCK = Lock()
_POOLS: Dict[str, ThreadedConnectionPool] = {}


def _normalize_target(target: str) -> str:
    t = target.strip().upper()
    if t == "POSTGRES":
        return "CENTRAL"
    return t


def get_pool(target: str, minconn: int = 1, maxconn: int = 10) -> ThreadedConnectionPool:
    key = _normalize_target(target)
    with _POOL_LOCK:
        pool = _POOLS.get(key)
        if pool is None or pool.closed:
            dsn = get_settings().bank_dsn(key)
            pool = ThreadedConnectionPool(minconn=minconn, maxconn=maxconn, dsn=dsn)
            _POOLS[key] = pool
        return pool


@contextmanager
def get_conn(target: str) -> Iterator[psycopg2.extensions.connection]:
    pool = get_pool(target)
    conn = pool.getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        pool.putconn(conn)


def close_all_pools() -> None:
    with _POOL_LOCK:
        for pool in _POOLS.values():
            if not pool.closed:
                pool.closeall()
        _POOLS.clear()


def apply_sql_migrations(target: str, migrations_dir: str) -> List[str]:
    """
    Applies numbered *.sql migrations idempotently using a schema_migrations table.
    Returns list of newly applied migration filenames.
    """
    if not os.path.isdir(migrations_dir):
        raise FileNotFoundError(f"Migrations directory not found: {migrations_dir}")

    sql_files = sorted(f for f in os.listdir(migrations_dir) if f.endswith(".sql"))
    applied_now: List[str] = []

    with get_conn(target) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    migration_name VARCHAR PRIMARY KEY,
                    checksum VARCHAR NOT NULL,
                    applied_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            cur.execute("SELECT migration_name, checksum FROM schema_migrations")
            existing = {row[0]: row[1] for row in cur.fetchall()}

            for fname in sql_files:
                fpath = os.path.join(migrations_dir, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    sql_text = f.read()
                checksum = hashlib.sha256(sql_text.encode("utf-8")).hexdigest()
                if fname in existing:
                    if existing[fname] != checksum:
                        logger.warning(
                            "Migration checksum changed after initial apply; keeping existing state",
                            extra={"extra_fields": {"target": target, "migration": fname}},
                        )
                    continue
                cur.execute(sql_text)
                cur.execute(
                    "INSERT INTO schema_migrations (migration_name, checksum) VALUES (%s, %s)",
                    (fname, checksum),
                )
                applied_now.append(fname)
                logger.info(
                    "Applied SQL migration",
                    extra={"extra_fields": {"target": target, "migration": fname}},
                )

    return applied_now
