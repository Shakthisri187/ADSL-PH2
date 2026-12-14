"""
Storage layer for `novelty_account_assessments`.

Follows existing project storage patterns:
  - Always persists to the independent SQLite coordinator database
    (`coordinator/coordinator.db`) so coordinator APIs can query scores cleanly
    without merging bank DBs.
  - Optionally mirrors into the account's own bank PostgreSQL database
    (`sbi_db`, `axis_db`, `iob_db`) via raw psycopg2 when a connection is passed.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from .schema import init_pg_novelty_schema, init_sqlite_novelty_schema

COORD_DB_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "coordinator", "coordinator.db")
)

_SQLITE_INITIALIZED = False


def _get_sqlite_conn() -> sqlite3.Connection:
    global _SQLITE_INITIALIZED
    os.makedirs(os.path.dirname(COORD_DB_PATH), exist_ok=True)
    conn = sqlite3.connect(COORD_DB_PATH)
    conn.row_factory = sqlite3.Row
    if not _SQLITE_INITIALIZED:
        init_sqlite_novelty_schema(conn)
        _SQLITE_INITIALIZED = True
    return conn


def save_novelty_account_assessment(
    assessment: Dict[str, Any],
    pg_conn: Optional[Any] = None,
    trigger_tx_id: Optional[str] = None,
) -> str:
    """Persists a novelty assessment to coordinator SQLite (and optional bank PG DB)."""
    assessment_id = assessment.get("assessment_id") or f"NOV_{uuid.uuid4().hex[:12].upper()}"
    account_id = str(assessment["account_id"])
    bank = str(assessment.get("bank") or account_id.split("-")[0]).upper()
    novelty_score = float(assessment.get("novelty_score", 0.0))
    raw_score = float(assessment.get("raw_anomaly_score", 0.0))
    risk_level = str(assessment.get("risk_level", "LOW"))
    is_anomalous = bool(assessment.get("is_anomalous", False))
    model_version = str(assessment.get("model_version", "v1.0.0-edge-gae"))
    top_feats = assessment.get("top_contributing_features", [])
    reasons = assessment.get("reasons", [])
    tx_id = trigger_tx_id or assessment.get("trigger_transaction_id")
    now_iso = datetime.now().isoformat()

    # 1. Coordinator SQLite store (upsert latest by account_id or insert new record)
    sconn = _get_sqlite_conn()
    try:
        with sconn:
            sconn.execute(
                """
                INSERT OR REPLACE INTO novelty_account_assessments (
                    assessment_id, account_id, bank, novelty_score, raw_anomaly_score,
                    risk_level, is_anomalous, model_version,
                    top_contributing_features, reasons, trigger_transaction_id,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    assessment_id, account_id, bank, novelty_score, raw_score,
                    risk_level, 1 if is_anomalous else 0, model_version,
                    json.dumps(top_feats), json.dumps(reasons), tx_id,
                    now_iso, now_iso,
                ),
            )
    finally:
        sconn.close()

    # 2. Optional bank PostgreSQL database mirror (direct psycopg2, no ORM)
    if pg_conn is not None:
        try:
            init_pg_novelty_schema(pg_conn)
            with pg_conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO novelty_account_assessments (
                        assessment_id, account_id, bank, novelty_score, raw_anomaly_score,
                        risk_level, is_anomalous, model_version,
                        top_contributing_features, reasons, trigger_transaction_id
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s)
                    ON CONFLICT (assessment_id) DO UPDATE SET
                        novelty_score = EXCLUDED.novelty_score,
                        raw_anomaly_score = EXCLUDED.raw_anomaly_score,
                        risk_level = EXCLUDED.risk_level,
                        is_anomalous = EXCLUDED.is_anomalous,
                        top_contributing_features = EXCLUDED.top_contributing_features,
                        reasons = EXCLUDED.reasons,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (
                        assessment_id, account_id, bank, novelty_score, raw_score,
                        risk_level, is_anomalous, model_version,
                        json.dumps(top_feats), json.dumps(reasons), tx_id,
                    ),
                )
            pg_conn.commit()
        except Exception as exc:
            try:
                pg_conn.rollback()
            except Exception:
                pass
            print(f"[Novelty Storage] PG mirror warning for {account_id}: {exc}")

    return assessment_id


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["is_anomalous"] = bool(d.get("is_anomalous", 0))
    for k in ("top_contributing_features", "reasons"):
        try:
            d[k] = json.loads(d[k]) if isinstance(d.get(k), str) else (d.get(k) or [])
        except Exception:
            d[k] = []
    return d


def fetch_latest_novelty_assessment(account_id: str) -> Optional[Dict[str, Any]]:
    sconn = _get_sqlite_conn()
    try:
        cur = sconn.execute(
            """
            SELECT * FROM novelty_account_assessments
            WHERE account_id = ?
            ORDER BY updated_at DESC, id DESC
            LIMIT 1
            """,
            (account_id,),
        )
        row = cur.fetchone()
        return _row_to_dict(row) if row else None
    finally:
        sconn.close()


def fetch_flagged_novelty_accounts(limit: int = 50, anomalous_only: bool = False) -> List[Dict[str, Any]]:
    sconn = _get_sqlite_conn()
    try:
        where = "WHERE is_anomalous = 1" if anomalous_only else ""
        cur = sconn.execute(
            f"""
            SELECT n.* FROM novelty_account_assessments n
            INNER JOIN (
                SELECT account_id, MAX(id) AS max_id
                FROM novelty_account_assessments
                GROUP BY account_id
            ) latest ON n.id = latest.max_id
            {where}
            ORDER BY n.novelty_score DESC
            LIMIT ?
            """,
            (int(limit),),
        )
        return [_row_to_dict(r) for r in cur.fetchall()]
    finally:
        sconn.close()
