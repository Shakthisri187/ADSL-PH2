"""
Red Team Adaptive Adversarial Transaction Simulator Engine.
Supports Manual and Autonomous modes with start/pause/resume/stop lifecycle,
reproducible random seeds, and strict isolation from Blue Team internals.
"""

from __future__ import annotations

import json
import random
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from phase2.schema import get_central_pg_connection, initialize_master_phase2_tables

from .policy import ensure_policy_rows, get_policy_snapshot, select_scenario_adaptive
from .scenarios import (
    SCENARIO_CATALOG,
    build_synthetic_accounts,
    generate_scenario_batch,
)


class RedTeamEngine:
    """Manages manual & autonomous adversarial simulation sessions."""

    def __init__(self):
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._active_session_id: Optional[str] = None
        self._paused: bool = False
        self._stop_requested: bool = False
        self._ingest_callback: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None

    def set_ingest_callback(self, fn: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
        """Registers the external Blue Team ingestion entry point."""
        self._ingest_callback = fn

    def start_session(
        self,
        mode: str = "AUTONOMOUS",
        banks: Optional[List[str]] = None,
        num_accounts: int = 18,
        num_transactions: int = 12,
        duration_seconds: int = 120,
        speed_ms: int = 250,
        scenario_types: Optional[List[str]] = None,
        suspicious_ratio: float = 0.45,
        cross_bank_enabled: bool = True,
        connected_banks: int = 3,
        seed: int = 42,
        run_sync: bool = False,
    ) -> Dict[str, Any]:
        initialize_master_phase2_tables()
        ensure_policy_rows()

        with self._lock:
            if self._thread and self._thread.is_alive():
                self._stop_requested = True
                self._thread.join(timeout=2.0)

            session_id = f"RTSIM_{uuid.uuid4().hex[:10].upper()}"
            norm_mode = "AUTONOMOUS" if str(mode).upper() == "AUTONOMOUS" else "MANUAL"
            clean_banks = [b.upper() for b in (banks or ["SBI", "AXIS", "IOB"]) if b.upper() in ("SBI", "AXIS", "IOB")]
            if not clean_banks:
                clean_banks = ["SBI", "AXIS", "IOB"]

            config = {
                "banks": clean_banks,
                "num_accounts": max(4, int(num_accounts)),
                "num_transactions": max(1, int(num_transactions)),
                "duration_seconds": max(5, int(duration_seconds)),
                "speed_ms": max(10, int(speed_ms)),
                "scenario_types": scenario_types or [s["code"] for s in SCENARIO_CATALOG],
                "suspicious_ratio": min(0.95, max(0.05, float(suspicious_ratio))),
                "cross_bank_enabled": bool(cross_bank_enabled),
                "connected_banks": max(1, min(3, int(connected_banks))),
                "seed": int(seed),
            }

            conn = get_central_pg_connection()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO red_team_sessions (
                            session_id, mode, status, seed, config, target_count
                        ) VALUES (%s, %s, 'RUNNING', %s, %s::jsonb, %s)
                        """,
                        (session_id, norm_mode, config["seed"], json.dumps(config), config["num_transactions"]),
                    )
                conn.commit()
            finally:
                conn.close()

            self._active_session_id = session_id
            self._paused = False
            self._stop_requested = False

            if run_sync:
                self._run_session_loop(session_id, norm_mode, config)
            else:
                self._thread = threading.Thread(
                    target=self._run_session_loop,
                    args=(session_id, norm_mode, config),
                    daemon=True,
                    name=f"RedTeam-{session_id}",
                )
                self._thread.start()

            return self.get_status()

    def _run_session_loop(self, session_id: str, mode: str, config: Dict[str, Any]) -> None:
        rng = random.Random(config["seed"])
        accounts = build_synthetic_accounts(
            rng=rng,
            banks=config["banks"],
            num_accounts=config["num_accounts"],
            scenario_code=config["scenario_types"][0],
        )

        # Persist Red Team synthetic accounts (isolated ground truth)
        conn = get_central_pg_connection()
        try:
            with conn.cursor() as cur:
                for acc in accounts:
                    cur.execute(
                        """
                        INSERT INTO red_team_accounts (
                            session_id, account_id, bank, ground_truth_role, scenario_code, initial_balance
                        ) VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (session_id, account_id) DO NOTHING
                        """,
                        (
                            session_id,
                            acc["account_id"],
                            acc["bank"],
                            acc["ground_truth_role"],
                            acc["scenario_code"],
                            acc["initial_balance"],
                        ),
                    )
            conn.commit()
        finally:
            conn.close()

        generated = 0
        target = config["num_transactions"]
        deadline = time.perf_counter() + config["duration_seconds"]
        sim_time = datetime.now()

        while generated < target and time.perf_counter() < deadline:
            if self._stop_requested:
                break
            while self._paused and not self._stop_requested:
                time.sleep(0.15)
            if self._stop_requested:
                break

            if mode == "AUTONOMOUS":
                scenario_code = select_scenario_adaptive(
                    rng=rng,
                    target_suspicious_ratio=config["suspicious_ratio"],
                    allowed_codes=config["scenario_types"],
                )
            else:
                scenario_code = rng.choice(config["scenario_types"])

            remaining = target - generated
            batch = generate_scenario_batch(
                rng=rng,
                scenario_code=scenario_code,
                accounts=accounts,
                banks=config["banks"],
                cross_bank_enabled=config["cross_bank_enabled"],
                connected_banks=config["connected_banks"],
                base_time=sim_time,
                batch_size=min(remaining, rng.randint(2, 4)),
            )[:remaining]
            sim_time = batch[-1].tx_timestamp if batch else sim_time

            for rtx in batch:
                if self._stop_requested:
                    break
                # Persist Red Team ground truth privately
                conn = get_central_pg_connection()
                try:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO red_team_transactions (
                                session_id, transaction_id, sender_account_id, sender_bank,
                                receiver_account_id, receiver_bank, amount, channel, tx_timestamp,
                                scenario_code, ground_truth_is_suspicious, is_hard_example, network_group_id
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT (transaction_id) DO NOTHING
                            """,
                            (
                                session_id,
                                rtx.transaction_id,
                                rtx.sender_account_id,
                                rtx.sender_bank,
                                rtx.receiver_account_id,
                                rtx.receiver_bank,
                                rtx.amount,
                                rtx.channel,
                                rtx.tx_timestamp,
                                rtx.scenario_code,
                                rtx.ground_truth_is_suspicious,
                                rtx.is_hard_example,
                                rtx.network_group_id,
                            ),
                        )
                    conn.commit()
                finally:
                    conn.close()

                # Dispatch pure transaction payload to Blue Team ingestion boundary
                if self._ingest_callback is not None:
                    try:
                        self._ingest_callback(rtx.to_bank_payload(session_id))
                    except Exception as exc:
                        print(f"[RedTeam] Ingestion dispatch warning for {rtx.transaction_id}: {exc}")

                generated += 1
                conn = get_central_pg_connection()
                try:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            UPDATE red_team_sessions
                            SET generated_count = %s, updated_at = CURRENT_TIMESTAMP
                            WHERE session_id = %s
                            """,
                            (generated, session_id),
                        )
                    conn.commit()
                finally:
                    conn.close()

                if generated >= target:
                    break
                if config["speed_ms"] > 0:
                    time.sleep(config["speed_ms"] / 1000.0)

        final_status = "STOPPED" if self._stop_requested else "COMPLETED"
        conn = get_central_pg_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE red_team_sessions
                    SET status = %s, ended_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP
                    WHERE session_id = %s
                    """,
                    (final_status, session_id),
                )
            conn.commit()
        finally:
            conn.close()

    def pause(self) -> Dict[str, Any]:
        with self._lock:
            self._paused = True
            if self._active_session_id:
                self._update_session_status(self._active_session_id, "PAUSED")
        return self.get_status()

    def resume(self) -> Dict[str, Any]:
        with self._lock:
            self._paused = False
            if self._active_session_id:
                self._update_session_status(self._active_session_id, "RUNNING")
        return self.get_status()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            self._stop_requested = True
            self._paused = False
            if self._active_session_id:
                self._update_session_status(self._active_session_id, "STOPPED")
        return self.get_status()

    def _update_session_status(self, session_id: str, status: str) -> None:
        conn = get_central_pg_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE red_team_sessions SET status = %s, updated_at = CURRENT_TIMESTAMP WHERE session_id = %s",
                    (status, session_id),
                )
            conn.commit()
        finally:
            conn.close()

    def get_status(self) -> Dict[str, Any]:
        initialize_master_phase2_tables()
        conn = get_central_pg_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT session_id, mode, status, seed, config,
                           generated_count, target_count, started_at, updated_at, ended_at
                    FROM red_team_sessions
                    ORDER BY id DESC LIMIT 1
                    """
                )
                row = cur.fetchone()
                if not row:
                    return {"active": False, "latest_session": None}
                return {
                    "active": row[2] in ("RUNNING", "PAUSED"),
                    "paused": self._paused,
                    "latest_session": {
                        "session_id": row[0],
                        "mode": row[1],
                        "status": row[2],
                        "seed": int(row[3]),
                        "config": dict(row[4] or {}),
                        "generated_count": int(row[5]),
                        "target_count": int(row[6]),
                        "started_at": row[7].isoformat() if row[7] else None,
                        "updated_at": row[8].isoformat() if row[8] else None,
                        "ended_at": row[9].isoformat() if row[9] else None,
                    },
                }
        finally:
            conn.close()

    def get_history(self, limit: int = 50) -> Dict[str, Any]:
        initialize_master_phase2_tables()
        conn = get_central_pg_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT session_id, mode, status, seed, generated_count, target_count, started_at, ended_at
                    FROM red_team_sessions
                    ORDER BY id DESC LIMIT 15
                    """
                )
                sessions = [
                    {
                        "session_id": r[0],
                        "mode": r[1],
                        "status": r[2],
                        "seed": int(r[3]),
                        "generated_count": int(r[4]),
                        "target_count": int(r[5]),
                        "started_at": r[6].isoformat() if r[6] else None,
                        "ended_at": r[7].isoformat() if r[7] else None,
                    }
                    for r in cur.fetchall()
                ]
                cur.execute(
                    """
                    SELECT transaction_id, session_id, sender_account_id, sender_bank,
                           receiver_account_id, receiver_bank, amount, channel,
                           tx_timestamp, scenario_code, ground_truth_is_suspicious,
                           is_hard_example, observable_outcome, investigation_id
                    FROM red_team_transactions
                    ORDER BY id DESC LIMIT %s
                    """,
                    (limit,),
                )
                txs = [
                    {
                        "transaction_id": r[0],
                        "session_id": r[1],
                        "sender_account_id": r[2],
                        "sender_bank": r[3],
                        "receiver_account_id": r[4],
                        "receiver_bank": r[5],
                        "amount": int(r[6]),
                        "channel": r[7],
                        "tx_timestamp": r[8].isoformat() if r[8] else None,
                        "scenario_code": r[9],
                        "ground_truth_is_suspicious": bool(r[10]),
                        "is_hard_example": bool(r[11]),
                        "observable_outcome": r[12],
                        "investigation_id": r[13],
                    }
                    for r in cur.fetchall()
                ]
                cur.execute(
                    """
                    SELECT session_id, transaction_id, scenario_code,
                           observable_outcome, reward_signal, policy_weight_after, recorded_at
                    FROM red_team_feedback_history
                    ORDER BY id DESC LIMIT 40
                    """
                )
                fb = [
                    {
                        "session_id": r[0],
                        "transaction_id": r[1],
                        "scenario_code": r[2],
                        "observable_outcome": r[3],
                        "reward_signal": float(r[4]),
                        "policy_weight_after": float(r[5]),
                        "recorded_at": r[6].isoformat() if r[6] else None,
                    }
                    for r in cur.fetchall()
                ]
            return {"sessions": sessions, "transactions": txs, "feedback_history": fb, "policies": get_policy_snapshot()}
        finally:
            conn.close()


GLOBAL_RED_TEAM_ENGINE = RedTeamEngine()
