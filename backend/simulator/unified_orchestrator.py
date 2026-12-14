"""
Phase 2 Unified Multi-Mode Simulator Orchestrator (Manual, Automated, Scenario, Mixed)
for a single operator. All 3 modes share UnifiedSubmissionPipeline.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.db import get_conn
from adsl_core.errors import NotFoundError, ValidationError
from adsl_core.logging import get_logger, set_request_id
from adsl_core.signing import tokenize_account

from .attacker import AdaptiveAttackerRunner, BanditAttackerPolicy
from .persona_generator import BANK_CHARACTER, PERSONA_SPEC
from .scenario_loader import PolicyType, load_all_scenarios
from .submission_pipeline import (
    GLOBAL_SUBMISSION_PIPELINE,
    OperatorSubmissionReceipt,
    SubmitTransactionRequest,
    UnifiedSubmissionPipeline,
)

logger = get_logger(__name__)

# Normalized hourly Indian banking activity curve (0..23)
TIME_OF_DAY_CURVE: List[float] = [
    0.08, 0.05, 0.04, 0.04, 0.06, 0.14,  # 00-05
    0.35, 0.65, 0.90, 1.15, 1.35, 1.45,  # 06-11
    1.30, 1.10, 1.05, 1.10, 1.25, 1.40,  # 12-17
    1.55, 1.50, 1.30, 0.95, 0.55, 0.25,  # 18-23
]


class AutomatedConfig(BaseModel):
    seed: int = 2026
    rate_per_sec: float = Field(default=2.0, gt=0.0, le=50.0)
    speed: float = Field(default=1.0, gt=0.0, le=50.0)
    bank_mix: Dict[str, float] = Field(default_factory=lambda: {"SBI": 0.45, "AXIS": 0.35, "IOB": 0.20})
    noise_ratio: float = Field(default=0.08, ge=0.0, le=0.5)
    hard_negative_ratio: float = Field(default=0.12, ge=0.0, le=0.5)


class ManualHopSpec(BaseModel):
    sender_bank: Literal["SBI", "AXIS", "IOB"]
    sender_account_id: str
    receiver_bank: Literal["SBI", "AXIS", "IOB"]
    receiver_account_id: str
    amount: int = Field(gt=0)
    channel: str = "UPI"
    device_ip: str = "Mobile:103.21.45.10"
    location: str = "Chennai"


class UnifiedSimulatorOrchestrator:
    def __init__(self, pipeline: Optional[UnifiedSubmissionPipeline] = None):
        self.pipeline = pipeline or GLOBAL_SUBMISSION_PIPELINE
        self.attacker_runner = AdaptiveAttackerRunner(pipeline=self.pipeline)
        self._lock = threading.RLock()
        self._auto_thread: Optional[threading.Thread] = None
        self._auto_running = False
        self._auto_paused = False
        self._auto_stop = False
        self._auto_cfg = AutomatedConfig()
        self._auto_run_id: Optional[str] = None
        self._auto_stats: Dict[str, Any] = {"generated": 0, "hard_negatives": 0, "noise": 0, "settled": 0, "held": 0}
        self._bandit_policy = BanditAttackerPolicy()

    # ── 1. MANUAL MODE ───────────────────────────────────────────────────────
    def preview_account(self, bank: str, account_id: str) -> Dict[str, Any]:
        b = bank.strip().upper()
        with get_conn(b) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT a.account_id, a.account_number, a.customer_name, a.account_type,
                           a.persona, a.kyc_tier, a.current_balance, a.held_balance,
                           a.is_dormant, a.account_created_date, a.home_location, a.account_status,
                           c.age_band, c.occupation, c.city, c.segment
                    FROM accounts a
                    LEFT JOIN customers c ON c.customer_id = a.customer_id
                    WHERE a.account_id = %s
                    """,
                    (account_id,),
                )
                row = cur.fetchone()
                if not row:
                    raise NotFoundError(f"Account {account_id} not found in {b}")

                cur.execute(
                    "SELECT device_id, device_type, os_family, ip_prefix, is_trusted FROM devices WHERE account_id = %s",
                    (account_id,),
                )
                devices = [
                    {"device_id": d[0], "device_type": d[1], "os_family": d[2], "ip_prefix": d[3], "is_trusted": bool(d[4])}
                    for d in cur.fetchall()
                ]

                cur.execute(
                    """
                    SELECT tx_count_total, tx_count_24h, tx_count_7d, rolling_avg_amount,
                           rolling_std_amount, fan_in_unique, fan_out_unique,
                           upi_ratio, cash_like_ratio, cross_bank_ratio, last_tx_ts
                    FROM account_behavior_profile
                    WHERE account_id = %s
                    """,
                    (account_id,),
                )
                prof_row = cur.fetchone()
                behavior = (
                    {
                        "tx_count_total": int(prof_row[0]),
                        "tx_count_24h": int(prof_row[1]),
                        "tx_count_7d": int(prof_row[2]),
                        "rolling_avg_amount": float(prof_row[3]),
                        "rolling_std_amount": float(prof_row[4]),
                        "fan_in_unique": int(prof_row[5]),
                        "fan_out_unique": int(prof_row[6]),
                        "upi_ratio": float(prof_row[7]),
                        "cash_like_ratio": float(prof_row[8]),
                        "cross_bank_ratio": float(prof_row[9]),
                        "last_tx_ts": prof_row[10].isoformat() if prof_row[10] else None,
                    }
                    if prof_row
                    else {}
                )

        return {
            "bank": b,
            "account_id": row[0],
            "account_token": tokenize_account(b, row[0]),
            "account_number": row[1],
            "customer_name": row[2],
            "account_type": row[3],
            "persona": row[4],
            "kyc_tier": row[5],
            "current_balance": int(row[6]),
            "held_balance": int(row[7]),
            "is_dormant": bool(row[8]),
            "account_created_date": str(row[9]),
            "home_location": row[10],
            "account_status": row[11],
            "customer_profile": {
                "age_band": row[12],
                "occupation": row[13],
                "city": row[14],
                "segment": row[15],
            },
            "devices": devices,
            "behavior_profile": behavior,
        }

    def preview_pair(
        self,
        sender_bank: str,
        sender_account_id: str,
        receiver_bank: str,
        receiver_account_id: str,
    ) -> Dict[str, Any]:
        return {
            "sender": self.preview_account(sender_bank, sender_account_id),
            "receiver": self.preview_account(receiver_bank, receiver_account_id),
        }

    def submit_manual(self, req: SubmitTransactionRequest) -> OperatorSubmissionReceipt:
        set_request_id(f"man_{uuid.uuid4().hex[:8]}")
        tx_req = req.model_copy(update={"simulation_source": "MANUAL_OPERATOR"})
        return self.pipeline.submit_transaction(tx_req)

    def create_manual_chain(self, hops: List[ManualHopSpec]) -> Dict[str, Any]:
        if not hops:
            raise ValidationError("Manual chain requires at least 1 hop")
        chain_id = f"MCHAIN_{uuid.uuid4().hex[:10].upper()}"
        hop_dicts = [h.model_dump() for h in hops]
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO manual_chains (chain_id, hops, current_hop_idx, status, step_results)
                    VALUES (%s, %s::jsonb, 0, 'ACTIVE', '[]'::jsonb)
                    """,
                    (chain_id, json.dumps(hop_dicts)),
                )
        return {"chain_id": chain_id, "hops_count": len(hop_dicts), "current_hop_idx": 0, "status": "ACTIVE", "step_results": []}

    def get_manual_chain(self, chain_id: str) -> Dict[str, Any]:
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    "SELECT chain_id, hops, current_hop_idx, status, step_results FROM manual_chains WHERE chain_id = %s",
                    (chain_id,),
                )
                row = cur.fetchone()
                if not row:
                    raise NotFoundError(f"Manual chain {chain_id} not found")
                return {
                    "chain_id": row[0],
                    "hops": row[1],
                    "current_hop_idx": int(row[2]),
                    "status": row[3],
                    "step_results": row[4],
                }

    def step_manual_chain(self, chain_id: str) -> Dict[str, Any]:
        chain = self.get_manual_chain(chain_id)
        hops = chain["hops"]
        idx = chain["current_hop_idx"]
        if chain["status"] != "ACTIVE" or idx >= len(hops):
            return {"chain_id": chain_id, "status": "COMPLETED", "message": "All hops completed", "step_results": chain["step_results"]}

        hop = hops[idx]
        req = SubmitTransactionRequest(**hop, simulation_source="MANUAL_CHAIN_STEP", correlation_id=f"{chain_id}_hop{idx}")
        receipt = self.pipeline.submit_transaction(req)
        receipt_dict = receipt.model_dump(mode="json")
        receipt_dict["hop_idx"] = idx

        new_idx = idx + 1
        new_status = "COMPLETED" if new_idx >= len(hops) else "ACTIVE"
        new_results = list(chain["step_results"]) + [receipt_dict]

        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE manual_chains
                    SET current_hop_idx = %s, status = %s, step_results = %s::jsonb, updated_at = CURRENT_TIMESTAMP
                    WHERE chain_id = %s
                    """,
                    (new_idx, new_status, json.dumps(new_results), chain_id),
                )

        return {
            "chain_id": chain_id,
            "executed_hop_idx": idx,
            "next_hop_idx": new_idx,
            "status": new_status,
            "latest_receipt": receipt_dict,
            "step_results": new_results,
        }

    # ── 2. AUTOMATED BACKGROUND MODE ─────────────────────────────────────────
    def _sample_active_accounts_by_bank(self, banks: List[str]) -> Dict[str, List[Dict[str, Any]]]:
        pools: Dict[str, List[Dict[str, Any]]] = {}
        for b in banks:
            with get_conn(b) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT account_id, COALESCE(persona, 'salaried'), current_balance, COALESCE(home_location, 'Chennai')
                        FROM accounts
                        WHERE account_status = 'ACTIVE' AND is_dormant = FALSE AND current_balance >= 5000
                        ORDER BY account_id ASC LIMIT 60
                        """
                    )
                    pools[b] = [
                        {"bank": b, "account_id": r[0], "persona": r[1], "balance": int(r[2]), "city": r[3]}
                        for r in cur.fetchall()
                    ]
        return pools

    def _pick_tod_hour(self, rng: random.Random) -> int:
        return rng.choices(list(range(24)), weights=TIME_OF_DAY_CURVE, k=1)[0]

    def run_automated_batch(
        self,
        *,
        count: int = 10,
        config: Optional[AutomatedConfig] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Executes N deterministic automated persona + noise + hard-negative transactions."""
        cfg = config or self._auto_cfg
        rng = random.Random(cfg.seed)
        rid = run_id or f"AUTO_{hashlib.sha1(f'{cfg.seed}:{count}'.encode()).hexdigest()[:10].upper()}"
        set_request_id(f"auto_{rid}")

        banks = [b.upper() for b in cfg.bank_mix.keys() if b.upper() in ("SBI", "AXIS", "IOB")] or ["SBI", "AXIS", "IOB"]
        bank_weights = [max(0.01, float(cfg.bank_mix.get(b, 0.33))) for b in banks]
        pools = self._sample_active_accounts_by_bank(banks)

        non_empty = [b for b in banks if pools.get(b)]
        if len(non_empty) == 0:
            raise ValueError("No eligible active accounts with balance >= 5000")

        receipts: List[Dict[str, Any]] = []
        base_dt = datetime(2026, 12, 3, 9, 0, 0)
        hard_neg_count = 0
        noise_count = 0

        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO simulator_runs (run_id, mode, seed, status, config)
                    VALUES (%s, 'AUTOMATED', %s, 'RUNNING', %s::jsonb)
                    ON CONFLICT (run_id) DO NOTHING
                    """,
                    (rid, cfg.seed, json.dumps(cfg.model_dump())),
                )

        for step in range(1, count + 1):
            s_bank = rng.choices(non_empty, weights=[cfg.bank_mix.get(b, 0.33) for b in non_empty], k=1)[0]
            r_bank = rng.choices(non_empty, weights=[cfg.bank_mix.get(b, 0.33) for b in non_empty], k=1)[0]
            s_acc = rng.choice(pools[s_bank])
            r_pool = [a for a in pools[r_bank] if not (a["bank"] == s_acc["bank"] and a["account_id"] == s_acc["account_id"])]
            if not r_pool:
                continue
            r_acc = rng.choice(r_pool)

            is_hn = rng.random() < cfg.hard_negative_ratio
            is_noise = (not is_hn) and (rng.random() < cfg.noise_ratio)
            hr = rng.choice([1, 2, 3]) if (is_hn or is_noise) else self._pick_tod_hour(rng)
            tx_ts = base_dt.replace(hour=hr, minute=rng.randint(0, 59), second=rng.randint(0, 59)) + timedelta(minutes=step * 2)

            pspec = PERSONA_SPEC.get(s_acc["persona"], PERSONA_SPEC["salaried"])
            bspec = BANK_CHARACTER[s_bank]
            channel = rng.choices(list(bspec["channel_weights"].keys()), weights=list(bspec["channel_weights"].values()), k=1)[0]

            if is_hn:
                pattern = rng.choice(["PAYROLL_FANOUT", "RENT_COLLECTION", "BUSINESS_FANIN", "GENUINE_LARGE_EMERGENCY"])
                amt = min(s_acc["balance"] // 2, rng.randint(15000, 55000))
                hard_neg_count += 1
            elif is_noise:
                pattern = "BENIGN_NOISE"
                amt = min(s_acc["balance"] // 2, rng.randint(8000, 30000))
                noise_count += 1
            else:
                pattern = f"PERSONA_{s_acc['persona'].upper()}"
                lo_a, hi_a = pspec["amt_range"]
                amt = min(s_acc["balance"] // 2, max(100, int(rng.randint(lo_a, hi_a) * bspec["amount_scale"])))

            if amt <= 0:
                continue
            # Reflect balance update in local pick pool so batch stays non-negative
            s_acc["balance"] -= amt
            r_acc["balance"] += amt

            tx_id = f"TXN_AUTO_{hashlib.sha1(f'{rid}:{step}'.encode()).hexdigest()[:11].upper()}"
            dev_ip = "Laptop:172.16.88.4" if is_noise else f"Mobile:103.{rng.randint(10,220)}.1.10"

            req = SubmitTransactionRequest(
                sender_bank=s_bank,
                sender_account_id=s_acc["account_id"],
                receiver_bank=r_bank,
                receiver_account_id=r_acc["account_id"],
                amount=amt,
                channel=channel,
                device_ip=dev_ip,
                location=s_acc["city"],
                tx_timestamp=tx_ts,
                correlation_id=f"{rid}_{step}",
                transaction_id=tx_id,
                simulation_source="AUTOMATED_TRAFFIC",
                seed_tag=rid,
                recipient_is_new=is_noise or is_hn,
            )
            rec = self.pipeline.submit_transaction(req)
            receipts.append(rec.model_dump(mode="json"))

            with get_conn("CENTRAL") as c_conn:
                with c_conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO ground_truth (
                            entity_type, entity_key, bank_name, account_token, transaction_id,
                            label, persona, pattern_type, is_hard_negative, seed_tag, notes
                        ) VALUES ('TRANSACTION', %s, %s, %s, %s, 'GENUINE', %s, %s, %s, %s, 'Automated traffic')
                        ON CONFLICT (entity_key) DO NOTHING
                        """,
                        (
                            f"TXN:{tx_id}", s_bank, tokenize_account(s_bank, s_acc["account_id"]),
                            tx_id, s_acc["persona"], pattern, is_hn, rid,
                        ),
                    )

        stats = {
            "generated": len(receipts),
            "hard_negatives": hard_neg_count,
            "noise": noise_count,
            "settled": sum(1 for r in receipts if r["lifecycle_state"] == "SETTLED"),
            "held": sum(1 for r in receipts if r["lifecycle_state"].startswith("HELD")),
        }
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    "UPDATE simulator_runs SET status = 'COMPLETED', stats = %s::jsonb, ended_at = CURRENT_TIMESTAMP WHERE run_id = %s",
                    (json.dumps(stats), rid),
                )
        return {"run_id": rid, "mode": "AUTOMATED", "seed": cfg.seed, "stats": stats, "receipts": receipts}

    def start_automated(self, cfg: AutomatedConfig) -> Dict[str, Any]:
        with self._lock:
            self.stop_automated()
            self._auto_cfg = cfg
            self._auto_paused = False
            self._auto_stop = False
            self._auto_running = True
            self._auto_run_id = f"AUTO_BG_{uuid.uuid4().hex[:8].upper()}"
            self._auto_stats = {"generated": 0, "hard_negatives": 0, "noise": 0, "settled": 0, "held": 0}
            self._auto_thread = threading.Thread(target=self._automated_loop, daemon=True, name=f"AutoSim-{self._auto_run_id}")
            self._auto_thread.start()
            return self.get_automated_status()

    def _automated_loop(self) -> None:
        step = 0
        while not self._auto_stop:
            if self._auto_paused:
                time.sleep(0.1)
                continue
            step += 1
            step_cfg = self._auto_cfg.model_copy(update={"seed": self._auto_cfg.seed + step})
            try:
                res = self.run_automated_batch(count=1, config=step_cfg, run_id=f"{self._auto_run_id}_{step}")
                with self._lock:
                    for k in self._auto_stats:
                        self._auto_stats[k] += int(res["stats"].get(k, 0))
            except Exception as exc:
                logger.warning("Automated background tick failed", extra={"extra_fields": {"error": str(exc)}})
            sleep_s = 1.0 / max(0.1, self._auto_cfg.rate_per_sec * self._auto_cfg.speed)
            time.sleep(min(2.0, max(0.05, sleep_s)))

    def pause_automated(self) -> Dict[str, Any]:
        with self._lock:
            self._auto_paused = True
            return self.get_automated_status()

    def resume_automated(self) -> Dict[str, Any]:
        with self._lock:
            self._auto_paused = False
            return self.get_automated_status()

    def stop_automated(self) -> Dict[str, Any]:
        with self._lock:
            self._auto_stop = True
            self._auto_running = False
            if self._auto_thread and self._auto_thread.is_alive():
                self._auto_thread.join(timeout=2.0)
            return self.get_automated_status()

    def set_automated_speed(self, speed: float) -> Dict[str, Any]:
        with self._lock:
            self._auto_cfg = self._auto_cfg.model_copy(update={"speed": max(0.1, min(50.0, float(speed)))})
            return self.get_automated_status()

    def get_automated_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self._auto_running,
                "paused": self._auto_paused,
                "run_id": self._auto_run_id,
                "config": self._auto_cfg.model_dump(),
                "stats": dict(self._auto_stats),
            }

    # ── 3. MIXED RUN (BENIGN + HARD NEGATIVES + ADAPTIVE ATTACKERS) ─────────
    def run_mixed(
        self,
        *,
        benign_count: int = 12,
        scenario_ids: Optional[List[str]] = None,
        policy_type: PolicyType = "bandit",
        seed: int = 2026,
        hard_negative_ratio: float = 0.25,
        noise_ratio: float = 0.10,
    ) -> Dict[str, Any]:
        chosen_scenarios = scenario_ids or ["layered_cross_bank_chain", "smurfing_fan_out"]
        mixed_id = f"MIXED_{hashlib.sha1(f'{seed}:{chosen_scenarios}:{policy_type}'.encode()).hexdigest()[:10].upper()}"
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM simulator_runs WHERE run_id LIKE %s", (f"{mixed_id}%",))
                cnt = cur.fetchone()[0]
                if cnt > 0:
                    mixed_id = f"{mixed_id}_{cnt + 1}"
                cur.execute(
                    """
                    INSERT INTO simulator_runs (run_id, mode, seed, status, policy_type, config)
                    VALUES (%s, 'MIXED', %s, 'RUNNING', %s, %s::jsonb)
                    """,
                    (mixed_id, seed, policy_type, json.dumps({"benign_count": benign_count, "scenarios": chosen_scenarios, "hard_negative_ratio": hard_negative_ratio})),
                )

        auto_res = self.run_automated_batch(
            count=benign_count,
            config=AutomatedConfig(seed=seed, hard_negative_ratio=hard_negative_ratio, noise_ratio=noise_ratio),
            run_id=f"{mixed_id}_BENIGN",
        )

        attack_results = []
        for idx, sc_id in enumerate(chosen_scenarios):
            res = self.attacker_runner.run_scenario(
                scenario_id=sc_id,
                policy_type=policy_type,
                seed=seed + idx + 1,
                bandit_policy=self._bandit_policy if policy_type == "bandit" else None,
            )
            attack_results.append(res)

        summary = {
            "benign_generated": auto_res["stats"]["generated"],
            "hard_negatives": auto_res["stats"]["hard_negatives"],
            "attacker_runs": len(attack_results),
            "attacker_run_ids": [a["run_id"] for a in attack_results],
        }
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    "UPDATE simulator_runs SET status = 'COMPLETED', stats = %s::jsonb, ended_at = CURRENT_TIMESTAMP WHERE run_id = %s",
                    (json.dumps(summary), mixed_id),
                )

        return {
            "run_id": mixed_id,
            "mode": "MIXED",
            "seed": seed,
            "benign_summary": auto_res["stats"],
            "attacker_results": attack_results,
        }


GLOBAL_ORCHESTRATOR = UnifiedSimulatorOrchestrator()
