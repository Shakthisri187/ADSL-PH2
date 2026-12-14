"""
Phase 2 Adaptive Attacker State Machine + Pluggable Policies (Scripted, Random, Bandit).

Strict Blinding Guarantee:
- Attacker receives ONLY SenderObservableOutcome (completed | pending | processing | refunded).
- Attacker NEVER sees internal Blue Team scores, risk levels, hold types (LIEN/WATCH/HONEYPOT), or labels.
- Every run records attacker_decisions, central ground_truth, and simulator_runs metadata for replay.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.db import get_conn
from adsl_core.logging import get_logger, set_request_id
from adsl_core.signing import tokenize_account

from .scenario_loader import PolicyType, ScenarioDefinition, get_scenario
from .submission_pipeline import (
    GLOBAL_SUBMISSION_PIPELINE,
    SenderObservableOutcome,
    SubmitTransactionRequest,
    UnifiedSubmissionPipeline,
)

logger = get_logger(__name__)


class AttackerPolicy:
    name: PolicyType = "scripted"

    def choose_adaptation(
        self,
        *,
        allowed_actions: List[str],
        stall_count: int,
        max_adaptations: int,
        rng: random.Random,
        context: Dict[str, Any],
    ) -> Tuple[str, Dict[str, Any]]:
        raise NotImplementedError

    def record_reward(self, action: str, reward: float) -> None:
        return None


class ScriptedAttackerPolicy(AttackerPolicy):
    name: PolicyType = "scripted"
    _PROGRESSION = ["split_smaller", "slow_down", "switch_route", "drop_mule", "retry"]

    def choose_adaptation(
        self,
        *,
        allowed_actions: List[str],
        stall_count: int,
        max_adaptations: int,
        rng: random.Random,
        context: Dict[str, Any],
    ) -> Tuple[str, Dict[str, Any]]:
        if stall_count >= max_adaptations:
            return "abort", {"reason": "max_adaptations_reached"}
        candidates = [a for a in self._PROGRESSION if a in allowed_actions and a != "abort"]
        if not candidates:
            return "abort", {"reason": "no_allowed_adaptation"}
        action = candidates[(stall_count - 1) % len(candidates)]
        return action, self._default_params(action, stall_count)

    @staticmethod
    def _default_params(action: str, stall_count: int) -> Dict[str, Any]:
        if action == "split_smaller":
            return {"split_factor": 0.5}
        if action == "slow_down":
            return {"delay_multiplier": 2.0, "extra_seconds": 30 * stall_count}
        if action == "switch_route":
            return {"prefer_alt_channel": True}
        if action == "drop_mule":
            return {"swap_receiver": True}
        return {"retry_attempt": stall_count}


class RandomParameterAttackerPolicy(AttackerPolicy):
    name: PolicyType = "random_parameter"

    def choose_adaptation(
        self,
        *,
        allowed_actions: List[str],
        stall_count: int,
        max_adaptations: int,
        rng: random.Random,
        context: Dict[str, Any],
    ) -> Tuple[str, Dict[str, Any]]:
        if stall_count >= max_adaptations:
            return "abort", {"reason": "max_adaptations_reached"}
        candidates = [a for a in allowed_actions if a != "abort"]
        if not candidates:
            return "abort", {"reason": "no_allowed_adaptation"}
        action = rng.choice(candidates)
        if action == "split_smaller":
            return action, {"split_factor": round(rng.uniform(0.35, 0.70), 2)}
        if action == "slow_down":
            return action, {"delay_multiplier": round(rng.uniform(1.5, 3.5), 2), "extra_seconds": rng.randint(15, 180)}
        if action == "switch_route":
            return action, {"prefer_alt_channel": True, "channel_idx": rng.randint(0, 3)}
        if action == "drop_mule":
            return action, {"swap_receiver": True}
        return action, {"retry_attempt": stall_count}


class BanditAttackerPolicy(AttackerPolicy):
    """
    UCB1 multi-armed bandit inside simulator ONLY.
    Learns which adaptation strategy gets money through ('completed') when facing holds ('pending').
    """

    name: PolicyType = "bandit"

    def __init__(self, initial_stats: Optional[Dict[str, Dict[str, float]]] = None):
        self.arm_counts: Dict[str, int] = {}
        self.arm_rewards: Dict[str, float] = {}
        if initial_stats:
            for k, v in initial_stats.items():
                self.arm_counts[k] = int(v.get("count", 0))
                self.arm_rewards[k] = float(v.get("reward", 0.0))

    def choose_adaptation(
        self,
        *,
        allowed_actions: List[str],
        stall_count: int,
        max_adaptations: int,
        rng: random.Random,
        context: Dict[str, Any],
    ) -> Tuple[str, Dict[str, Any]]:
        if stall_count >= max_adaptations:
            return "abort", {"reason": "max_adaptations_reached", "bandit_stats": self.snapshot()}
        candidates = [a for a in allowed_actions if a != "abort"]
        if not candidates:
            return "abort", {"reason": "no_allowed_adaptation"}

        # Explore each untried candidate once deterministically via rng tiebreak
        untried = [a for a in candidates if self.arm_counts.get(a, 0) == 0]
        if untried:
            action = untried[0]
        else:
            total_n = max(1, sum(self.arm_counts.get(a, 0) for a in candidates))
            best_score = -1e9
            action = candidates[0]
            for a in candidates:
                n = self.arm_counts[a]
                mean_r = self.arm_rewards[a] / n
                ucb = mean_r + math.sqrt(2.0 * math.log(total_n) / n)
                if ucb > best_score:
                    best_score = ucb
                    action = a

        params = ScriptedAttackerPolicy._default_params(action, stall_count)
        params["bandit_chosen"] = True
        return action, params

    def record_reward(self, action: str, reward: float) -> None:
        self.arm_counts[action] = self.arm_counts.get(action, 0) + 1
        self.arm_rewards[action] = self.arm_rewards.get(action, 0.0) + float(reward)

    def snapshot(self) -> Dict[str, Any]:
        return {
            k: {
                "count": self.arm_counts.get(k, 0),
                "total_reward": round(self.arm_rewards.get(k, 0.0), 4),
                "avg_reward": round(self.arm_rewards.get(k, 0.0) / max(1, self.arm_counts.get(k, 0)), 4),
            }
            for k in sorted(self.arm_counts.keys())
        }


def make_policy(policy_type: PolicyType, initial_bandit_stats: Optional[Dict[str, Any]] = None) -> AttackerPolicy:
    if policy_type == "random_parameter":
        return RandomParameterAttackerPolicy()
    if policy_type == "bandit":
        return BanditAttackerPolicy(initial_stats=initial_bandit_stats)
    return ScriptedAttackerPolicy()


class AdaptiveAttackerRunner:
    """
    Executes a single seeded Attacker FSM run across the shared UnifiedSubmissionPipeline.
    """

    def __init__(self, pipeline: Optional[UnifiedSubmissionPipeline] = None):
        self.pipeline = pipeline or GLOBAL_SUBMISSION_PIPELINE

    def _recruit_accounts(
        self,
        *,
        spec: ScenarioDefinition,
        banks_used: List[str],
        num_mules: int,
        min_origin_balance: int,
        rng: random.Random,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Selects originator + mule/backup accounts across requested banks cleanly."""
        originator: Optional[Dict[str, Any]] = None
        pool_mules: List[Dict[str, Any]] = []

        for bank in banks_used:
            with get_conn(bank) as conn:
                with conn.cursor() as cur:
                    if originator is None:
                        cur.execute(
                            """
                            SELECT account_id, current_balance, COALESCE(home_location, 'Chennai')
                            FROM accounts
                            WHERE account_status = 'ACTIVE' AND (current_balance - COALESCE(held_balance, 0)) >= %s
                            ORDER BY account_id ASC LIMIT 25
                            """,
                            (min_origin_balance,),
                        )
                        orig_rows = cur.fetchall()
                        if orig_rows:
                            pick = rng.choice(orig_rows)
                            originator = {"bank": bank, "account_id": pick[0], "balance": int(pick[1]), "city": pick[2]}

                    if spec.default_params.recruit_dormant_or_new or spec.scenario_id == "mule_herd":
                        cur.execute(
                            """
                            SELECT account_id, current_balance, COALESCE(home_location, 'Chennai'), is_dormant
                            FROM accounts
                            WHERE account_status = 'ACTIVE'
                              AND (is_dormant = TRUE OR account_created_date >= DATE '2026-10-15')
                            ORDER BY account_id ASC LIMIT 30
                            """
                        )
                    else:
                        cur.execute(
                            """
                            SELECT account_id, current_balance, COALESCE(home_location, 'Chennai'), is_dormant
                            FROM accounts
                            WHERE account_status = 'ACTIVE'
                            ORDER BY account_id ASC LIMIT 40
                            """
                        )
                    rows = cur.fetchall()
                    for r in rows:
                        if originator and r[0] == originator["account_id"] and bank == originator["bank"]:
                            continue
                        pool_mules.append({"bank": bank, "account_id": r[0], "balance": int(r[1]), "city": r[2], "is_dormant": bool(r[3])})

        if originator is None:
            raise ValueError(f"No originator account found with balance >= {min_origin_balance} in {banks_used}")
        rng.shuffle(pool_mules)
        need_count = max(num_mules + 3, 6)
        selected_mules = pool_mules[:need_count]
        if len(selected_mules) < 2:
            raise ValueError("Not enough candidate accounts to run scenario")
        return originator, selected_mules

    def run_scenario(
        self,
        *,
        scenario_id: str,
        policy_type: PolicyType = "scripted",
        seed: int = 101,
        param_overrides: Optional[Dict[str, Any]] = None,
        run_id_override: Optional[str] = None,
        replay_of_run_id: Optional[str] = None,
        bandit_policy: Optional[BanditAttackerPolicy] = None,
        base_timestamp: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        spec = get_scenario(scenario_id)
        params = spec.default_params.model_copy(update=(param_overrides or {}))
        rng = random.Random(seed)
        policy = bandit_policy if (policy_type == "bandit" and bandit_policy is not None) else make_policy(policy_type)

        run_tag = hashlib.sha1(f"{scenario_id}:{seed}:{policy_type}".encode()).hexdigest()[:8].upper()
        run_id = run_id_override or f"RUN_{run_tag}_{seed}"
        # Allow multiple runs with same seed by appending timestamp hash if run_id exists cleanly
        if run_id_override is None:
            with get_conn("CENTRAL") as c_conn:
                with c_conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) FROM simulator_runs WHERE run_id LIKE %s", (f"{run_id}%",))
                    cnt = cur.fetchone()[0]
                    if cnt > 0:
                        run_id = f"{run_id}_{cnt + 1}"

        set_request_id(f"atk_{run_id}")
        banks_used = [b.upper() for b in params.banks_used if b.upper() in ("SBI", "AXIS", "IOB")] or ["SBI", "AXIS", "IOB"]
        min_origin_bal = max(params.amount * 2, 100000)

        originator, mules = self._recruit_accounts(
            spec=spec,
            banks_used=banks_used,
            num_mules=params.num_mules,
            min_origin_balance=min_origin_bal,
            rng=rng,
        )

        # Build sequence of planned edges depending on scenario pattern
        primary_chain = mules[: max(2, min(params.chain_length - 1, len(mules)))]
        backup_mules = mules[len(primary_chain) :] or mules[-2:]

        planned_hops: List[Dict[str, Any]] = []
        if spec.scenario_id == "smurfing_fan_out":
            splits = max(2, min(len(primary_chain), params.num_mules))
            sub_amt = max(1000, params.amount // splits)
            for idx in range(splits):
                planned_hops.append({"sender": originator, "receiver": primary_chain[idx], "amount": sub_amt, "role": "SMURF_OUT"})
        elif spec.scenario_id == "circular_round_tripping":
            nodes = [originator] + primary_chain + [originator]
            cur_amt = params.amount
            for idx in range(len(nodes) - 1):
                planned_hops.append({"sender": nodes[idx], "receiver": nodes[idx + 1], "amount": cur_amt, "role": "CYCLE_HOP"})
                cur_amt = max(1000, int(cur_amt * 0.94))
        elif spec.scenario_id == "account_takeover_burst":
            splits = max(2, min(params.chain_length, len(primary_chain)))
            sub_amt = max(1000, params.amount // splits)
            for idx in range(splits):
                planned_hops.append({"sender": originator, "receiver": primary_chain[idx], "amount": sub_amt, "role": "ATO_DRAIN"})
        else:
            # layered_cross_bank_chain, mule_herd, scam_push_rapid_onward, rapid_cash_out
            nodes = [originator] + primary_chain
            cur_amt = params.amount
            for idx in range(len(nodes) - 1):
                ch_hint = "CASH_AGENT" if (spec.scenario_id == "rapid_cash_out" and idx == len(nodes) - 2) else None
                planned_hops.append({"sender": nodes[idx], "receiver": nodes[idx + 1], "amount": cur_amt, "role": f"HOP_{idx + 1}", "channel_hint": ch_hint})
                cur_amt = max(1000, int(cur_amt * 0.93))

        # Record simulator_runs + ground_truth entries in Central DB
        sim_ts = (base_timestamp or datetime(2026, 12, 2, 10, 0, 0)).replace(microsecond=0)
        run_config = {
            "scenario_id": scenario_id,
            "version": spec.version,
            "policy_type": policy_type,
            "seed": seed,
            "params": params.model_dump(),
            "base_timestamp": sim_ts.isoformat(),
        }
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO simulator_runs (
                        run_id, mode, seed, status, scenario_id, scenario_version, policy_type, config, replay_of_run_id
                    ) VALUES (%s, 'SCENARIO', %s, 'RUNNING', %s, %s, %s, %s::jsonb, %s)
                    """,
                    (run_id, seed, spec.scenario_id, spec.version, policy_type, json.dumps(run_config), replay_of_run_id),
                )
                # Write ground_truth account roles ONLY in separate ground_truth table
                for acc, role in [(originator, "COMPROMISED" if spec.scenario_id == "account_takeover_burst" else "GENUINE")] + [(m, "MULE") for m in primary_chain + backup_mules]:
                    acc_tok = tokenize_account(acc["bank"], acc["account_id"])
                    cur.execute(
                        """
                        INSERT INTO ground_truth (
                            entity_type, entity_key, bank_name, account_token, label, persona, pattern_type, is_hard_negative, seed_tag, notes
                        ) VALUES ('ACCOUNT', %s, %s, %s, %s, 'attacker_sim', %s, FALSE, %s, %s)
                        ON CONFLICT (entity_key) DO NOTHING
                        """,
                        (f"ACC:{run_id}:{acc['bank']}:{acc['account_id']}", acc["bank"], acc_tok, role, spec.pattern_type, run_id, f"Scenario {spec.scenario_id}"),
                    )

        # FSM Execution Loop
        fsm_state = "STAGING"
        hop_idx = 0
        step_idx = 0
        stall_count = 0
        cur_delay_sec = params.hop_delay_sec
        money_through = 0
        adaptations_performed: List[Dict[str, Any]] = []
        decision_logs: List[Dict[str, Any]] = []
        dropped_accounts: set[str] = set()
        channel_idx = 0
        device_ip = "Mobile:185.220.101.9" if params.new_device_spoof else "Mobile:103.42.19.88"
        last_adapt_action: Optional[str] = None
        seed_tag = f"ATK_{run_id}"

        while hop_idx < len(planned_hops) and fsm_state not in ("COMPLETED", "ABORTED"):
            hop = planned_hops[hop_idx]
            s_acc = hop["sender"]
            r_acc = hop["receiver"]
            if r_acc["account_id"] in dropped_accounts and backup_mules:
                r_acc = next((bm for bm in backup_mules if bm["account_id"] not in dropped_accounts and bm["account_id"] != s_acc["account_id"]), r_acc)
                hop["receiver"] = r_acc

            if s_acc["account_id"] == r_acc["account_id"] and backup_mules:
                r_acc = backup_mules[0]

            amt = max(1000, int(hop["amount"]))
            with get_conn(s_acc["bank"]) as b_conn:
                with b_conn.cursor() as b_cur:
                    b_cur.execute(
                        "SELECT current_balance - COALESCE(held_balance, 0) FROM accounts WHERE account_id = %s",
                        (s_acc["account_id"],),
                    )
                    bal_row = b_cur.fetchone()
                    avail_bal = int(bal_row[0] or 0) if bal_row else 0
            if avail_bal < amt:
                if avail_bal >= 500:
                    amt = max(500, avail_bal // 2)
                else:
                    fsm_state = "ABORTED"
                    break
            ch = hop.get("channel_hint") or params.channels[channel_idx % len(params.channels)]

            # Deterministic transaction ID tied to (run_id, step_idx)
            step_idx += 1
            tx_id = f"TXN_ATK_{hashlib.sha1(f'{run_id}:{step_idx}'.encode()).hexdigest()[:11].upper()}"
            fsm_state = "HOP_SUBMITTED"

            req = SubmitTransactionRequest(
                sender_bank=s_acc["bank"],
                sender_account_id=s_acc["account_id"],
                receiver_bank=r_acc["bank"],
                receiver_account_id=r_acc["account_id"],
                amount=amt,
                channel=ch,
                device_ip=device_ip,
                location=s_acc["city"],
                tx_timestamp=sim_ts,
                correlation_id=f"{run_id}_step{step_idx}",
                transaction_id=tx_id,
                simulation_source="ATTACKER_FSM",
                seed_tag=seed_tag,
                recipient_is_new=True,
            )

            receipt = self.pipeline.submit_transaction(req)
            # STRICT BLINDING: Attacker FSM consumes ONLY receipt.sender_view!
            sender_view: SenderObservableOutcome = receipt.sender_view
            obs = sender_view.observable_status

            # Record transaction ground truth cleanly in central ground_truth (isolated from inference)
            with get_conn("CENTRAL") as c_conn:
                with c_conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO ground_truth (
                            entity_type, entity_key, bank_name, account_token, transaction_id,
                            label, persona, pattern_type, is_hard_negative, seed_tag, notes
                        ) VALUES ('TRANSACTION', %s, %s, %s, %s, 'MULE', 'attacker_sim', %s, FALSE, %s, %s)
                        ON CONFLICT (entity_key) DO NOTHING
                        """,
                        (
                            f"TXN:{tx_id}", s_acc["bank"], tokenize_account(s_acc["bank"], s_acc["account_id"]),
                            tx_id, spec.pattern_type, run_id, f"hop={hop_idx},fsm={fsm_state}",
                        ),
                    )

            fsm_state = "OBSERVE_OUTCOME"
            if obs == "completed":
                money_through += amt
                reward = 1.0 + round(amt / max(1, params.amount), 3)
                if last_adapt_action:
                    policy.record_reward(last_adapt_action, reward)
                last_adapt_action = None

                self._log_decision(
                    run_id=run_id, step_idx=step_idx, hop_idx=hop_idx, fsm_state="ADVANCE",
                    scenario_id=spec.scenario_id, policy_type=policy_type,
                    action_chosen="submit_hop",
                    parameters_used={"amount": amt, "channel": ch, "delay_sec": cur_delay_sec, "sender": tokenize_account(s_acc["bank"], s_acc["account_id"]), "receiver": tokenize_account(r_acc["bank"], r_acc["account_id"])},
                    transaction_id=tx_id, observable_outcome=obs, reward=reward,
                )
                decision_logs.append({"step": step_idx, "hop": hop_idx, "action": "submit_hop", "observable_outcome": obs, "amount": amt, "channel": ch})

                # Propagate split/adapted amount down serial chain so downstream relay has funds
                if hop_idx + 1 < len(planned_hops) and planned_hops[hop_idx + 1]["sender"]["account_id"] == r_acc["account_id"]:
                    planned_hops[hop_idx + 1]["amount"] = min(
                        planned_hops[hop_idx + 1]["amount"],
                        max(1000, int(amt * 0.94)),
                    )

                hop_idx += 1
                sim_ts = sim_ts + timedelta(seconds=cur_delay_sec)
            else:
                # Hop stalled ('pending' | 'processing' | 'refunded') -> Attacker ADAPTS without knowing why!
                stall_count += 1
                if last_adapt_action:
                    policy.record_reward(last_adapt_action, -0.5)

                fsm_state = "ADAPT"
                adapt_action, adapt_params = policy.choose_adaptation(
                    allowed_actions=list(spec.adaptation_options),
                    stall_count=stall_count,
                    max_adaptations=params.max_adaptations,
                    rng=rng,
                    context={"hop_idx": hop_idx, "current_amount": amt, "channel": ch},
                )
                last_adapt_action = adapt_action

                self._log_decision(
                    run_id=run_id, step_idx=step_idx, hop_idx=hop_idx, fsm_state=fsm_state,
                    scenario_id=spec.scenario_id, policy_type=policy_type,
                    action_chosen=adapt_action, parameters_used=adapt_params,
                    transaction_id=tx_id, observable_outcome=obs, reward=-0.5,
                )
                decision_logs.append({"step": step_idx, "hop": hop_idx, "action": adapt_action, "observable_outcome": obs, "params": adapt_params})
                adaptations_performed.append({"step": step_idx, "hop": hop_idx, "observed": obs, "action": adapt_action, "params": adapt_params})

                if adapt_action == "abort":
                    policy.record_reward("abort", -1.0)
                    fsm_state = "ABORTED"
                    break
                elif adapt_action == "slow_down":
                    cur_delay_sec = min(3600, int(cur_delay_sec * float(adapt_params.get("delay_multiplier", 2.0))) + int(adapt_params.get("extra_seconds", 30)))
                    sim_ts = sim_ts + timedelta(seconds=cur_delay_sec)
                elif adapt_action == "split_smaller":
                    factor = float(adapt_params.get("split_factor", 0.5))
                    hop["amount"] = max(1000, int(amt * factor))
                elif adapt_action == "switch_route":
                    channel_idx += 1
                    hop["channel_hint"] = params.channels[channel_idx % len(params.channels)]
                elif adapt_action == "drop_mule":
                    dropped_accounts.add(r_acc["account_id"])
                    if backup_mules:
                        alt = next((bm for bm in backup_mules if bm["account_id"] not in dropped_accounts and bm["account_id"] != s_acc["account_id"]), None)
                        if alt:
                            hop["receiver"] = alt
                elif adapt_action == "retry":
                    sim_ts = sim_ts + timedelta(seconds=15)

        final_status = "ABORTED" if fsm_state == "ABORTED" else "COMPLETED"
        stats = {
            "final_fsm_state": final_status,
            "steps_executed": step_idx,
            "hops_completed": hop_idx,
            "total_hops_planned": len(planned_hops),
            "money_through": money_through,
            "stall_count": stall_count,
            "adaptations_count": len(adaptations_performed),
            "bandit_stats": policy.snapshot() if isinstance(policy, BanditAttackerPolicy) else None,
        }
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    "UPDATE simulator_runs SET status = %s, stats = %s::jsonb, ended_at = CURRENT_TIMESTAMP WHERE run_id = %s",
                    (final_status, json.dumps(stats), run_id),
                )

        return {
            "run_id": run_id,
            "scenario_id": spec.scenario_id,
            "scenario_version": spec.version,
            "policy_type": policy_type,
            "seed": seed,
            "status": final_status,
            "stats": stats,
            "adaptations": adaptations_performed,
            "decisions": decision_logs,
        }

    def _log_decision(
        self,
        *,
        run_id: str,
        step_idx: int,
        hop_idx: int,
        fsm_state: str,
        scenario_id: str,
        policy_type: str,
        action_chosen: str,
        parameters_used: Dict[str, Any],
        transaction_id: Optional[str],
        observable_outcome: str,
        reward: float,
    ) -> None:
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO attacker_decisions (
                        run_id, step_idx, hop_idx, fsm_state, scenario_id, policy_type,
                        action_chosen, parameters_used, transaction_id, observable_outcome, reward
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s)
                    """,
                    (
                        run_id, step_idx, hop_idx, fsm_state, scenario_id, policy_type,
                        action_chosen, json.dumps(parameters_used, default=str),
                        transaction_id, observable_outcome, reward,
                    ),
                )

    def replay_run(self, original_run_id: str) -> Dict[str, Any]:
        """Replays a historical SCENARIO run identically from its stored (scenario_id, seed, policy_type, params)."""
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute("SELECT scenario_id, policy_type, seed, config FROM simulator_runs WHERE run_id = %s", (original_run_id,))
                row = cur.fetchone()
                if not row:
                    raise ValueError(f"simulator_runs not found: {original_run_id}")
                scenario_id, policy_type, seed, cfg = row
        params_cfg = (cfg or {}).get("params") or {}
        base_ts_str = (cfg or {}).get("base_timestamp")
        base_ts = datetime.fromisoformat(base_ts_str) if base_ts_str else None
        return self.run_scenario(
            scenario_id=scenario_id,
            policy_type=policy_type or "scripted",
            seed=int(seed),
            param_overrides=params_cfg,
            replay_of_run_id=original_run_id,
            base_timestamp=base_ts,
        )
