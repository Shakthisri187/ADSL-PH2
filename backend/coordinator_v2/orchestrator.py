"""
Phase 5 Coordinator Orchestrator:
Executes the 6-stage pre-settlement evaluation pipeline (target < 200 ms), logs per-stage latencies,
tracks per-hop and cumulative chain scores along A->B->C->D, and persists decisions & RL experiences.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from adsl_core.db import get_conn
from adsl_core.logging import get_logger
from adsl_core.signing import tokenize_account
from ml_banks.predictor import BANK_PREDICTORS

from .bayesian_belief import GLOBAL_BELIEF_TRACKER
from .ego_subgraph import extract_cross_bank_ego_subgraph
from .meta_learner import GLOBAL_META_LEARNER
from .policy_engine import GLOBAL_POLICY_MANAGER, compute_policy_reward
from .temporal_graph_model import GLOBAL_TEMPORAL_GRAPH_MODEL

logger = get_logger(__name__)


class CoordinatorV2Orchestrator:
    """Orchestrates the 6-stage learned coordinator pipeline before transaction settlement."""

    def evaluate_transaction(
        self,
        *,
        transaction_id: str,
        sender_bank: str,
        sender_account_id: str,
        receiver_bank: str,
        receiver_account_id: str,
        amount: int,
        channel: str = "UPI",
        device_ip: str = "",
        tx_ts: Optional[datetime] = None,
        correlation_id: Optional[str] = None,
        chain_id_override: Optional[str] = None,
        exposure_cap_util: float = 0.0,
        policy_mode_override: Optional[str] = None,
        persist_decision: bool = True,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter()
        s_bank = sender_bank.strip().upper()
        r_bank = receiver_bank.strip().upper()
        ref_ts = (tx_ts or datetime.now(timezone.utc).replace(tzinfo=None)).replace(microsecond=0)
        sender_tok = tokenize_account(s_bank, sender_account_id)
        receiver_tok = tokenize_account(r_bank, receiver_account_id)
        is_cross_bank = s_bank != r_bank

        # ── Stage 1: Sending Bank's Calibrated Conformal Model ─────────────────
        t1 = time.perf_counter()
        bank_pred = BANK_PREDICTORS[s_bank].predict_transaction(
            account_id=sender_account_id,
            amount=int(amount),
            channel=channel,
            tx_ts=ref_ts,
            counterpart_id=receiver_account_id,
            is_outgoing=True,
            is_cross_bank=is_cross_bank,
            device_ip=device_ip,
            exclude_transaction_id=transaction_id,
        )
        bank_prob = float(bank_pred["calibrated_probability"])
        bank_conformal = str(bank_pred["conformal_label"])
        s1_ms = (time.perf_counter() - t1) * 1000.0

        # ── Stage 2: 2-3 Hop Ego-Subgraph (cross_bank_edges + shadow_edges) ────
        t2 = time.perf_counter()
        ego_data = extract_cross_bank_ego_subgraph(
            sender_token=sender_tok,
            receiver_token=receiver_tok,
            tx_ts=ref_ts,
            hops=2,
            max_edges=128,
        )
        upstream = ego_data.get("upstream_chain")
        chain_id = chain_id_override or (upstream["chain_id"] if upstream else f"CHN_{transaction_id}")
        chain_hop_index = (upstream["prev_hop_index"] + 1) if upstream else 0
        s2_ms = (time.perf_counter() - t2) * 1000.0

        # ── Stage 3: Temporal Graph Model (TGNMemory + GATv2 / GRU+GATv2 fallback)
        t3 = time.perf_counter()
        graph_out = GLOBAL_TEMPORAL_GRAPH_MODEL.update_and_predict(
            sender_token=sender_tok,
            receiver_token=receiver_tok,
            amount=int(amount),
            channel=channel,
            is_cross_bank=is_cross_bank,
            tx_ts=ref_ts,
            ego_data=ego_data,
        )
        graph_risk = float(graph_out["graph_risk"])
        anomaly_sig = float(graph_out["anomaly_signal"])
        sender_role = str(graph_out["sender_role"])
        receiver_role = str(graph_out["receiver_role"])
        s3_ms = (time.perf_counter() - t3) * 1000.0

        # ── Stage 4: Calibrated Stacking Meta-Learner + MAPIE Conformal Label ──
        t4 = time.perf_counter()
        meta_prob, meta_conformal = GLOBAL_META_LEARNER.predict(
            bank_prob=bank_prob,
            bank_conformal_label=bank_conformal,
            graph_risk=graph_risk,
            anomaly_signal=anomaly_sig,
            is_cross_bank=is_cross_bank,
            shadow_edge_count=int(ego_data.get("shadow_edge_count", 0)),
            ego_edge_count=int(ego_data.get("edge_count", 0)),
            chain_hop_index=chain_hop_index,
        )
        s4_ms = (time.perf_counter() - t4) * 1000.0

        # ── Stage 5: Sequential Per-Account Bayesian Belief & Confidence ────────
        t5 = time.perf_counter()
        s_bel_rec = GLOBAL_BELIEF_TRACKER.update_belief(
            account_token=sender_tok,
            bank_name=s_bank,
            evidence_type="transaction",
            strength=meta_prob,
            predicted_role=sender_role,
            evidence_ref=transaction_id,
            persist=persist_decision,
        )
        r_bel_rec = GLOBAL_BELIEF_TRACKER.update_belief(
            account_token=receiver_tok,
            bank_name=r_bank,
            evidence_type="transaction",
            strength=meta_prob,
            predicted_role=receiver_role,
            evidence_ref=transaction_id,
            persist=persist_decision,
        )
        # If shadow edges exist in immediate ego neighborhood, update honeypot belief observation
        if int(ego_data.get("shadow_edge_count", 0)) > 0:
            r_bel_rec = GLOBAL_BELIEF_TRACKER.update_belief(
                account_token=receiver_tok,
                bank_name=r_bank,
                evidence_type="honeypot_observation",
                strength=min(1.0, 0.35 * ego_data["shadow_edge_count"]),
                predicted_role=receiver_role,
                evidence_ref=transaction_id,
                persist=persist_decision,
            )
        s5_ms = (time.perf_counter() - t5) * 1000.0

        # ── Stage 6: RL Action Policy (PPO / Bandit) + Per-Hop & Chain Score ───
        t6 = time.perf_counter()
        policy_out = GLOBAL_POLICY_MANAGER.choose_action(
            sender_belief=s_bel_rec["belief"],
            sender_confidence=s_bel_rec["confidence"],
            receiver_belief=r_bel_rec["belief"],
            receiver_confidence=r_bel_rec["confidence"],
            meta_prob=meta_prob,
            meta_conformal_label=meta_conformal,
            sender_role=sender_role,
            receiver_role=receiver_role,
            chain_hop_index=chain_hop_index,
            amount=int(amount),
            exposure_cap_util=exposure_cap_util,
            policy_mode_override=policy_mode_override,
        )
        hop_score = round(meta_prob, 6)
        if upstream:
            prev_cum = float(upstream["prev_cumulative_score"])
            # Discounted noisy-OR chain accumulation along A -> B -> C -> D
            cumulative_chain_score = round(min(1.0, 1.0 - (1.0 - 0.85 * prev_cum) * (1.0 - hop_score)), 6)
        else:
            cumulative_chain_score = hop_score
        s6_ms = (time.perf_counter() - t6) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        latency_breakdown = {
            "stage1_bank_model_ms": round(s1_ms, 3),
            "stage2_ego_subgraph_ms": round(s2_ms, 3),
            "stage3_temporal_graph_ms": round(s3_ms, 3),
            "stage4_meta_learner_ms": round(s4_ms, 3),
            "stage5_bayesian_belief_ms": round(s5_ms, 3),
            "stage6_policy_ms": round(s6_ms, 3),
            "total_latency_ms": round(total_ms, 3),
        }

        decision_id = f"CD2_{uuid.uuid4().hex[:12].upper()}"
        result = {
            "decision_id": decision_id,
            "transaction_id": transaction_id,
            "chain_id": chain_id,
            "chain_hop_index": chain_hop_index,
            "sender_token": sender_tok,
            "receiver_token": receiver_tok,
            "source_bank": s_bank,
            "destination_bank": r_bank,
            "amount": int(amount),
            "bank_model": {
                "loaded": bool(bank_pred.get("model_loaded", False)),
                "version": bank_pred.get("model_version"),
                "probability": bank_prob,
                "conformal_label": bank_conformal,
            },
            "ego_subgraph": {
                "node_count": ego_data["node_count"],
                "edge_count": ego_data["edge_count"],
                "shadow_edge_count": ego_data["shadow_edge_count"],
                "cross_bank_ratio": ego_data["cross_bank_ratio"],
            },
            "temporal_graph": graph_out,
            "meta_learner": {
                "probability": meta_prob,
                "conformal_label": meta_conformal,
            },
            "beliefs": {
                "sender": {"belief": s_bel_rec["belief"], "confidence": s_bel_rec["confidence"], "role": sender_role},
                "receiver": {"belief": r_bel_rec["belief"], "confidence": r_bel_rec["confidence"], "role": receiver_role},
            },
            "hop_score": hop_score,
            "cumulative_chain_score": cumulative_chain_score,
            "policy_action": policy_out["action"],
            "derived_risk_level": policy_out["derived_risk_level"],
            "policy_source": policy_out["policy_source"],
            "verification_required": policy_out["verification_required"],
            "state_vector": policy_out["state_vector"],
            "latency_breakdown_ms": latency_breakdown,
        }

        if persist_decision:
            with get_conn("CENTRAL") as c_conn:
                with c_conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO coordinator_v2_decisions (
                            decision_id, transaction_id, correlation_id, chain_id, chain_hop_index,
                            sender_token, receiver_token, source_bank, destination_bank, amount,
                            bank_prob, bank_conformal_label, graph_risk, anomaly_signal,
                            predicted_sender_role, predicted_receiver_role,
                            meta_prob, meta_conformal_label,
                            sender_belief, receiver_belief, sender_confidence, receiver_confidence,
                            hop_score, cumulative_chain_score,
                            policy_action, derived_risk_level, policy_source,
                            latency_breakdown_ms, total_latency_ms
                        ) VALUES (
                            %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s,
                            %s, %s,
                            %s, %s, %s, %s,
                            %s, %s,
                            %s, %s, %s,
                            %s::jsonb, %s
                        )
                        ON CONFLICT (transaction_id) DO UPDATE SET
                            policy_action = EXCLUDED.policy_action,
                            derived_risk_level = EXCLUDED.derived_risk_level,
                            hop_score = EXCLUDED.hop_score,
                            cumulative_chain_score = EXCLUDED.cumulative_chain_score,
                            latency_breakdown_ms = EXCLUDED.latency_breakdown_ms,
                            total_latency_ms = EXCLUDED.total_latency_ms
                        """,
                        (
                            decision_id, transaction_id, correlation_id, chain_id, chain_hop_index,
                            sender_tok, receiver_tok, s_bank, r_bank, int(amount),
                            bank_prob, bank_conformal, graph_risk, anomaly_sig,
                            sender_role, receiver_role,
                            meta_prob, meta_conformal,
                            s_bel_rec["belief"], r_bel_rec["belief"], s_bel_rec["confidence"], r_bel_rec["confidence"],
                            hop_score, cumulative_chain_score,
                            policy_out["action"], policy_out["derived_risk_level"], policy_out["policy_source"],
                            json.dumps(latency_breakdown), round(total_ms, 3),
                        ),
                    )
                    cur.execute(
                        """
                        INSERT INTO coordinator_policy_experiences (
                            transaction_id, policy_source, state_vector, action, reward, outcome_metadata
                        ) VALUES (%s, %s, %s::jsonb, %s, 0.0, %s::jsonb)
                        """,
                        (
                            transaction_id,
                            policy_out["policy_source"],
                            json.dumps(policy_out["state_vector"]),
                            policy_out["action"],
                            json.dumps({"chain_id": chain_id, "chain_hop_index": chain_hop_index, "subject_role": policy_out["subject_role"]}),
                        ),
                    )
                    from adsl_core.audit import append_audit_log_with_conn
                    from adsl_core.rbac import get_current_actor, get_current_role

                    append_audit_log_with_conn(
                        c_conn,
                        actor=get_current_actor("COORDINATOR_V2"),
                        actor_role=get_current_role("system"),
                        action="COORDINATOR_DECISION",
                        resource_type="TRANSACTION",
                        resource_id=transaction_id,
                        bank_scope=f"{s_bank}->{r_bank}",
                        payload={
                            "decision_id": decision_id,
                            "policy_action": policy_out["action"],
                            "derived_risk_level": policy_out["derived_risk_level"],
                            "meta_prob": meta_prob,
                            "hop_score": hop_score,
                            "cumulative_chain_score": cumulative_chain_score,
                        },
                    )
                c_conn.commit()

            try:
                from security_v2.ed25519_signer import sign_model_assessment

                assess_sig = sign_model_assessment(
                    decision_id=decision_id,
                    assessment_payload={
                        "decision_id": decision_id,
                        "transaction_id": transaction_id,
                        "source_bank": s_bank,
                        "destination_bank": r_bank,
                        "bank_prob": bank_prob,
                        "graph_risk": graph_out.get("graph_risk"),
                        "meta_prob": meta_prob,
                        "policy_action": policy_out["action"],
                    },
                    signer_actor="COORDINATOR_V2",
                )
                result["model_version_hashes"] = assess_sig["model_version_hashes"]
                result["assessment_signature"] = {
                    "signature_id": assess_sig["signature_id"],
                    "key_id": assess_sig["key_id"],
                    "payload_sha256": assess_sig["payload_sha256"],
                    "signature_b64": assess_sig["signature_b64"],
                }
            except Exception:
                pass

        logger.info(
            "coordinator_v2_evaluated",
            extra={
                "extra_fields": {
                    "transaction_id": transaction_id,
                    "policy_action": policy_out["action"],
                    "derived_risk_level": policy_out["derived_risk_level"],
                    "hop_score": hop_score,
                    "cumulative_chain_score": cumulative_chain_score,
                    **latency_breakdown,
                }
            },
        )
        return result

    def apply_analyst_feedback(
        self,
        *,
        transaction_id: str,
        account_bank: str,
        account_id: str,
        verdict: str,  # 'CONFIRMED_MULE' | 'CONFIRMED_GENUINE' | 'INCONCLUSIVE' | 'VICTIM'
        extra_ring_accounts_discovered: int = 0,
    ) -> Dict[str, Any]:
        """Updates sequential Bayesian belief AND logs bandit/PPO reward feedback from analyst review."""
        tok = tokenize_account(account_bank, account_id)
        v = verdict.strip().upper()
        strength_map = {
            "CONFIRMED_MULE": (1.0, "mule"),
            "CONFIRMED_SUSPICIOUS": (0.7, "mule"),
            "CONFIRMED_GENUINE": (0.05, "normal"),
            "VICTIM": (0.1, "victim"),
            "INCONCLUSIVE": (0.5, None),
        }
        strength, role = strength_map.get(v, (0.5, None))
        bel = GLOBAL_BELIEF_TRACKER.update_belief(
            account_token=tok,
            bank_name=account_bank.upper(),
            evidence_type="analyst_label",
            strength=strength,
            predicted_role=role,
            evidence_ref=transaction_id,
        )

        reward_updated = 0.0
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT exp_id, state_vector, action
                    FROM coordinator_policy_experiences
                    WHERE transaction_id = %s
                    ORDER BY exp_id DESC LIMIT 1
                    """,
                    (transaction_id,),
                )
                row = cur.fetchone()
                if row:
                    exp_id, state_vec, act = int(row[0]), list(row[1]), str(row[2])
                    cur.execute("SELECT amount, chain_hop_index FROM coordinator_v2_decisions WHERE transaction_id = %s", (transaction_id,))
                    drow = cur.fetchone()
                    amt = int(drow[0]) if drow else 10000
                    hop_i = int(drow[1]) if drow else 0
                    reward_updated = compute_policy_reward(
                        action=act,
                        true_role=role or "normal",
                        amount=amt,
                        chain_hop_index=hop_i,
                        extra_ring_accounts_discovered=extra_ring_accounts_discovered,
                    )
                    cur.execute(
                        "UPDATE coordinator_policy_experiences SET reward = %s, outcome_metadata = outcome_metadata || %s::jsonb WHERE exp_id = %s",
                        (reward_updated, json.dumps({"verdict": v}), exp_id),
                    )
                    GLOBAL_POLICY_MANAGER.record_outcome_feedback(state_vector=state_vec, action=act, reward=reward_updated)
            c_conn.commit()

        return {"transaction_id": transaction_id, "updated_belief": bel, "policy_reward": round(reward_updated, 4)}


PHASE5_COORDINATOR = CoordinatorV2Orchestrator()


def score_submission_with_phase5_coordinator(payload: Dict[str, Any]):
    """UnifiedSubmissionPipeline scoring callback backed by the 6-stage Phase 5 Coordinator."""
    from simulator.submission_pipeline import DecisionOutcome

    s_bank = str(payload.get("source_bank", "SBI")).upper()
    # Cold-start test DB protection when neither per-bank nor PPO/meta checkpoints are initialized yet
    b_stat = BANK_PREDICTORS[s_bank].status()
    if (not b_stat.get("loaded")) and (not GLOBAL_POLICY_MANAGER.ppo_loaded):
        return DecisionOutcome(decision="ALLOW", model_version="phase5-untrained-coldstart")

    tx_ts_raw = payload.get("tx_timestamp")
    tx_ts = datetime.fromisoformat(tx_ts_raw) if isinstance(tx_ts_raw, str) else tx_ts_raw
    res = PHASE5_COORDINATOR.evaluate_transaction(
        transaction_id=str(payload.get("transaction_id") or f"TX_{uuid.uuid4().hex[:10].upper()}"),
        sender_bank=s_bank,
        sender_account_id=str(payload.get("sender_account_id", "")),
        receiver_bank=str(payload.get("destination_bank", "SBI")).upper(),
        receiver_account_id=str(payload.get("receiver_account_id", "")),
        amount=int(payload.get("amount", 1000)),
        channel=str(payload.get("channel", "UPI")),
        device_ip=str(payload.get("device_ip", "")),
        tx_ts=tx_ts,
    )
    return DecisionOutcome(
        decision=res["policy_action"],
        model_version=f"{res['policy_source']}:{res['bank_model']['version']}",
        confidence=float(res["meta_learner"]["probability"]),
        metadata={
            "derived_risk_level": res["derived_risk_level"],
            "meta_conformal_label": res["meta_learner"]["conformal_label"],
            "hop_score": res["hop_score"],
            "cumulative_chain_score": res["cumulative_chain_score"],
            "chain_id": res["chain_id"],
            "latency_breakdown_ms": res["latency_breakdown_ms"],
        },
    )
