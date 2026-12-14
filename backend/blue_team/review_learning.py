"""
Human Review & Controlled Learning Pipeline (Part 10).
- Supports all 6 human analyst decisions.
- Detects conflicting analyst feedback and preserves disagreements for adjudication.
- Links feedback to learning_dataset_samples (never training on unreviewed model predictions).
- Updates RL Q-learning episode reward and Red Team observable outcome feedback.
- Orchestrates controlled retraining, evaluation gate, promotion, and rollback.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, Optional

from phase2.schema import get_central_pg_connection, initialize_master_phase2_tables

from .ml_models import (
    BLUE_FEATURE_NAMES,
    load_active_blue_model,
    promote_or_rollback_model,
    retrain_candidate_model,
)
from .rl_agent import GLOBAL_BLUE_RL_AGENT

VALID_HUMAN_DECISIONS = {
    "CONFIRMED_MULE",
    "CONFIRMED_SUSPICIOUS",
    "GENUINE",
    "INCONCLUSIVE",
    "INSUFFICIENT_EVIDENCE",
    "REQUIRES_FURTHER_INVESTIGATION",
}

POSITIVE_DECISIONS = {"CONFIRMED_MULE", "CONFIRMED_SUSPICIOUS"}
NEGATIVE_DECISIONS = {"GENUINE"}


def submit_human_review(
    investigation_id: str,
    analyst_id: str,
    human_decision: str,
    explanation: str = "",
    corrected_interpretation: str = "",
    additional_evidence: Optional[List[str]] = None,
    supporting_tx_ids: Optional[List[str]] = None,
    analyst_confidence: float = 0.90,
) -> Dict[str, Any]:
    initialize_master_phase2_tables()
    decision = human_decision.strip().upper()
    if decision not in VALID_HUMAN_DECISIONS:
        raise ValueError(f"Invalid human_decision '{human_decision}'. Allowed: {sorted(VALID_HUMAN_DECISIONS)}")

    conn = get_central_pg_connection()
    review_id = f"REV_{uuid.uuid4().hex[:10].upper()}"
    conflict_with: Optional[str] = None
    adjudication_status = "ACCEPTED"

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT transaction_id, subject_token, predicted_finding,
                       calibrated_probability, model_version, lead_summary
                FROM blue_investigations
                WHERE investigation_id = %s
                """,
                (investigation_id,),
            )
            inv = cur.fetchone()
            if not inv:
                raise ValueError(f"Investigation {investigation_id} not found")
            tx_id, subj_tok, pred_finding, cal_prob, mod_ver, lead_sum = inv

            # Check prior reviews for conflict preservation
            cur.execute(
                """
                SELECT review_id, human_decision
                FROM human_reviews
                WHERE investigation_id = %s AND adjudication_status <> 'SUPERSEDED'
                ORDER BY id DESC LIMIT 1
                """,
                (investigation_id,),
            )
            prev = cur.fetchone()
            if prev:
                prev_id, prev_dec = prev
                is_conflict = (
                    (prev_dec in POSITIVE_DECISIONS and decision in NEGATIVE_DECISIONS)
                    or (prev_dec in NEGATIVE_DECISIONS and decision in POSITIVE_DECISIONS)
                )
                if is_conflict:
                    conflict_with = prev_id
                    adjudication_status = "CONFLICT_PENDING_ADJUDICATION"

            prev_output = {
                "predicted_finding": pred_finding,
                "calibrated_probability": cal_prob,
            }
            cur.execute(
                """
                INSERT INTO human_reviews (
                    review_id, investigation_id, analyst_id, human_decision,
                    explanation, corrected_interpretation, additional_evidence,
                    supporting_tx_ids, previous_model_output, previous_model_version,
                    analyst_confidence, conflicts_with_review_id, adjudication_status
                ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s, %s)
                """,
                (
                    review_id,
                    investigation_id,
                    analyst_id,
                    decision,
                    explanation,
                    corrected_interpretation,
                    json.dumps(additional_evidence or []),
                    json.dumps(supporting_tx_ids or [tx_id]),
                    json.dumps(prev_output),
                    mod_ver,
                    float(analyst_confidence),
                    conflict_with,
                    adjudication_status,
                ),
            )

            new_inv_status = (
                "CONFLICT_ADJUDICATION"
                if adjudication_status == "CONFLICT_PENDING_ADJUDICATION"
                else ("OPEN" if decision == "REQUIRES_FURTHER_INVESTIGATION" else "REVIEWED")
            )
            cur.execute(
                "UPDATE blue_investigations SET status = %s, updated_at = CURRENT_TIMESTAMP WHERE investigation_id = %s",
                (new_inv_status, investigation_id),
            )

            # Update learning dataset ONLY with clear human-verified polarity (never unreviewed predictions!)
            feat_vec = dict((lead_sum or {}).get("feature_vector") or {})
            if not feat_vec:
                feat_vec = {k: 0.0 for k in BLUE_FEATURE_NAMES}

            if adjudication_status == "CONFLICT_PENDING_ADJUDICATION":
                label_source = "DISPUTED"
                binary_label = None
                eligible = False
                # Mark existing sample disputed so disputed cases never silently poison training
                cur.execute(
                    """
                    UPDATE learning_dataset_samples
                    SET label_source = 'DISPUTED', binary_label = NULL, eligible_for_training = FALSE
                    WHERE investigation_id = %s
                    """,
                    (investigation_id,),
                )
            elif decision in POSITIVE_DECISIONS:
                label_source = "HUMAN_REVIEWED"
                binary_label = 1
                eligible = True
            elif decision in NEGATIVE_DECISIONS:
                label_source = "HUMAN_REVIEWED"
                binary_label = 0
                eligible = True
            else:
                label_source = "INCONCLUSIVE"
                binary_label = None
                eligible = False

            sample_id = f"SMP_{uuid.uuid4().hex[:10].upper()}"
            cur.execute(
                """
                INSERT INTO learning_dataset_samples (
                    sample_id, dataset_version, investigation_id, transaction_id,
                    subject_token, feature_vector, label_source, binary_label,
                    split_bucket, eligible_for_training
                ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, 'TRAIN', %s)
                """,
                (
                    sample_id,
                    f"ds-human-{mod_ver}",
                    investigation_id,
                    tx_id,
                    subj_tok,
                    json.dumps(feat_vec),
                    label_source,
                    binary_label,
                    eligible,
                ),
            )

            cur.execute(
                """
                INSERT INTO phase2_audit_logs (actor_id, actor_role, bank_scope, event_type, resource_id, details)
                VALUES (%s, 'SOC_ANALYST', 'CONSORTIUM', 'HUMAN_REVIEW_SUBMITTED', %s, %s::jsonb)
                """,
                (analyst_id, investigation_id, json.dumps({"review_id": review_id, "decision": decision, "adjudication": adjudication_status})),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    # Propagate human outcome reward into Q-learning RL agent
    rl_update = GLOBAL_BLUE_RL_AGENT.apply_human_outcome_reward(investigation_id, decision, pred_finding)

    # Propagate permitted observable outcome to Red Team (strictly observable outcome only!)
    try:
        from red_team.policy import record_observable_outcome
        obs_rt = (
            "DETECTED_SUSPICIOUS"
            if decision in POSITIVE_DECISIONS
            else ("FALSE_POSITIVE_GENUINE" if decision in NEGATIVE_DECISIONS else "INCONCLUSIVE")
        )
        record_observable_outcome(tx_id, obs_rt, investigation_id=investigation_id)
    except Exception:
        pass

    return {
        "status": "ok",
        "review_id": review_id,
        "investigation_id": investigation_id,
        "human_decision": decision,
        "adjudication_status": adjudication_status,
        "conflicts_with_review_id": conflict_with,
        "dataset_sample_eligible": eligible,
        "rl_reward_update": rl_update,
    }


def get_learning_status() -> Dict[str, Any]:
    initialize_master_phase2_tables()
    _, active_ver, active_metrics = load_active_blue_model()
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT label_source, COUNT(*)
                FROM learning_dataset_samples
                GROUP BY label_source
                """
            )
            ds_counts = {r[0]: int(r[1]) for r in cur.fetchall()}

            cur.execute(
                """
                SELECT model_name, model_version, dataset_version, status, metrics, promoted_by, promoted_at, created_at
                FROM model_versions
                ORDER BY id DESC LIMIT 15
                """
            )
            versions = [
                {
                    "model_name": r[0],
                    "model_version": r[1],
                    "dataset_version": r[2],
                    "status": r[3],
                    "metrics": dict(r[4] or {}),
                    "promoted_by": r[5],
                    "promoted_at": r[6].isoformat() if r[6] else None,
                    "created_at": r[7].isoformat() if r[7] else None,
                }
                for r in cur.fetchall()
            ]

            cur.execute(
                """
                SELECT eval_id, candidate_version, baseline_version, precision_score,
                       recall_score, f1_score, roc_auc, pr_auc, brier_score,
                       confusion_matrix, passed_promotion_gate, gate_reason, evaluated_at
                FROM model_evaluation_runs
                ORDER BY id DESC LIMIT 10
                """
            )
            evals = [
                {
                    "eval_id": r[0],
                    "candidate_version": r[1],
                    "baseline_version": r[2],
                    "precision": r[3],
                    "recall": r[4],
                    "f1": r[5],
                    "roc_auc": r[6],
                    "pr_auc": r[7],
                    "brier_score": r[8],
                    "confusion_matrix": r[9],
                    "passed_promotion_gate": bool(r[10]),
                    "gate_reason": r[11],
                    "evaluated_at": r[12].isoformat() if r[12] else None,
                }
                for r in cur.fetchall()
            ]

            cur.execute(
                """
                SELECT policy_version, episodes_trained, avg_episode_reward, baseline_avg_reward, updated_at
                FROM rl_policy_snapshots
                ORDER BY updated_at DESC LIMIT 5
                """
            )
            rl_snaps = [
                {
                    "policy_version": r[0],
                    "episodes_trained": int(r[1]),
                    "avg_episode_reward": float(r[2]),
                    "baseline_avg_reward": float(r[3]),
                    "updated_at": r[4].isoformat() if r[4] else None,
                }
                for r in cur.fetchall()
            ]
        return {
            "active_model_version": active_ver,
            "active_model_metrics": active_metrics,
            "dataset_counts": ds_counts,
            "model_versions": versions,
            "evaluation_runs": evals,
            "rl_snapshots": rl_snaps,
        }
    finally:
        conn.close()


def list_reviews(pending_only: bool = False, limit: int = 40) -> List[Dict[str, Any]]:
    initialize_master_phase2_tables()
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            if pending_only:
                cur.execute(
                    """
                    SELECT investigation_id, transaction_id, subject_token, primary_bank,
                           status, predicted_finding, calibrated_probability, uncertainty_score,
                           gnn_classification, rl_recommended_action, recommended_disposition, created_at
                    FROM blue_investigations
                    WHERE status IN ('PENDING_REVIEW', 'CONFLICT_ADJUDICATION', 'OPEN')
                    ORDER BY id DESC LIMIT %s
                    """,
                    (limit,),
                )
                return [
                    {
                        "investigation_id": r[0],
                        "transaction_id": r[1],
                        "subject_token": r[2],
                        "primary_bank": r[3],
                        "status": r[4],
                        "predicted_finding": r[5],
                        "calibrated_probability": r[6],
                        "uncertainty_score": r[7],
                        "gnn_classification": r[8],
                        "rl_recommended_action": r[9],
                        "recommended_disposition": r[10],
                        "created_at": r[11].isoformat() if r[11] else None,
                    }
                    for r in cur.fetchall()
                ]

            cur.execute(
                """
                SELECT r.review_id, r.investigation_id, r.analyst_id, r.human_decision,
                       r.explanation, r.corrected_interpretation, r.previous_model_output,
                       r.previous_model_version, r.adjudication_status,
                       r.conflicts_with_review_id, r.reviewed_at, b.transaction_id, b.primary_bank
                FROM human_reviews r
                JOIN blue_investigations b ON r.investigation_id = b.investigation_id
                ORDER BY r.id DESC LIMIT %s
                """,
                (limit,),
            )
            return [
                {
                    "review_id": r[0],
                    "investigation_id": r[1],
                    "analyst_id": r[2],
                    "human_decision": r[3],
                    "explanation": r[4],
                    "corrected_interpretation": r[5],
                    "previous_model_output": dict(r[6] or {}),
                    "previous_model_version": r[7],
                    "adjudication_status": r[8],
                    "conflicts_with_review_id": r[9],
                    "reviewed_at": r[10].isoformat() if r[10] else None,
                    "transaction_id": r[11],
                    "primary_bank": r[12],
                }
                for r in cur.fetchall()
            ]
    finally:
        conn.close()
