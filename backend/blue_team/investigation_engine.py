"""
Blue Team Investigation Orchestrator (Part 4, 6, 7, 8).
Ingests bank-adapted canonical transactions, updates the incremental graph,
runs the 7-agent LangGraph investigation, and persists all findings & provenance.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional

from adapters.registry import ingest_transaction_payload
from adapters.tokenization import authorize_bank_access
from phase2.schema import get_central_pg_connection, initialize_master_phase2_tables

from .agents import BLUE_TEAM_GRAPH
from .graph_manager import GLOBAL_DYNAMIC_GRAPH


def ingest_and_investigate(raw_payload: Dict[str, Any], run_investigation: bool = True) -> Dict[str, Any]:
    """
    1. Adapts bank-specific payload into CanonicalTransaction (preserving original score metadata).
    2. Incrementally updates DynamicCrossBankGraph.
    3. Executes 7-agent Blue Team investigation & persists evidence to PostgreSQL.
    """
    initialize_master_phase2_tables()
    ingest_res = ingest_transaction_payload(raw_payload)
    if not ingest_res.success or ingest_res.canonical_transaction is None:
        return {
            "success": False,
            "errors": [e.model_dump() for e in ingest_res.errors],
        }

    can = ingest_res.canonical_transaction
    GLOBAL_DYNAMIC_GRAPH.add_canonical_transaction(can)

    if not run_investigation:
        return {"success": True, "canonical_transaction": can.model_dump()}

    inv_id = f"INV_{uuid.uuid4().hex[:10].upper()}"
    t0 = time.perf_counter()
    participating = sorted({can.source_bank, can.destination_bank})

    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO blue_investigations (
                    investigation_id, transaction_id, subject_token, subject_account_ref,
                    primary_bank, participating_banks, status
                ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, 'IN_PROGRESS')
                """,
                (
                    inv_id,
                    can.transaction_id,
                    can.sender_token,
                    can.sender_account_ref,
                    can.source_bank,
                    json.dumps(participating),
                ),
            )
            cur.execute(
                "UPDATE canonical_transactions SET investigation_id = %s WHERE transaction_id = %s",
                (inv_id, can.transaction_id),
            )
        conn.commit()
    finally:
        conn.close()

    final_state = BLUE_TEAM_GRAPH.invoke(
        {
            "investigation_id": inv_id,
            "transaction_id": can.transaction_id,
            "canonical_tx": can.model_dump(),
            "subject_token": can.sender_token,
            "subject_account_ref": can.sender_account_ref,
            "primary_bank": can.source_bank,
            "evidence_items": [],
            "llm_modes": [],
        }
    )

    ml = final_state["mule_detection"]["calibrated_ml"]
    gatv2 = final_state["mule_detection"]["gatv2"]
    lead = final_state["lead_summary"]
    audit = final_state["evidence_audit"]
    rl_plan = final_state["rl_plan"]
    modes = [m for m in final_state.get("llm_modes", []) if m]
    primary_mode = next((m for m in modes if m.startswith("gemini:")), modes[0] if modes else "deterministic_evidence_fallback")
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE blue_investigations
                SET status = 'PENDING_REVIEW',
                    predicted_finding = %s,
                    calibrated_probability = %s,
                    uncertainty_score = %s,
                    gnn_mule_probability = %s,
                    gnn_classification = %s,
                    rl_recommended_action = %s,
                    recommended_disposition = %s,
                    model_version = %s,
                    evidence_sufficiency = %s,
                    lead_summary = %s::jsonb,
                    audit_report = %s::jsonb,
                    llm_mode = %s,
                    execution_ms = %s,
                    updated_at = CURRENT_TIMESTAMP
                WHERE investigation_id = %s
                """,
                (
                    ml["predicted_finding"],
                    ml["calibrated_probability"],
                    ml["uncertainty_score"],
                    gatv2.get("mule_probability"),
                    gatv2.get("classification", "UNKNOWN"),
                    rl_plan["recommended_action"],
                    lead["recommended_disposition"],
                    ml["model_version"],
                    lead["evidence_sufficiency"],
                    json.dumps({**lead, "feature_vector": ml["feature_vector"]}),
                    json.dumps(audit),
                    primary_mode,
                    elapsed_ms,
                    inv_id,
                ),
            )
        conn.commit()
    finally:
        conn.close()

    # Notify Red Team ONLY of permitted observable simulation outcome if tx belongs to a Red Team session
    _notify_red_team_observable_only(
        transaction_id=can.transaction_id,
        investigation_id=inv_id,
        predicted_finding=ml["predicted_finding"],
        calibrated_prob=ml["calibrated_probability"],
        uncertainty=ml["uncertainty_score"],
    )

    return {
        "success": True,
        "canonical_transaction": can.model_dump(),
        "investigation": get_blue_investigation(inv_id),
    }


def _notify_red_team_observable_only(
    transaction_id: str,
    investigation_id: str,
    predicted_finding: str,
    calibrated_prob: float,
    uncertainty: float,
) -> None:
    """
    Translates Blue Team investigation status into a permitted observable outcome
    for Red Team feedback ONLY (never exposing weights, features, or internal scores).
    """
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT ground_truth_is_suspicious FROM red_team_transactions WHERE transaction_id = %s",
                (transaction_id,),
            )
            row = cur.fetchone()
        if not row:
            return
        gt_suspicious = bool(row[0])
    finally:
        conn.close()

    if uncertainty >= 0.65:
        obs = "INCONCLUSIVE"
    elif "SUSPICIOUS" in predicted_finding or "MULE" in predicted_finding or calibrated_prob >= 0.60:
        obs = "DETECTED_SUSPICIOUS" if gt_suspicious else "FALSE_POSITIVE_GENUINE"
    elif "AMBIGUOUS" in predicted_finding:
        obs = "SENT_FOR_REVIEW"
    else:
        obs = "MISSED_SUSPICIOUS" if gt_suspicious else "SENT_FOR_REVIEW"

    try:
        from red_team.policy import record_observable_outcome
        record_observable_outcome(transaction_id, obs, investigation_id=investigation_id)
    except Exception:
        pass


def list_blue_investigations(
    bank_scope: str = "CONSORTIUM",
    status: str = "ALL",
    limit: int = 50,
) -> List[Dict[str, Any]]:
    initialize_master_phase2_tables()
    conn = get_central_pg_connection()
    try:
        clauses = []
        params: List[Any] = []
        scope = (bank_scope or "CONSORTIUM").strip().upper()
        if scope not in ("CONSORTIUM", "ALL", "ADSL_ADMIN"):
            clauses.append("(primary_bank = %s OR participating_banks ? %s)")
            params.extend([scope, scope])
        if status and status.upper() != "ALL":
            clauses.append("status = %s")
            params.append(status.upper())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)

        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT investigation_id, transaction_id, subject_token, primary_bank,
                       participating_banks, status, predicted_finding,
                       calibrated_probability, uncertainty_score, gnn_mule_probability,
                       gnn_classification, rl_recommended_action, recommended_disposition,
                       model_version, evidence_sufficiency, llm_mode, execution_ms,
                       created_at, updated_at
                FROM blue_investigations
                {where_sql}
                ORDER BY id DESC
                LIMIT %s
                """,
                params,
            )
            return [
                {
                    "investigation_id": r[0],
                    "transaction_id": r[1],
                    "subject_token": r[2],
                    "primary_bank": r[3],
                    "participating_banks": list(r[4] or []),
                    "status": r[5],
                    "predicted_finding": r[6],
                    "calibrated_probability": r[7],
                    "uncertainty_score": r[8],
                    "gnn_mule_probability": r[9],
                    "gnn_classification": r[10],
                    "rl_recommended_action": r[11],
                    "recommended_disposition": r[12],
                    "model_version": r[13],
                    "evidence_sufficiency": r[14],
                    "llm_mode": r[15],
                    "execution_ms": r[16],
                    "created_at": r[17].isoformat() if r[17] else None,
                    "updated_at": r[18].isoformat() if r[18] else None,
                }
                for r in cur.fetchall()
            ]
    finally:
        conn.close()


def get_blue_investigation(investigation_id: str, bank_scope: str = "CONSORTIUM") -> Optional[Dict[str, Any]]:
    initialize_master_phase2_tables()
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT investigation_id, transaction_id, subject_token, subject_account_ref,
                       primary_bank, participating_banks, status, predicted_finding,
                       calibrated_probability, uncertainty_score, gnn_mule_probability,
                       gnn_classification, rl_recommended_action, recommended_disposition,
                       model_version, evidence_sufficiency, lead_summary, audit_report,
                       llm_mode, execution_ms, created_at, updated_at
                FROM blue_investigations
                WHERE investigation_id = %s
                """,
                (investigation_id,),
            )
            r = cur.fetchone()
            if not r:
                return None

            primary_bank = r[4]
            participating = list(r[5] or [])
            if bank_scope.upper() not in ("CONSORTIUM", "ALL", "ADSL_ADMIN"):
                if bank_scope.upper() not in participating and not authorize_bank_access(bank_scope, primary_bank):
                    return None

            cur.execute(
                """
                SELECT evidence_id, agent_or_model, evidence_kind, description,
                       supporting_tx_ids, supporting_account_tokens, graph_relationships,
                       source_bank, provenance, confidence, created_at
                FROM blue_evidence_items
                WHERE investigation_id = %s
                ORDER BY id ASC
                """,
                (investigation_id,),
            )
            ev_rows = [
                {
                    "evidence_id": e[0],
                    "agent_or_model": e[1],
                    "evidence_kind": e[2],
                    "description": e[3],
                    "supporting_tx_ids": list(e[4] or []),
                    "supporting_account_tokens": list(e[5] or []),
                    "graph_relationships": list(e[6] or []),
                    "source_bank": e[7],
                    "provenance": dict(e[8] or {}),
                    "confidence": e[9],
                    "created_at": e[10].isoformat() if e[10] else None,
                }
                for e in cur.fetchall()
            ]

            cur.execute(
                """
                SELECT agent_name, iteration, structured_output, model_used, execution_ms, created_at
                FROM blue_agent_executions
                WHERE investigation_id = %s
                ORDER BY iteration ASC, id ASC
                """,
                (investigation_id,),
            )
            agent_rows = [
                {
                    "agent_name": a[0],
                    "iteration": int(a[1]),
                    "structured_output": dict(a[2] or {}),
                    "model_used": a[3],
                    "execution_ms": int(a[4] or 0),
                    "created_at": a[5].isoformat() if a[5] else None,
                }
                for a in cur.fetchall()
            ]

            cur.execute(
                """
                SELECT snapshot_id, node_count, edge_count, cross_bank_edge_count, graph_payload
                FROM graph_snapshots
                WHERE investigation_id = %s
                ORDER BY id DESC LIMIT 1
                """,
                (investigation_id,),
            )
            g_row = cur.fetchone()

            cur.execute(
                """
                SELECT review_id, analyst_id, human_decision, explanation,
                       corrected_interpretation, adjudication_status, conflicts_with_review_id, reviewed_at
                FROM human_reviews
                WHERE investigation_id = %s
                ORDER BY id DESC
                """,
                (investigation_id,),
            )
            reviews = [
                {
                    "review_id": rv[0],
                    "analyst_id": rv[1],
                    "human_decision": rv[2],
                    "explanation": rv[3],
                    "corrected_interpretation": rv[4],
                    "adjudication_status": rv[5],
                    "conflicts_with_review_id": rv[6],
                    "reviewed_at": rv[7].isoformat() if rv[7] else None,
                }
                for rv in cur.fetchall()
            ]

            # Expose raw account ref ONLY to owning bank; cross-bank/consortium gets token
            allow_raw = authorize_bank_access(bank_scope, primary_bank) and bank_scope.upper() == primary_bank.upper()

            return {
                "investigation_id": r[0],
                "transaction_id": r[1],
                "subject_token": r[2],
                "subject_account_ref": r[3] if allow_raw else r[2],
                "primary_bank": primary_bank,
                "participating_banks": participating,
                "status": r[6],
                "predicted_finding": r[7],
                "calibrated_probability": r[8],
                "uncertainty_score": r[9],
                "gnn_mule_probability": r[10],
                "gnn_classification": r[11],
                "rl_recommended_action": r[12],
                "recommended_disposition": r[13],
                "model_version": r[14],
                "evidence_sufficiency": r[15],
                "lead_summary": dict(r[16] or {}),
                "audit_report": dict(r[17] or {}),
                "llm_mode": r[18],
                "execution_ms": r[19],
                "created_at": r[20].isoformat() if r[20] else None,
                "updated_at": r[21].isoformat() if r[21] else None,
                "evidence_items": ev_rows,
                "agent_executions": agent_rows,
                "graph_snapshot": (
                    {
                        "snapshot_id": g_row[0],
                        "node_count": int(g_row[1]),
                        "edge_count": int(g_row[2]),
                        "cross_bank_edge_count": int(g_row[3]),
                        "graph_payload": dict(g_row[4] or {}),
                    }
                    if g_row
                    else None
                ),
                "reviews": reviews,
            }
    finally:
        conn.close()
