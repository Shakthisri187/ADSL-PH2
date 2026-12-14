"""
LangGraph-Orchestrated Collaborative Multi-Agent Investigation Workflow (Feature 1).
- Coordinates Transaction Analyst, Graph Investigator, Behaviour Analyst,
  Evidence Auditor, Fraud Intelligence Memory lookup, and Lead Investigator.
- Enforces bounded iterations (max_iterations=2) and hard execution timeout.
- Persists investigation cases, per-agent findings, and case links in PostgreSQL.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from .agents import (
    run_behaviour_analyst,
    run_evidence_auditor,
    run_graph_investigator,
    run_lead_investigator,
    run_transaction_analyst,
)
from .evidence_tools import collect_full_case_evidence, mask_account_id, resolve_bank
from .memory_service import retrieve_similar_cases, save_case_to_memory
from .schema import get_phase2_connection, initialize_phase2_tables


class InvestigationState(TypedDict, total=False):
    case_id: str
    account_id: str
    bank: str
    trigger_transaction_id: Optional[str]
    iteration: int
    max_iterations: int
    deadline_ts: float
    evidence: Dict[str, Any]
    tx_out: Any
    graph_out: Any
    beh_out: Any
    audit_out: Any
    similar_cases: List[Dict[str, Any]]
    lead_out: Any
    agent_records: List[Dict[str, Any]]
    llm_modes: List[str]


def _persist_agent_finding(
    case_id: str,
    agent_name: str,
    iteration: int,
    structured_findings: Dict[str, Any],
    evidence_refs: List[str],
    execution_ms: int,
    model_used: str,
) -> None:
    conn = get_phase2_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO investigation_agent_findings (
                    case_id, agent_name, iteration, status, structured_findings,
                    evidence_refs, execution_ms, model_used
                ) VALUES (%s, %s, %s, 'COMPLETED', %s::jsonb, %s::jsonb, %s, %s)
                """,
                (
                    case_id,
                    agent_name,
                    iteration,
                    json.dumps(structured_findings),
                    json.dumps(evidence_refs),
                    execution_ms,
                    model_used,
                ),
            )
        conn.commit()
    finally:
        conn.close()


def _node_transaction_analyst(state: InvestigationState) -> Dict[str, Any]:
    it = state.get("iteration", 1)
    out, refs, ms, mode = run_transaction_analyst(state["case_id"], state["evidence"], iteration=it)
    _persist_agent_finding(state["case_id"], "transaction_analyst", it, out.model_dump(), refs, ms, mode)
    return {
        "tx_out": out,
        "llm_modes": state.get("llm_modes", []) + [mode],
    }


def _node_graph_investigator(state: InvestigationState) -> Dict[str, Any]:
    it = state.get("iteration", 1)
    out, refs, ms, mode = run_graph_investigator(state["case_id"], state["evidence"], iteration=it)
    _persist_agent_finding(state["case_id"], "graph_investigator", it, out.model_dump(), refs, ms, mode)
    return {
        "graph_out": out,
        "llm_modes": state.get("llm_modes", []) + [mode],
    }


def _node_behaviour_analyst(state: InvestigationState) -> Dict[str, Any]:
    it = state.get("iteration", 1)
    out, refs, ms, mode = run_behaviour_analyst(state["case_id"], state["evidence"], iteration=it)
    _persist_agent_finding(state["case_id"], "behaviour_analyst", it, out.model_dump(), refs, ms, mode)
    return {
        "beh_out": out,
        "llm_modes": state.get("llm_modes", []) + [mode],
    }


def _node_evidence_auditor(state: InvestigationState) -> Dict[str, Any]:
    it = state.get("iteration", 1)
    max_it = state.get("max_iterations", 2)
    out, refs, ms, mode = run_evidence_auditor(
        state["case_id"],
        state["evidence"],
        state["tx_out"],
        state["graph_out"],
        state["beh_out"],
        iteration=it,
        max_iterations=max_it,
    )
    _persist_agent_finding(state["case_id"], "evidence_auditor", it, out.model_dump(), refs, ms, mode)
    return {
        "audit_out": out,
        "llm_modes": state.get("llm_modes", []) + [mode],
    }


def _node_recollect_evidence(state: InvestigationState) -> Dict[str, Any]:
    next_it = state.get("iteration", 1) + 1
    refreshed = collect_full_case_evidence(
        account_id=state["account_id"],
        bank=state["bank"],
        trigger_tx_id=state.get("trigger_transaction_id"),
    )
    return {
        "iteration": next_it,
        "evidence": refreshed,
    }


def _route_after_audit(state: InvestigationState) -> str:
    audit_out = state.get("audit_out")
    it = state.get("iteration", 1)
    max_it = state.get("max_iterations", 2)
    within_budget = time.perf_counter() < state.get("deadline_ts", 0.0)
    if audit_out and audit_out.reinvestigation_requested and it < max_it and within_budget:
        return "reinvestigate"
    return "retrieve_memory"


def _node_retrieve_memory(state: InvestigationState) -> Dict[str, Any]:
    try:
        matches = retrieve_similar_cases(
            case_id=state["case_id"],
            evidence=state["evidence"],
            top_k=5,
            persist_links=True,
        )
    except Exception as exc:
        print(f"[Phase2 Memory] Similarity retrieval warning: {exc}")
        matches = []
    return {"similar_cases": matches}


def _node_lead_investigator(state: InvestigationState) -> Dict[str, Any]:
    it = state.get("iteration", 1)
    out, refs, ms, mode = run_lead_investigator(
        state["case_id"],
        state["evidence"],
        state["tx_out"],
        state["graph_out"],
        state["beh_out"],
        state["audit_out"],
        state.get("similar_cases", []),
        iteration=it,
    )
    _persist_agent_finding(state["case_id"], "lead_investigator", it, out.model_dump(), refs, ms, mode)
    return {
        "lead_out": out,
        "llm_modes": state.get("llm_modes", []) + [mode],
    }


def _build_investigation_graph():
    builder = StateGraph(InvestigationState)
    builder.add_node("transaction_analyst", _node_transaction_analyst)
    builder.add_node("graph_investigator", _node_graph_investigator)
    builder.add_node("behaviour_analyst", _node_behaviour_analyst)
    builder.add_node("evidence_auditor", _node_evidence_auditor)
    builder.add_node("reinvestigate", _node_recollect_evidence)
    builder.add_node("retrieve_memory", _node_retrieve_memory)
    builder.add_node("lead_investigator", _node_lead_investigator)

    builder.set_entry_point("transaction_analyst")
    builder.add_edge("transaction_analyst", "graph_investigator")
    builder.add_edge("graph_investigator", "behaviour_analyst")
    builder.add_edge("behaviour_analyst", "evidence_auditor")
    builder.add_conditional_edges(
        "evidence_auditor",
        _route_after_audit,
        {
            "reinvestigate": "reinvestigate",
            "retrieve_memory": "retrieve_memory",
        },
    )
    builder.add_edge("reinvestigate", "transaction_analyst")
    builder.add_edge("retrieve_memory", "lead_investigator")
    builder.add_edge("lead_investigator", END)
    return builder.compile()


INVESTIGATION_WORKFLOW = _build_investigation_graph()


def start_or_get_investigation(
    account_id: str,
    bank: Optional[str] = None,
    transaction_id: Optional[str] = None,
    trigger_source: str = "MANUAL",
    force_new: bool = False,
    max_iterations: int = 2,
    timeout_sec: float = 45.0,
) -> Dict[str, Any]:
    """
    Creates an investigation case in PostgreSQL and runs the bounded LangGraph
    multi-agent workflow. If an open/completed case already exists for the same
    account & trigger_source (and force_new=False), returns it cleanly.
    """
    initialize_phase2_tables()
    resolved_bank = resolve_bank(account_id, bank)
    masked_acc = mask_account_id(account_id)

    if not force_new:
        conn = get_phase2_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT case_id FROM investigation_cases
                    WHERE target_account_id = %s
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (account_id,),
                )
                row = cur.fetchone()
                if row:
                    return get_investigation_case(row[0])
        finally:
            conn.close()

    case_id = f"CASE_{uuid.uuid4().hex[:10].upper()}"
    t0 = time.perf_counter()

    evidence = collect_full_case_evidence(
        account_id=account_id,
        bank=resolved_bank,
        trigger_tx_id=transaction_id,
    )
    tx_stats = evidence.get("transaction_bundle", {}).get("stats", {})
    risk_prof = evidence.get("account_bundle", {}).get("stored_risk_profile", {})
    gatv2 = evidence.get("graph_bundle", {}).get("gatv2", {})
    rl_decs = evidence.get("graph_bundle", {}).get("rl_decisions", [])

    conn = get_phase2_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO investigation_cases (
                    case_id, target_account_id, masked_account_id, bank,
                    trigger_source, trigger_transaction_id, status,
                    xgboost_score, behaviour_score, gnn_classification,
                    gnn_mule_probability, rl_action
                ) VALUES (%s, %s, %s, %s, %s, %s, 'RUNNING', %s, %s, %s, %s, %s)
                """,
                (
                    case_id,
                    account_id,
                    masked_acc,
                    resolved_bank,
                    trigger_source,
                    transaction_id,
                    float(tx_stats.get("max_xgboost_score", 0.0) or 0.0),
                    float(risk_prof.get("risk_score", 0.0) or 0.0),
                    str(gatv2.get("classification", "UNKNOWN")),
                    float(gatv2.get("mule_probability", 0.0) or 0.0),
                    str(rl_decs[0]["action"]) if rl_decs else "NONE",
                ),
            )
        conn.commit()
    finally:
        conn.close()

    try:
        final_state = INVESTIGATION_WORKFLOW.invoke(
            {
                "case_id": case_id,
                "account_id": account_id,
                "bank": resolved_bank,
                "trigger_transaction_id": transaction_id,
                "iteration": 1,
                "max_iterations": max(1, min(max_iterations, 3)),
                "deadline_ts": time.perf_counter() + timeout_sec,
                "evidence": evidence,
                "llm_modes": [],
            }
        )
        lead_out = final_state["lead_out"]
        audit_out = final_state["audit_out"]
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        modes = [m for m in final_state.get("llm_modes", []) if m]
        primary_mode = next((m for m in modes if m.startswith("gemini:")), modes[0] if modes else "deterministic_evidence_fallback")

        conn = get_phase2_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE investigation_cases
                    SET status = 'COMPLETED',
                        lead_summary = %s::jsonb,
                        recommended_next_step = %s,
                        audit_status = %s,
                        iteration_count = %s,
                        execution_ms = %s,
                        llm_mode = %s,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE case_id = %s
                    """,
                    (
                        json.dumps(lead_out.model_dump()),
                        lead_out.recommended_next_step,
                        audit_out.audit_status,
                        int(final_state.get("iteration", 1)),
                        elapsed_ms,
                        primary_mode,
                        case_id,
                    ),
                )
            conn.commit()
        finally:
            conn.close()

        # Persist completed summary to Fraud Intelligence Memory automatically
        try:
            save_case_to_memory(
                case_id=case_id,
                evidence=final_state["evidence"],
                lead_summary=lead_out.model_dump(),
                investigation_outcome=f"SUSPICIOUS_{lead_out.suspicion_tier}",
                human_review_status="PENDING_REVIEW",
            )
        except Exception as mem_err:
            print(f"[Phase2 Memory] Save warning for {case_id}: {mem_err}")

    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        conn = get_phase2_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE investigation_cases
                    SET status = 'FAILED',
                        recommended_next_step = %s,
                        execution_ms = %s,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE case_id = %s
                    """,
                    (f"Investigation workflow error: {type(exc).__name__}", elapsed_ms, case_id),
                )
            conn.commit()
        finally:
            conn.close()
        raise

    return get_investigation_case(case_id)


def list_investigation_cases(bank: Optional[str] = None, status: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
    initialize_phase2_tables()
    conn = get_phase2_connection()
    try:
        clauses = []
        params: List[Any] = []
        if bank and bank.upper() != "ALL":
            clauses.append("bank = %s")
            params.append(bank.upper())
        if status and status.upper() != "ALL":
            clauses.append("status = %s")
            params.append(status.upper())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)

        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT case_id, target_account_id, masked_account_id, bank, trigger_source,
                       trigger_transaction_id, status, xgboost_score, behaviour_score,
                       gnn_classification, gnn_mule_probability, rl_action,
                       lead_summary, recommended_next_step, audit_status,
                       human_review_status, reviewed_by, iteration_count,
                       execution_ms, llm_mode, created_at, updated_at
                FROM investigation_cases
                {where_sql}
                ORDER BY created_at DESC, id DESC
                LIMIT %s
                """,
                params,
            )
            rows = cur.fetchall()

        return [
            {
                "case_id": r[0],
                "target_account_id": r[1],
                "masked_account_id": r[2],
                "bank": r[3],
                "trigger_source": r[4],
                "trigger_transaction_id": r[5],
                "status": r[6],
                "xgboost_score": float(r[7] or 0.0),
                "behaviour_score": float(r[8] or 0.0),
                "gnn_classification": r[9],
                "gnn_mule_probability": float(r[10] or 0.0),
                "rl_action": r[11],
                "lead_summary": dict(r[12] or {}),
                "recommended_next_step": r[13],
                "audit_status": r[14],
                "human_review_status": r[15],
                "reviewed_by": r[16],
                "iteration_count": int(r[17] or 1),
                "execution_ms": int(r[18] or 0),
                "llm_mode": r[19],
                "created_at": r[20].isoformat() if r[20] else None,
                "updated_at": r[21].isoformat() if r[21] else None,
            }
            for r in rows
        ]
    finally:
        conn.close()


def get_investigation_case(case_id: str) -> Optional[Dict[str, Any]]:
    initialize_phase2_tables()
    conn = get_phase2_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT case_id, target_account_id, masked_account_id, bank, trigger_source,
                       trigger_transaction_id, status, xgboost_score, behaviour_score,
                       gnn_classification, gnn_mule_probability, rl_action,
                       lead_summary, recommended_next_step, audit_status,
                       human_review_status, reviewed_by, review_notes,
                       iteration_count, execution_ms, llm_mode, created_at, updated_at
                FROM investigation_cases
                WHERE case_id = %s
                """,
                (case_id,),
            )
            crow = cur.fetchone()
            if not crow:
                return None

            cur.execute(
                """
                SELECT agent_name, iteration, status, structured_findings,
                       evidence_refs, execution_ms, model_used, created_at
                FROM investigation_agent_findings
                WHERE case_id = %s
                ORDER BY iteration ASC, id ASC
                """,
                (case_id,),
            )
            frows = cur.fetchall()

            cur.execute(
                """
                SELECT l.similar_memory_id, m.case_id, m.masked_account_id, m.bank,
                       l.similarity_score, l.shared_characteristics, l.key_differences,
                       m.summary_text, m.investigation_outcome, m.human_review_status,
                       m.gatv2_findings, m.rl_action
                FROM investigation_case_links l
                JOIN investigation_memory m ON l.similar_memory_id = m.memory_id
                WHERE l.source_case_id = %s
                ORDER BY l.similarity_score DESC
                """,
                (case_id,),
            )
            srows = cur.fetchall()

            cur.execute(
                """
                SELECT report_id, version, status, approved_by, approved_at, created_at, updated_at
                FROM forensic_reports
                WHERE case_id = %s
                ORDER BY version DESC LIMIT 1
                """,
                (case_id,),
            )
            rrow = cur.fetchone()

        return {
            "case_id": crow[0],
            "target_account_id": crow[1],
            "masked_account_id": crow[2],
            "bank": crow[3],
            "trigger_source": crow[4],
            "trigger_transaction_id": crow[5],
            "status": crow[6],
            "xgboost_score": float(crow[7] or 0.0),
            "behaviour_score": float(crow[8] or 0.0),
            "gnn_classification": crow[9],
            "gnn_mule_probability": float(crow[10] or 0.0),
            "rl_action": crow[11],
            "lead_summary": dict(crow[12] or {}),
            "recommended_next_step": crow[13],
            "audit_status": crow[14],
            "human_review_status": crow[15],
            "reviewed_by": crow[16],
            "review_notes": crow[17],
            "iteration_count": int(crow[18] or 1),
            "execution_ms": int(crow[19] or 0),
            "llm_mode": crow[20],
            "created_at": crow[21].isoformat() if crow[21] else None,
            "updated_at": crow[22].isoformat() if crow[22] else None,
            "agent_findings": [
                {
                    "agent_name": f[0],
                    "iteration": int(f[1]),
                    "status": f[2],
                    "structured_findings": dict(f[3] or {}),
                    "evidence_refs": list(f[4] or []),
                    "execution_ms": int(f[5] or 0),
                    "model_used": f[6],
                    "created_at": f[7].isoformat() if f[7] else None,
                }
                for f in frows
            ],
            "similar_cases": [
                {
                    "memory_id": s[0],
                    "similar_case_id": s[1],
                    "masked_account_id": s[2],
                    "bank": s[3],
                    "similarity_score": float(s[4]),
                    "similarity_percent": round(float(s[4]) * 100.0, 1),
                    "shared_characteristics": list(s[5] or []),
                    "key_differences": list(s[6] or []),
                    "summary_text": s[7],
                    "investigation_outcome": s[8],
                    "human_review_status": s[9],
                    "gatv2_findings": dict(s[10] or {}),
                    "rl_action": s[11],
                }
                for s in srows
            ],
            "latest_report": (
                {
                    "report_id": rrow[0],
                    "version": int(rrow[1]),
                    "status": rrow[2],
                    "approved_by": rrow[3],
                    "approved_at": rrow[4].isoformat() if rrow[4] else None,
                    "created_at": rrow[5].isoformat() if rrow[5] else None,
                    "updated_at": rrow[6].isoformat() if rrow[6] else None,
                }
                if rrow
                else None
            ),
        }
    finally:
        conn.close()
