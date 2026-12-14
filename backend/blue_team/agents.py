"""
7-Agent Collaborative LangGraph Investigation System for Blue Team (Part 8).
Roles:
1. TransactionIntelligenceAgent
2. AccountBehaviourAgent
3. CrossBankIntelligenceAgent
4. GraphIntelligenceAgent
5. MuleDetectionAgent
6. InvestigationLeadAgent
7. EvidenceAuditorAgent

All agents exchange structured Pydantic/JSON outputs grounded strictly in
retrieved evidence. Gemini API provides evidence-grounded narratives with
deterministic non-LLM fallback when offline or unconfigured.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from adapters.bank_adapters import BaseBankAdapter
from adapters.registry import get_adapter
from adapters.tokenization import tokenize_account_id
from investigations.evidence_tools import fetch_behaviour_history, fetch_transaction_evidence
from investigations.llm_client import GLOBAL_GEMINI_CLIENT
from investigations.memory_service import retrieve_similar_cases, save_case_to_memory
from phase2.schema import get_central_pg_connection, initialize_master_phase2_tables

from .graph_manager import GLOBAL_DYNAMIC_GRAPH
from .ml_models import extract_learned_feature_vector, predict_calibrated_suspicion
from .rl_agent import GLOBAL_BLUE_RL_AGENT


class AgentNarrative(BaseModel):
    summary: str
    key_points: List[str] = Field(default_factory=list)
    evidence_citations: List[str] = Field(default_factory=list)


class BlueInvestigationState(TypedDict, total=False):
    investigation_id: str
    transaction_id: str
    canonical_tx: Dict[str, Any]
    subject_token: str
    subject_account_ref: str
    primary_bank: str
    tx_intel: Dict[str, Any]
    account_behav: Dict[str, Any]
    cross_bank_intel: Dict[str, Any]
    graph_intel: Dict[str, Any]
    mule_detection: Dict[str, Any]
    rl_plan: Dict[str, Any]
    similar_cases: List[Dict[str, Any]]
    lead_summary: Dict[str, Any]
    evidence_audit: Dict[str, Any]
    evidence_items: List[Dict[str, Any]]
    llm_modes: List[str]


def _save_agent_execution(
    investigation_id: str,
    agent_name: str,
    output: Dict[str, Any],
    model_used: str,
    ms: int,
    iteration: int = 1,
) -> None:
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO blue_agent_executions (
                    investigation_id, agent_name, iteration, structured_output, model_used, execution_ms
                ) VALUES (%s, %s, %s, %s::jsonb, %s, %s)
                """,
                (investigation_id, agent_name, iteration, json.dumps(output), model_used, ms),
            )
        conn.commit()
    finally:
        conn.close()


def _save_evidence_items(investigation_id: str, items: List[Dict[str, Any]]) -> None:
    if not items:
        return
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            for item in items:
                ev_id = item.get("evidence_id") or f"EV_{uuid.uuid4().hex[:10].upper()}"
                cur.execute(
                    """
                    INSERT INTO blue_evidence_items (
                        evidence_id, investigation_id, agent_or_model, evidence_kind,
                        description, supporting_tx_ids, supporting_account_tokens,
                        graph_relationships, source_bank, provenance, confidence
                    ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s::jsonb, %s)
                    ON CONFLICT (evidence_id) DO NOTHING
                    """,
                    (
                        ev_id,
                        investigation_id,
                        item["agent_or_model"],
                        item["evidence_kind"],
                        item["description"],
                        json.dumps(item.get("supporting_tx_ids", [])),
                        json.dumps(item.get("supporting_account_tokens", [])),
                        json.dumps(item.get("graph_relationships", [])),
                        item.get("source_bank", "CONSORTIUM"),
                        json.dumps(item.get("provenance", {})),
                        item.get("confidence"),
                    ),
                )
        conn.commit()
    finally:
        conn.close()


def _node_tx_intel(state: BlueInvestigationState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    can = state["canonical_tx"]
    bank = state["primary_bank"]
    acc_ref = state["subject_account_ref"]
    tx_id = state["transaction_id"]

    # Retrieve bank-local tx history & canonical history
    try:
        tx_bundle = fetch_transaction_evidence(acc_ref, bank, trigger_tx_id=tx_id, limit=25)
    except Exception:
        tx_bundle = {"transactions": [], "stats": {}, "xgboost_assessments": [], "risk_assessments": []}

    # Also query canonical_transactions for recent tokenized tx involving subject_token
    conn = get_central_pg_connection()
    can_history: List[Dict[str, Any]] = []
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT transaction_id, sender_token, receiver_token, source_bank,
                       destination_bank, amount, channel, tx_timestamp, data_quality_status
                FROM canonical_transactions
                WHERE sender_token = %s OR receiver_token = %s
                ORDER BY tx_timestamp DESC LIMIT 25
                """,
                (state["subject_token"], state["subject_token"]),
            )
            for r in cur.fetchall():
                can_history.append({
                    "transaction_id": r[0],
                    "sender_token": r[1],
                    "receiver_token": r[2],
                    "source_bank": r[3],
                    "destination_bank": r[4],
                    "amount": int(r[5]),
                    "channel": r[6],
                    "tx_timestamp": r[7].isoformat() if r[7] else None,
                    "quality": r[8],
                })
    finally:
        conn.close()

    observed_tx_ids = list(dict.fromkeys([tx_id] + [t["transaction_id"] for t in can_history[:8]] + [t["transaction_id"] for t in tx_bundle.get("transactions", [])[:8]]))
    score_meta = can.get("original_score_metadata", {})

    def _fb() -> AgentNarrative:
        return AgentNarrative(
            summary=(
                f"Transaction {tx_id} ({can['source_bank']}->{can['destination_bank']}, INR {can['amount']:,}, "
                f"channel {can['channel']}) examined alongside {len(can_history)} canonical & "
                f"{len(tx_bundle.get('transactions', []))} ledger records."
            ),
            key_points=[
                f"Source bank score metadata preserved (not averaged): {score_meta.get('source_bank')}={score_meta.get('original_score')} [{score_meta.get('score_range')}].",
                f"24h/recent canonical count for {state['subject_token']}: {len(can_history)}.",
            ],
            evidence_citations=observed_tx_ids[:6],
        )

    narr, mode = GLOBAL_GEMINI_CLIENT.generate_structured(
        "Summarize ONLY observed transaction sequence facts for this tokenized account. Never declare fraud or invent tx IDs.",
        json.dumps({"canonical_tx": {"tx_id": tx_id, "amount": can["amount"], "channel": can["channel"], "banks": [can["source_bank"], can["destination_bank"]], "score_meta": score_meta}, "canonical_history_count": len(can_history), "ledger_stats": tx_bundle.get("stats", {})}),
        AgentNarrative,
        _fb,
    )
    out = {
        "narrative": narr.model_dump(),
        "canonical_history": can_history,
        "ledger_stats": tx_bundle.get("stats", {}),
        "observed_tx_ids": observed_tx_ids,
        "original_score_metadata": score_meta,
    }
    ev_items = [
        {
            "agent_or_model": "TransactionIntelligenceAgent",
            "evidence_kind": "OBSERVED_FACT",
            "description": narr.summary,
            "supporting_tx_ids": observed_tx_ids[:8],
            "supporting_account_tokens": [can["sender_token"], can["receiver_token"]],
            "source_bank": bank,
            "provenance": {"adapter": can.get("adapter_provenance", {}), "original_score_metadata": score_meta},
            "confidence": 0.90,
        }
    ]
    ms = int((time.perf_counter() - t0) * 1000)
    _save_agent_execution(state["investigation_id"], "TransactionIntelligenceAgent", out, mode, ms)
    return {"tx_intel": out, "evidence_items": state.get("evidence_items", []) + ev_items, "llm_modes": state.get("llm_modes", []) + [mode]}


def _node_account_behav(state: BlueInvestigationState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    bank = state["primary_bank"]
    acc_ref = state["subject_account_ref"]
    try:
        bh = fetch_behaviour_history(acc_ref, bank, limit=20)
    except Exception:
        bh = {"history_days": [], "aggregates": {"days_recorded": 0}}
    agg = bh.get("aggregates", {})

    # Retrieve similar historical cases from Fraud Intelligence Memory
    try:
        mock_ev = {
            "target_account_id": acc_ref,
            "masked_account_id": state["subject_token"],
            "bank": bank,
            "account_bundle": {"account": {}, "stored_risk_profile": {"risk_score": 0.0}},
            "transaction_bundle": {"stats": state.get("tx_intel", {}).get("ledger_stats", {})},
            "behaviour_bundle": bh,
            "graph_bundle": {"gatv2": {}, "in_degree": 0, "out_degree": 0, "provenance": {}},
        }
        sim_cases = retrieve_similar_cases(case_id=None, evidence=mock_ev, top_k=4, persist_links=False)
    except Exception:
        sim_cases = []

    out = {
        "days_recorded": agg.get("days_recorded", 0),
        "aggregates": agg,
        "similar_cases_count": len(sim_cases),
        "summary": f"Observed {agg.get('days_recorded', 0)} historical behaviour days; short_dwell={agg.get('total_short_dwell', 0)}, splits={agg.get('total_amount_splits', 0)}.",
    }
    ev = [{
        "agent_or_model": "AccountBehaviourAgent",
        "evidence_kind": "OBSERVED_FACT" if agg.get("days_recorded", 0) > 0 else "MISSING_EVIDENCE",
        "description": out["summary"] if agg.get("days_recorded", 0) > 0 else "No prior bank behaviour_history rows for synthetic/new account.",
        "supporting_account_tokens": [state["subject_token"]],
        "source_bank": bank,
        "provenance": {"table": f"{bank.lower()}_db.behaviour_history"},
        "confidence": 0.85 if agg.get("days_recorded", 0) > 0 else 0.30,
    }]
    ms = int((time.perf_counter() - t0) * 1000)
    _save_agent_execution(state["investigation_id"], "AccountBehaviourAgent", out, "behaviour_history_query", ms)
    return {"account_behav": out, "similar_cases": sim_cases, "evidence_items": state.get("evidence_items", []) + ev}


def _node_cross_bank(state: BlueInvestigationState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    can = state["canonical_tx"]
    tok = state["subject_token"]
    sub_ctx = GLOBAL_DYNAMIC_GRAPH.extract_subgraph_context(tok, depth=2)
    banks = sub_ctx.get("unique_banks") or sorted({can["source_bank"], can["destination_bank"]})
    out = {
        "participating_banks": banks,
        "is_cross_bank_tx": can["source_bank"] != can["destination_bank"],
        "cross_bank_edge_count": sub_ctx.get("cross_bank_edge_count", 0),
        "cross_bank_paths": sub_ctx.get("cross_bank_paths", []),
        "tokenized_identities_preserved": True,
        "summary": f"Cross-bank tokenized trace across {banks}: {sub_ctx.get('cross_bank_edge_count', 0)} cross-bank edges.",
    }
    ev = [{
        "agent_or_model": "CrossBankIntelligenceAgent",
        "evidence_kind": "OBSERVED_FACT",
        "description": out["summary"],
        "supporting_account_tokens": [can["sender_token"], can["receiver_token"]],
        "graph_relationships": sub_ctx.get("cross_bank_paths", [])[:8],
        "source_bank": "CONSORTIUM",
        "provenance": {"hmac_tokenized": True, "banks": banks},
        "confidence": 0.92,
    }]
    ms = int((time.perf_counter() - t0) * 1000)
    _save_agent_execution(state["investigation_id"], "CrossBankIntelligenceAgent", out, "cross_bank_token_graph", ms)
    return {"cross_bank_intel": out, "evidence_items": state.get("evidence_items", []) + ev}


def _node_graph_intel(state: BlueInvestigationState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    can = state["canonical_tx"]
    s_ctx = GLOBAL_DYNAMIC_GRAPH.extract_subgraph_context(can["sender_token"], depth=2)
    r_ctx = GLOBAL_DYNAMIC_GRAPH.extract_subgraph_context(can["receiver_token"], depth=2)

    # Persist graph snapshot
    snap_id = f"SNAP_{uuid.uuid4().hex[:10].upper()}"
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO graph_snapshots (
                    snapshot_id, investigation_id, node_count, edge_count, cross_bank_edge_count, graph_payload
                ) VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                """,
                (snap_id, state["investigation_id"], s_ctx["node_count"], s_ctx["edge_count"], s_ctx["cross_bank_edge_count"], json.dumps(s_ctx)),
            )
        conn.commit()
    finally:
        conn.close()

    out = {
        "snapshot_id": snap_id,
        "sender_subgraph": s_ctx,
        "receiver_subgraph": r_ctx,
        "summary": f"Graph Intelligence analyzed {s_ctx['node_count']} nodes, {s_ctx['edge_count']} edges (cycle={s_ctx['cycle_detected']}, pass_through={s_ctx['pass_through_ratio']}).",
    }
    ev = [{
        "agent_or_model": "GraphIntelligenceAgent",
        "evidence_kind": "OBSERVED_FACT",
        "description": out["summary"],
        "supporting_account_tokens": s_ctx.get("connected_tokens", [])[:8],
        "graph_relationships": s_ctx.get("cross_bank_paths", [])[:6],
        "source_bank": state["primary_bank"],
        "provenance": {"snapshot_id": snap_id},
        "confidence": 0.90,
    }]
    ms = int((time.perf_counter() - t0) * 1000)
    _save_agent_execution(state["investigation_id"], "GraphIntelligenceAgent", out, "networkx_dynamic_graph", ms)
    return {"graph_intel": out, "evidence_items": state.get("evidence_items", []) + ev}


def _node_mule_detection(state: BlueInvestigationState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    can = state["canonical_tx"]
    s_ctx = state["graph_intel"]["sender_subgraph"]
    r_ctx = state["graph_intel"]["receiver_subgraph"]

    # Fetch recent canonical edges for GATv2 evaluation
    conn = get_central_pg_connection()
    recent_can: List[Dict[str, Any]] = []
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT transaction_id, sender_account_ref, receiver_account_ref,
                       source_bank, destination_bank, amount, tx_timestamp, channel, tx_status
                FROM canonical_transactions
                ORDER BY id DESC LIMIT 120
                """
            )
            for r in cur.fetchall():
                recent_can.append({
                    "transaction_id": r[0],
                    "sender_account_ref": r[1],
                    "receiver_account_ref": r[2],
                    "source_bank": r[3],
                    "destination_bank": r[4],
                    "amount": r[5],
                    "tx_timestamp": r[6],
                    "channel": r[7],
                    "tx_status": r[8],
                })
    finally:
        conn.close()

    gatv2_out = GLOBAL_DYNAMIC_GRAPH.run_gatv2_on_account(state["subject_account_ref"], state["primary_bank"], recent_can)
    gnn_prob = gatv2_out.get("mule_probability")

    feat_vec = extract_learned_feature_vector(
        amount=int(can["amount"]),
        is_cross_bank=(can["source_bank"] != can["destination_bank"]),
        recipient_is_new=bool(can.get("recipient_is_new", False)),
        sender_graph_ctx=s_ctx,
        receiver_graph_ctx=r_ctx,
        sender_tx_24h=len(state.get("tx_intel", {}).get("canonical_history", [])),
        gnn_mule_prob=gnn_prob,
    )
    ml_pred = predict_calibrated_suspicion(
        feat_vec,
        evidence_count=len(state.get("evidence_items", [])) + len(state.get("tx_intel", {}).get("canonical_history", [])),
    )

    out = {
        "gatv2": gatv2_out,
        "calibrated_ml": ml_pred,
        "summary": (
            f"Calibrated ML probability={ml_pred['calibrated_probability']:.3f} "
            f"(uncertainty={ml_pred['uncertainty_score']:.3f}, finding={ml_pred['predicted_finding']}, "
            f"model={ml_pred['model_version']}); GATv2={gatv2_out.get('classification', 'UNKNOWN')}."
        ),
    }
    ev = [{
        "agent_or_model": "MuleDetectionAgent",
        "evidence_kind": "MODEL_PREDICTION",
        "description": out["summary"],
        "supporting_tx_ids": [state["transaction_id"]],
        "supporting_account_tokens": [state["subject_token"]],
        "source_bank": state["primary_bank"],
        "provenance": {"ml_version": ml_pred["model_version"], "gatv2_loaded": gatv2_out.get("model_loaded", False)},
        "confidence": round(1.0 - ml_pred["uncertainty_score"], 4),
    }]
    ms = int((time.perf_counter() - t0) * 1000)
    _save_agent_execution(state["investigation_id"], "MuleDetectionAgent", out, ml_pred["model_version"], ms)
    return {"mule_detection": out, "evidence_items": state.get("evidence_items", []) + ev}


def _node_lead_and_rl(state: BlueInvestigationState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ml = state["mule_detection"]["calibrated_ml"]
    s_ctx = state["graph_intel"]["sender_subgraph"]
    ev_items = state.get("evidence_items", [])

    rl_plan = GLOBAL_BLUE_RL_AGENT.run_investigation_episode(
        investigation_id=state["investigation_id"],
        evidence_flags={
            "connected_count": len(s_ctx.get("connected_tokens", [])),
            "tx_count": len(state.get("tx_intel", {}).get("canonical_history", [])),
            "has_cross_bank": state["cross_bank_intel"]["is_cross_bank_tx"],
            "has_similar_cases": len(state.get("similar_cases", [])) > 0,
        },
        uncertainty=ml["uncertainty_score"],
        persist=True,
    )

    prob = ml["calibrated_probability"]
    unc = ml["uncertainty_score"]
    if unc >= 0.65:
        disposition = "REQUEST_FURTHER_EVIDENCE"
    elif prob >= 0.72:
        disposition = "ESCALATE_FOR_INVESTIGATION"
    elif prob <= 0.28:
        disposition = "MARK_AS_LIKELY_GENUINE"
    else:
        disposition = "SEND_FOR_ANALYST_REVIEW"

    def _fb_lead() -> AgentNarrative:
        return AgentNarrative(
            summary=(
                f"Lead Investigator synthesis for {state['subject_token']}: calibrated probability={prob:.3f}, "
                f"uncertainty={unc:.3f}, finding={ml['predicted_finding']}. "
                f"RL path={rl_plan['path_actions']}. Recommended disposition: {disposition} (human review required)."
            ),
            key_points=[
                f"Calibrated probability: {prob:.3f} (uncertainty {unc:.3f}).",
                f"Cross-bank context: {state['cross_bank_intel']['summary']}",
                f"RL policy selected {rl_plan['recommended_action']} (reward {rl_plan['total_reward']}).",
            ],
            evidence_citations=[state["transaction_id"]],
        )

    narr, mode = GLOBAL_GEMINI_CLIENT.generate_structured(
        "You are Investigation Lead Agent. Summarize specialist evidence neutrally, preserve uncertainty, and never state confirmed fraud.",
        json.dumps({"ml": ml, "cross_bank": state["cross_bank_intel"]["summary"], "rl_actions": rl_plan["path_actions"], "disposition": disposition}),
        AgentNarrative,
        _fb_lead,
    )

    lead_summary = {
        "narrative": narr.model_dump(),
        "recommended_disposition": disposition,
        "confirmed_fraud": False,
        "rl_plan": rl_plan,
        "evidence_sufficiency": round(min(1.0, len(ev_items) / 6.0), 3),
    }
    ms = int((time.perf_counter() - t0) * 1000)
    _save_agent_execution(state["investigation_id"], "InvestigationLeadAgent", lead_summary, mode, ms)
    return {"rl_plan": rl_plan, "lead_summary": lead_summary, "llm_modes": state.get("llm_modes", []) + [mode]}


def _node_evidence_auditor(state: BlueInvestigationState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ev_items = state.get("evidence_items", [])
    observed_facts = [e["description"] for e in ev_items if e["evidence_kind"] == "OBSERVED_FACT"]
    model_preds = [e["description"] for e in ev_items if e["evidence_kind"] == "MODEL_PREDICTION"]
    missing = [e["description"] for e in ev_items if e["evidence_kind"] == "MISSING_EVIDENCE"]
    contradictory: List[str] = []

    ml = state["mule_detection"]["calibrated_ml"]
    gnn_cls = state["mule_detection"]["gatv2"].get("classification", "UNKNOWN")
    if ml["calibrated_probability"] >= 0.70 and gnn_cls == "NORMAL":
        contradictory.append("Tabular calibrated probability is elevated while GATv2 node classification is NORMAL.")
    if ml["uncertainty_score"] >= 0.65:
        missing.append("High predictive uncertainty due to sparse history or borderline signals.")

    audit_report = {
        "audit_status": "CONFLICTS_FOUND" if contradictory else ("GAPS_IDENTIFIED" if missing else "VERIFIED"),
        "observed_facts_count": len(observed_facts),
        "model_predictions_count": len(model_preds),
        "missing_evidence": missing,
        "contradictory_evidence": contradictory,
        "facts_vs_predictions_separated": True,
    }
    if contradictory:
        _save_evidence_items(state["investigation_id"], [{
            "agent_or_model": "EvidenceAuditorAgent",
            "evidence_kind": "CONTRADICTORY_EVIDENCE",
            "description": "; ".join(contradictory),
            "source_bank": state["primary_bank"],
            "confidence": 0.95,
        }])

    ms = int((time.perf_counter() - t0) * 1000)
    _save_agent_execution(state["investigation_id"], "EvidenceAuditorAgent", audit_report, "deterministic_auditor", ms)
    _save_evidence_items(state["investigation_id"], ev_items)
    return {"evidence_audit": audit_report}


def _build_blue_team_graph():
    g = StateGraph(BlueInvestigationState)
    g.add_node("tx_intel", _node_tx_intel)
    g.add_node("account_behav", _node_account_behav)
    g.add_node("cross_bank", _node_cross_bank)
    g.add_node("graph_intel", _node_graph_intel)
    g.add_node("mule_detection", _node_mule_detection)
    g.add_node("lead_and_rl", _node_lead_and_rl)
    g.add_node("evidence_auditor", _node_evidence_auditor)

    g.set_entry_point("tx_intel")
    g.add_edge("tx_intel", "account_behav")
    g.add_edge("account_behav", "cross_bank")
    g.add_edge("cross_bank", "graph_intel")
    g.add_edge("graph_intel", "mule_detection")
    g.add_edge("mule_detection", "lead_and_rl")
    g.add_edge("lead_and_rl", "evidence_auditor")
    g.add_edge("evidence_auditor", END)
    return g.compile()


BLUE_TEAM_GRAPH = _build_blue_team_graph()
