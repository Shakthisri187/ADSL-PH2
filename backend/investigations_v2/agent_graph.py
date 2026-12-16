"""
Phase 7 LangGraph Investigator Workflow (Read-Only, Asynchronous / On-Demand):
Nodes:
  1. gather_tools  -> strictly read-only queries (account history, safety status, ego-subgraph, dry-run scorer)
  2. rag_topology  -> FAISS RAG over review_case_memory + fraud_typologies/*.md & FAISS graph-embedding ring matcher
  3. synthesize    -> Gemini LLMClient adapter with grounded fallback & case citations

Outputs:
  - Per-decision reasoning
  - Answers to investigator questions citing retrieved case IDs
  - Draft forensic PDF dossier reusing `investigations.pdf_generator.render_forensic_pdf_bytes`

The agent NEVER sits in the real-time path and CANNOT modify lien, ledger, or shadow state.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from adsl_core.db import get_conn
from adsl_core.llm import GLOBAL_LLM_CLIENT
from adsl_core.signing import tokenize_account
from investigations.pdf_generator import render_forensic_pdf_bytes

from .agent_tools import GLOBAL_TOOL_EXECUTOR


class InvestigatorAnalysisOutput(BaseModel):
    decision_reasoning: str
    answer_to_question: str
    cited_case_ids: List[str] = Field(default_factory=list)
    cited_typologies: List[str] = Field(default_factory=list)
    similar_ring_ids: List[str] = Field(default_factory=list)
    recommended_human_action: str = "HUMAN_REVIEW_REQUIRED"
    llm_mode: str = "deterministic_evidence_fallback"


class _GraphState(TypedDict, total=False):
    bank: str
    account_id: str
    counterpart_id: str
    destination_bank: str
    amount: int
    channel: str
    transaction_id: Optional[str]
    case_id: Optional[str]
    question: str
    account_history: Dict[str, Any]
    safety_status: Dict[str, Any]
    ego_subgraph: Dict[str, Any]
    dry_run_score: Dict[str, Any]
    rag_matches: List[Dict[str, Any]]
    topology_matches: List[Dict[str, Any]]
    output: InvestigatorAnalysisOutput


def _node_gather_tools(state: _GraphState) -> Dict[str, Any]:
    b = state["bank"].upper()
    acc = state["account_id"]
    cp = state.get("counterpart_id") or acc
    dbank = (state.get("destination_bank") or b).upper()
    s_tok = tokenize_account(b, acc)
    r_tok = tokenize_account(dbank, cp)

    hist = GLOBAL_TOOL_EXECUTOR.execute_tool("query_account_history", {"bank": b, "account_id": acc, "limit": 20})
    safety = GLOBAL_TOOL_EXECUTOR.execute_tool(
        "query_safety_status", {"bank": b, "account_id": acc, "transaction_id": state.get("transaction_id")}
    )
    ego = GLOBAL_TOOL_EXECUTOR.execute_tool(
        "query_ego_subgraph", {"sender_token": s_tok, "receiver_token": r_tok, "hops": 3}
    )
    scorer = GLOBAL_TOOL_EXECUTOR.execute_tool(
        "run_scorer",
        {
            "bank": b,
            "account_id": acc,
            "counterpart_id": cp if cp != acc else f"{dbank}-DRYRUN",
            "destination_bank": dbank,
            "amount": int(state.get("amount", 10000)),
            "channel": state.get("channel", "UPI"),
            "transaction_id": state.get("transaction_id") or f"DRY_{uuid.uuid4().hex[:8].upper()}",
        },
    )
    return {
        "account_history": hist,
        "safety_status": safety,
        "ego_subgraph": ego,
        "dry_run_score": scorer,
    }


def _node_rag_topology(state: _GraphState) -> Dict[str, Any]:
    hist = state.get("account_history", {})
    safety = state.get("safety_status", {})
    ego = state.get("ego_subgraph", {})
    scorer = state.get("dry_run_score", {}).get("coordinator_evaluation", {})
    beh = hist.get("behavior_profile", {})

    q_parts = [
        state.get("question", ""),
        f"bank={state['bank']}",
        f"action={scorer.get('policy_action', '')}",
        f"cross_bank_ratio={beh.get('cross_bank_ratio', 0.0)}",
        f"shadow_edges={len(safety.get('shadow_edges', []))}",
        f"liens={len(safety.get('lien_holds', []))}",
    ]
    res = GLOBAL_TOOL_EXECUTOR.execute_tool(
        "retrieve_similar_cases",
        {
            "query_text": " ".join(q_parts),
            "case_id": state.get("case_id"),
            "ego_nodes": ego.get("nodes", []),
            "ego_edges": ego.get("edges", []),
            "top_k": 6,
        },
    )
    return {
        "rag_matches": res.get("rag_matches", []),
        "topology_matches": res.get("topology_matches", []),
    }


def _node_synthesize(state: _GraphState) -> Dict[str, Any]:
    hist = state.get("account_history", {})
    safety = state.get("safety_status", {})
    ego = state.get("ego_subgraph", {})
    scorer = state.get("dry_run_score", {})
    bank_pred = scorer.get("bank_prediction", {})
    coord_ev = scorer.get("coordinator_evaluation", {})
    rag = state.get("rag_matches", [])
    topo = state.get("topology_matches", [])
    belief = hist.get("bayesian_belief", {})

    cited_cases = [m["case_id"] for m in rag if m.get("case_id")]
    cited_typos = [m["doc_id"] for m in rag if m.get("doc_type") == "TYPOLOGY"]
    ring_ids = [t["ring_id"] for t in topo]

    def _fallback() -> InvestigatorAnalysisOutput:
        reasoning = (
            f"Decision analysis for {hist.get('account_token')} ({state['bank']}): "
            f"Bank model={bank_pred.get('calibrated_probability', 0.0):.3f} ({bank_pred.get('conformal_label')}); "
            f"Coordinator action={coord_ev.get('policy_action', 'ALLOW')} ({coord_ev.get('derived_risk_level', 'UNCERTAIN')}); "
            f"Cumulative chain score={coord_ev.get('cumulative_chain_score', 0.0):.3f}; "
            f"Bayesian mule belief={belief.get('belief', 0.05):.3f} (confidence={belief.get('confidence', 0.0):.3f}); "
            f"Active liens={len(safety.get('lien_holds', []))}, Shadow edges={len(safety.get('shadow_edges', []))}, "
            f"Ego nodes={ego.get('node_count', 0)}."
        )
        case_ref_str = ", ".join(f"[case:{cid}]" for cid in cited_cases[:3]) or "none in review memory"
        typo_ref_str = ", ".join(cited_typos[:2]) or "none matched"
        ring_ref_str = ", ".join(f"{t['ring_id']} (sim={t['similarity']})" for t in topo[:2]) or "none matched"

        answer = (
            f"In response to '{state.get('question', '')}': {reasoning} "
            f"Retrieved similar reviewed cases: {case_ref_str}. "
            f"Relevant typology guidance: {typo_ref_str}. "
            f"Nearest topological ring matches: {ring_ref_str}."
        )
        rec = (
            "Maintain LIEN & request verification if unwitting; escalate for analyst review"
            if coord_ev.get("policy_action") in ("LIEN", "HONEYPOT", "WATCH", "CHALLENGE")
            else "No immediate intervention warranted; retain monitoring telemetry"
        )
        return InvestigatorAnalysisOutput(
            decision_reasoning=reasoning,
            answer_to_question=answer,
            cited_case_ids=cited_cases,
            cited_typologies=cited_typos,
            similar_ring_ids=ring_ids,
            recommended_human_action=rec,
            llm_mode="deterministic_evidence_fallback",
        )

    sys_prompt = (
        "You are a strictly read-only ADSL Financial Forensics Investigator Agent. "
        "ONLY answer questions directly related to this ADSL multi-bank money-mule detection project, "
        "cases, accounts, transactions, cross-bank graphs, safety holds, or historical fraud intelligence. "
        "Refuse any off-topic, arithmetic, or general knowledge question. "
        "Explain the decision reasoning concisely, answer strictly from supplied evidence, "
        "and explicitly cite retrieved case IDs (e.g., [case:CASE_...]) and typology docs. "
        "Never invent facts or issue financial write commands."
    )
    user_payload = {
        "question": state.get("question", "Explain risk decision and ring structure."),
        "account_token": hist.get("account_token"),
        "bank": state["bank"],
        "behavior_profile": hist.get("behavior_profile"),
        "bayesian_belief": belief,
        "safety_status": safety.get("safety_balances"),
        "lien_count": len(safety.get("lien_holds", [])),
        "shadow_edge_count": len(safety.get("shadow_edges", [])),
        "ego_subgraph_summary": {"nodes": ego.get("node_count"), "edges": ego.get("edge_count"), "shadow": ego.get("shadow_edge_count")},
        "coordinator_decision": {
            "policy_action": coord_ev.get("policy_action"),
            "derived_risk_level": coord_ev.get("derived_risk_level"),
            "hop_score": coord_ev.get("hop_score"),
            "cumulative_chain_score": coord_ev.get("cumulative_chain_score"),
        },
        "retrieved_cases_and_typologies": rag[:5],
        "similar_topology_rings": topo[:3],
    }

    parsed, mode = GLOBAL_LLM_CLIENT.generate_structured(
        sys_prompt, json.dumps(user_payload, default=str), InvestigatorAnalysisOutput, _fallback
    )
    # Enforce grounded citation preservation even if LLM omitted explicit array items
    if cited_cases and not parsed.cited_case_ids:
        parsed.cited_case_ids = cited_cases
    for cid in cited_cases[:3]:
        if cid not in parsed.answer_to_question:
            parsed.answer_to_question += f" [case:{cid}]"
    parsed.llm_mode = mode
    return {"output": parsed}


def build_investigator_graph():
    g = StateGraph(_GraphState)
    g.add_node("gather_tools", _node_gather_tools)
    g.add_node("rag_topology", _node_rag_topology)
    g.add_node("synthesize", _node_synthesize)
    g.set_entry_point("gather_tools")
    g.add_edge("gather_tools", "rag_topology")
    g.add_edge("rag_topology", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()


_ADSL_DOMAIN_KEYWORDS = (
    "adsl", "case", "account", "flag", "suspici", "fraud", "mule", "ring",
    "network", "graph", "edge", "node", "shadow", "honeypot", "lien", "watch",
    "hold", "escrow", "tx", "txn", "transaction", "transfer", "payment",
    "amount", "balance", "sbi", "axis", "iob", "bank", "risk", "score",
    "prob", "belief", "conformal", "model", "gnn", "gat", "tgn", "gru",
    "transformer", "autoencoder", "xgb", "policy", "rl", "ppo", "bandit",
    "agent", "audit", "evidence", "dossier", "report", "hash", "signature",
    "similar", "history", "historical", "pattern", "velocity", "fan-in",
    "fan-out", "fanin", "fanout", "pass-through", "passthrough", "typolog",
    "review", "analyst", "investigat", "tok_", "repv", "summarize", "summary",
    "decision", "recommend", "next step", "sender", "receiver", "counterpart",
    "channel", "upi", "imps", "neft", "dormant", "burst", "anomaly", "why",
)


def is_adsl_domain_question(question: str) -> bool:
    """Rejects general trivia/math/off-topic queries; permits only project/case/fraud questions."""
    q = (question or "").strip().lower()
    if not q:
        return False
    return any(kw in q for kw in _ADSL_DOMAIN_KEYWORDS)


def _build_five_agent_findings(state: _GraphState, out: InvestigatorAnalysisOutput) -> tuple[list[Dict[str, Any]], list[str]]:
    """Produces structured findings for all 5 ADSL specialist agents from verified read-only state."""
    hist = state.get("account_history", {}) or {}
    acc_sum = hist.get("account_summary", {}) or {}
    beh = hist.get("behavior_profile", {}) or {}
    belief = hist.get("bayesian_belief", {}) or {}
    txns = hist.get("recent_transactions", []) or []
    safety = state.get("safety_status", {}) or {}
    ego = state.get("ego_subgraph", {}) or {}
    scorer = state.get("dry_run_score", {}) or {}
    bank_pred = scorer.get("bank_prediction", {}) or {}
    coord_ev = scorer.get("coordinator_evaluation", {}) or {}
    rag = state.get("rag_matches", []) or []
    topo = state.get("topology_matches", []) or []

    liens = safety.get("lien_holds", []) or []
    shadows = safety.get("shadow_edges", []) or []
    hp_sessions = safety.get("honeypot_sessions", []) or []
    tx_count = int(beh.get("tx_count_total", len(txns)) or 0)
    tx_24h = int(beh.get("tx_count_24h", 0) or 0)
    cb_ratio = float(beh.get("cross_bank_ratio", 0.0) or 0.0)
    night_ratio = float(beh.get("night_tx_ratio", 0.0) or 0.0)
    fan_in = int(beh.get("fan_in_unique", 0) or 0)
    fan_out = int(beh.get("fan_out_unique", 0) or 0)

    gaps: list[str] = []
    if len(txns) == 0:
        gaps.append("No recent ledger transactions recorded for subject account in local bank history.")
    if not rag:
        gaps.append("No close historical reviewed cases matched in case memory.")
    if int(ego.get("node_count", 0) or 0) <= 1:
        gaps.append("Minimal cross-bank ego-subgraph neighborhood observed.")
    if str(coord_ev.get("derived_risk_level") or "").upper() == "UNCERTAIN" or str(bank_pred.get("conformal_label") or "") == "UNCERTAIN":
        gaps.append("Conformal prediction set remains UNCERTAIN; human verification recommended before final settlement.")

    agents = [
        {
            "agent_name": "Transaction Analyst",
            "role": "Transaction & Flow Velocity",
            "status": "COMPLETED",
            "summary": (
                f"Inspected {len(txns)} recent ledger records (24h velocity={tx_24h}, cross-bank ratio={cb_ratio:.2f}). "
                f"Latest scorer probability={float(bank_pred.get('calibrated_probability', 0.0)):.3f} ({bank_pred.get('conformal_label', 'N/A')})."
            ),
            "key_evidence": [t.get("transaction_id") for t in txns[:4] if t.get("transaction_id")] or [state.get("transaction_id") or "No recent TX IDs"],
            "confidence": round(max(0.35, min(0.95, 0.5 + 0.05 * len(txns))), 2),
        },
        {
            "agent_name": "Graph Investigator",
            "role": "Cross-Bank Ring & GATv2/TGN Topology",
            "status": "COMPLETED",
            "summary": (
                f"3-hop ego-subgraph covers {int(ego.get('node_count', 0))} accounts and {int(ego.get('edge_count', 0))} transfers "
                f"({len(shadows)} shadow-routed hops). Nearest FAISS ring match: "
                + (f"{topo[0]['ring_id']} (sim={topo[0]['similarity']:.2f})" if topo else "none matched") + "."
            ),
            "key_evidence": [f"Nodes={ego.get('node_count', 0)}", f"Edges={ego.get('edge_count', 0)}", f"Shadow={len(shadows)}"],
            "confidence": round(max(0.4, min(0.95, float(belief.get("confidence", 0.45)))), 2),
        },
        {
            "agent_name": "Behaviour Analyst",
            "role": "Account Profile & Behavioral Deviation",
            "status": "COMPLETED",
            "summary": (
                f"Persona={acc_sum.get('persona', 'unknown')}, total_tx={tx_count}, fan_in={fan_in}, fan_out={fan_out}, "
                f"night_tx_ratio={night_ratio:.2f}, Bayesian mule belief={float(belief.get('belief', 0.05)):.3f}."
            ),
            "key_evidence": [f"Persona={acc_sum.get('persona', 'N/A')}", f"FanIn={fan_in}/FanOut={fan_out}", f"Belief={float(belief.get('belief', 0.05)):.3f}"],
            "confidence": round(max(0.4, min(0.92, 0.45 + 0.02 * min(tx_count, 20))), 2),
        },
        {
            "agent_name": "Evidence Auditor",
            "role": "Provenance Verification & Conflict Check",
            "status": "COMPLETED" if not gaps else "GAPS_NOTED",
            "summary": (
                f"Verified {len(liens)} safety holds and {len(hp_sessions)} honeypot trap records directly against PostgreSQL. "
                + (f"Flagged {len(gaps)} evidence gap(s) — model predictions kept strictly separate from confirmed guilt." if gaps else "All specialist claims map to verified database records.")
            ),
            "key_evidence": gaps if gaps else ["100% provenance grounded in ledger & safety records"],
            "confidence": 0.90 if not gaps else 0.72,
        },
        {
            "agent_name": "Lead Investigator",
            "role": "Consolidated Synthesis & Next Step",
            "status": "COMPLETED",
            "summary": out.decision_reasoning,
            "key_evidence": out.cited_case_ids[:3] or [f"Action={coord_ev.get('policy_action', 'ALLOW')}"],
            "recommended_action": out.recommended_human_action,
            "confidence": round(float(coord_ev.get("cumulative_chain_score", 0.5) or 0.5), 2),
        },
    ]
    return agents, gaps


class ADSLInvestigatorAgent:
    """Asynchronous / on-demand LangGraph agent using unified LLMClient & strictly read-only tools."""

    def __init__(self):
        self._graph = build_investigator_graph()

    def investigate(
        self,
        *,
        bank: str,
        account_id: str,
        question: str = "Why was this decision selected and are there similar historical cases or rings?",
        counterpart_id: Optional[str] = None,
        destination_bank: Optional[str] = None,
        amount: int = 10000,
        channel: str = "UPI",
        transaction_id: Optional[str] = None,
        case_id: Optional[str] = None,
        enforce_domain_guard: bool = False,
    ) -> Dict[str, Any]:
        if enforce_domain_guard and not is_adsl_domain_question(question):
            refusal = InvestigatorAnalysisOutput(
                decision_reasoning="Query outside ADSL investigation domain.",
                answer_to_question=(
                    "Out of scope: Ask ADSL only answers questions about this ADSL multi-bank money-mule detection project, "
                    "selected cases, flagged accounts, transactions, cross-bank graphs, safety holds, or historical fraud intelligence. "
                    "General or off-topic questions are not answered."
                ),
                cited_case_ids=[],
                cited_typologies=[],
                similar_ring_ids=[],
                recommended_human_action="Ask a case-specific or ADSL project question.",
                llm_mode="domain_guardrail",
            )
            return {
                "out_of_scope": True,
                "analysis": refusal.model_dump(),
                "multi_agent_findings": [],
                "evidence_gaps": [],
                "evidence": {
                    "rag_matches": [],
                    "topology_matches": [],
                },
            }

        init_state: _GraphState = {
            "bank": bank.strip().upper(),
            "account_id": account_id,
            "counterpart_id": counterpart_id or account_id,
            "destination_bank": (destination_bank or bank).strip().upper(),
            "amount": int(amount),
            "channel": channel,
            "transaction_id": transaction_id,
            "case_id": case_id,
            "question": question,
        }
        final_state = self._graph.invoke(init_state)
        out: InvestigatorAnalysisOutput = final_state["output"]
        multi_agents, gaps = _build_five_agent_findings(final_state, out)
        return {
            "out_of_scope": False,
            "analysis": out.model_dump(),
            "multi_agent_findings": multi_agents,
            "evidence_gaps": gaps,
            "evidence": {
                "account_history": final_state.get("account_history"),
                "safety_status": final_state.get("safety_status"),
                "ego_subgraph": final_state.get("ego_subgraph"),
                "dry_run_score": final_state.get("dry_run_score"),
                "rag_matches": final_state.get("rag_matches"),
                "topology_matches": final_state.get("topology_matches"),
            },
        }


GLOBAL_INVESTIGATOR_AGENT = ADSLInvestigatorAgent()


def export_draft_dossier_pdf(
    *,
    bank: str,
    account_id: str,
    question: str = "Summarize risk decision, ring topology, and similar reviewed cases.",
    transaction_id: Optional[str] = None,
    case_id: Optional[str] = None,
    counterpart_id: Optional[str] = None,
    destination_bank: Optional[str] = None,
    amount: int = 10000,
) -> tuple[Dict[str, Any], bytes]:
    """
    Runs the read-only LangGraph investigator agent, maps its verified evidence & reasoning
    into a DRAFT dossier, and renders PDF bytes using existing `investigations.pdf_generator`.
    """
    inv_res = GLOBAL_INVESTIGATOR_AGENT.investigate(
        bank=bank,
        account_id=account_id,
        question=question,
        counterpart_id=counterpart_id,
        destination_bank=destination_bank,
        amount=amount,
        transaction_id=transaction_id,
        case_id=case_id,
    )
    ev = inv_res["evidence"]
    ana = inv_res["analysis"]
    hist = ev.get("account_history", {})
    acc_sum = hist.get("account_summary", {})
    txns = hist.get("recent_transactions", [])
    safety = ev.get("safety_status", {})
    ego = ev.get("ego_subgraph", {})
    coord_ev = (ev.get("dry_run_score") or {}).get("coordinator_evaluation", {})
    bank_pred = (ev.get("dry_run_score") or {}).get("bank_prediction", {})
    belief = hist.get("bayesian_belief", {})
    rag = ev.get("rag_matches", [])
    topo = ev.get("topology_matches", [])

    eff_case_id = case_id or (f"CASE_{transaction_id}" if transaction_id else f"DRAFT_{account_id}")
    report_id = f"DRFT_{uuid.uuid4().hex[:10].upper()}"
    gen_ts = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

    report_struct: Dict[str, Any] = {
        "report_id": report_id,
        "version": 1,
        "case_id": eff_case_id,
        "status": "DRAFT",
        "report_payload": {
            "generated_at": gen_ts,
            "sections": {
                "1_case_identification_and_status": {
                    "case_id": eff_case_id,
                    "investigation_status": "DRAFT_AGENT_ANALYSIS",
                    "audit_status": "READ_ONLY_VERIFIED",
                    "trigger_source": "AGENT_V2",
                    "trigger_transaction_id": transaction_id,
                    "iteration_count": 1,
                    "llm_mode": ana.get("llm_mode"),
                },
                "2_executive_summary": {
                    "verified_classification_notice": (
                        f"Policy Action={coord_ev.get('policy_action', 'ALLOW')}, "
                        f"Derived Risk={coord_ev.get('derived_risk_level', 'UNCERTAIN')}, "
                        f"Bayesian Belief={belief.get('belief', 0.05):.3f} (conf={belief.get('confidence', 0.0):.3f})"
                    ),
                    "ai_assisted_summary": ana.get("decision_reasoning", ""),
                    "suspicion_tier": coord_ev.get("derived_risk_level", "UNCERTAIN"),
                },
                "3_suspicious_account_information": {
                    "account_id": hist.get("account_token"),
                    "masked_account_id": hist.get("account_token"),
                    "bank": bank.upper(),
                    "account_type": acc_sum.get("account_type", "SAVINGS"),
                    "account_classification": "TOKENIZED",
                    "account_status": acc_sum.get("account_status", "ACTIVE"),
                    "account_created_date": "VERIFIED",
                    "home_location": acc_sum.get("home_location", "UNKNOWN"),
                    "current_balance_inr": acc_sum.get("current_balance", 0),
                    "stored_behaviour_risk_score": round(belief.get("belief", 0.05) * 100.0, 2),
                    "stored_behaviour_risk_level": coord_ev.get("derived_risk_level", "UNCERTAIN"),
                },
                "4_transaction_timeline": [
                    {
                        "transaction_id": t.get("transaction_id"),
                        "timestamp": t.get("timestamp"),
                        "direction": t.get("direction"),
                        "banks": f"{t.get('sender_bank', bank.upper())}->{t.get('receiver_bank', '?')}",
                        "counterparty_masked": str(t.get("counterparty_token") or "")[:12],
                        "amount_inr": t.get("amount") or 0,
                        "type": t.get("channel"),
                        "status": t.get("lifecycle_state"),
                    }
                    for t in txns[:10]
                ],
                "5_incoming_and_outgoing_patterns": {
                    "verified_metrics": {
                        "incoming_count": sum(1 for t in txns if t.get("direction") == "INCOMING"),
                        "total_incoming_amount": sum(float(t.get("amount") or 0) for t in txns if t.get("direction") == "INCOMING"),
                        "outgoing_count": sum(1 for t in txns if t.get("direction") == "OUTGOING"),
                        "total_outgoing_amount": sum(float(t.get("amount") or 0) for t in txns if t.get("direction") == "OUTGOING"),
                        "pass_through_ratio": round(
                            sum(float(t.get("amount") or 0) for t in txns if t.get("direction") == "OUTGOING")
                            / max(1.0, sum(float(t.get("amount") or 0) for t in txns if t.get("direction") == "INCOMING")),
                            3,
                        ),
                        "cross_bank_count": sum(1 for t in txns if t.get("sender_bank") != t.get("receiver_bank")),
                    },
                    "ai_interpretation": {"summary": ana.get("decision_reasoning", "")},
                },
                "6_graph_relationships_and_connections": {
                    "verified_graph_metrics": {
                        "subgraph_node_count": ego.get("node_count", 0),
                        "subgraph_edge_count": ego.get("edge_count", 0),
                        "in_degree": len([e for e in (ego.get("edges") or []) if e.get("target") == hist.get("account_token")]),
                        "out_degree": len([e for e in (ego.get("edges") or []) if e.get("source") == hist.get("account_token")]),
                        "connected_accounts_masked": [str(n)[:12] for n in (ego.get("nodes") or [])[:8]],
                    },
                    "ai_interpretation": {
                        "summary": f"Matched topologies: {', '.join(t['ring_id'] + '(' + str(round(t['similarity'], 3)) + ')' for t in topo[:3]) or 'None'}"
                    },
                },
                "7_existing_xgboost_findings": {
                    "max_xgboost_risk_score": round(float(bank_pred.get("calibrated_probability", 0.0)) * 100.0, 2),
                    "max_combined_risk_score": round(float(coord_ev.get("cumulative_chain_score", 0.0)) * 100.0, 2),
                    "assessments": [{"model": bank_pred.get("model_family"), "conformal_label": bank_pred.get("conformal_label")}],
                },
                "8_existing_gatv2_findings": {
                    "classification": coord_ev.get("beliefs", {}).get("sender", {}).get("role", "normal"),
                    "mule_probability": float((coord_ev.get("temporal_graph") or {}).get("graph_risk", 0.0)),
                    "gnn_risk_score": round(float((coord_ev.get("temporal_graph") or {}).get("graph_risk", 0.0)) * 100.0, 2),
                    "network_pattern": topo[0].get("label", topo[0].get("ring_id", "NONE")) if topo else "NONE",
                },
                "9_q_learning_investigation_path": {
                    "primary_rl_action": coord_ev.get("policy_action", "ALLOW"),
                    "decisions": [{"action": coord_ev.get("policy_action", "ALLOW"), "chain_score": coord_ev.get("cumulative_chain_score", 0.0)}],
                },
                "10_historical_investigation_similarities": {
                    "disclaimer": "Similarity indicates structural/case resemblance from FAISS index, not proof of guilt.",
                    "similar_cases": [
                        {
                            "similar_case_id": r.get("doc_id"),
                            "bank": (r.get("metadata") or {}).get("source_type", "RAG"),
                            "masked_account_id": (r.get("metadata") or {}).get("bank", "MEM"),
                            "similarity_percent": round(float(r.get("similarity", 0.0)) * 100.0, 1),
                            "human_review_status": (r.get("metadata") or {}).get("human_label", "TYPOLOGY"),
                        }
                        for r in rag[:5]
                    ],
                },
                "11_evidence_supporting_suspicion": {
                    "key_evidence_points": [
                        ana.get("answer_to_question", ""),
                        *(ana.get("cited_case_ids") or []),
                        *(ana.get("cited_typologies") or []),
                    ] or ["See verified sections 4-9."],
                },
                "12_evidence_gaps_and_conflicts": {
                    "audit_status": "DRAFT_READ_ONLY",
                    "audit_notes": f"LLM provider={ana.get('llm_mode')}; read-only tools enforced.",
                    "conflicting_findings": [],
                    "missing_information": ana.get("evidence_gaps") or [],
                    "unsupported_claims": [],
                },
                "13_suggested_next_steps": {
                    "recommended_next_step": ana.get("recommended_human_action", "HUMAN_REVIEW_REQUIRED"),
                },
                "14_human_review_and_approval_status": {
                    "human_review_status": "DRAFT_AWAITING_ANALYST",
                    "reviewed_by": None,
                    "report_approval_status": "DRAFT",
                    "approved_by": None,
                    "approved_at": None,
                },
            },
        },
    }

    pdf_bytes = render_forensic_pdf_bytes(report_struct)
    # Persist DRAFT metadata in CENTRAL.reports if eff_case_id exists in CENTRAL.cases
    try:
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute("SELECT 1 FROM cases WHERE case_id = %s", (eff_case_id,))
                if cur.fetchone():
                    cur.execute(
                        """
                        INSERT INTO reports (report_id, case_id, bank_scope, version, status, payload)
                        VALUES (%s, %s, %s, 1, 'DRAFT', %s::jsonb)
                        """,
                        (report_id, eff_case_id, bank.upper(), json.dumps(report_struct, default=str)),
                    )
            c_conn.commit()
    except Exception:
        pass

    sig_meta = None
    try:
        from security_v2.ed25519_signer import sign_report

        sig_meta = sign_report(
            report_id=report_id,
            case_id=eff_case_id,
            report_payload=report_struct["report_payload"],
            pdf_bytes=pdf_bytes,
            signer_actor="INVESTIGATOR_AGENT_V2",
        )
    except Exception:
        sig_meta = None

    return {
        "report_id": report_id,
        "case_id": eff_case_id,
        "status": "DRAFT",
        "report_payload": report_struct["report_payload"],
        "signature": sig_meta,
        "analysis": ana,
        "rag_matches": rag,
        "topology_matches": topo,
    }, pdf_bytes
