"""
Agentic Forensic Report Generation & Grounded Analyst Assistant (Feature 3).
Produces a reproducible 14-section forensic dossier from stored case evidence,
agent findings, ML outputs, and fraud intelligence memory.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from .evidence_tools import collect_full_case_evidence
from .graph_workflow import get_investigation_case
from .llm_client import GLOBAL_GEMINI_CLIENT
from .schema import get_phase2_connection, initialize_phase2_tables
from .schemas import AssistantResponse


def _latest_agent_map(agent_findings: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    for item in agent_findings:
        latest[item["agent_name"]] = item
    return latest


def generate_forensic_report(case_id: str) -> Dict[str, Any]:
    """
    Assembles and persists a reproducible 14-section DRAFT forensic dossier
    in PostgreSQL `forensic_reports`.
    """
    initialize_phase2_tables()
    case = get_investigation_case(case_id)
    if not case:
        raise ValueError(f"Investigation case {case_id} not found")

    evidence = collect_full_case_evidence(
        account_id=case["target_account_id"],
        bank=case["bank"],
        trigger_tx_id=case.get("trigger_transaction_id"),
    )
    acc_b = evidence.get("account_bundle", {})
    acc = acc_b.get("account", {})
    prof = acc_b.get("profile", {})
    risk_prof = acc_b.get("stored_risk_profile", {})
    tx_b = evidence.get("transaction_bundle", {})
    txns = tx_b.get("transactions", [])
    xgb_rows = tx_b.get("xgboost_assessments", [])
    gb = evidence.get("graph_bundle", {})
    gatv2 = gb.get("gatv2", {})
    rl_decs = gb.get("rl_decisions", [])

    agent_map = _latest_agent_map(case.get("agent_findings", []))
    tx_agent = agent_map.get("transaction_analyst", {}).get("structured_findings", {})
    graph_agent = agent_map.get("graph_investigator", {}).get("structured_findings", {})
    beh_agent = agent_map.get("behaviour_analyst", {}).get("structured_findings", {})
    audit_agent = agent_map.get("evidence_auditor", {}).get("structured_findings", {})
    lead_agent = agent_map.get("lead_investigator", {}).get("structured_findings", {}) or case.get("lead_summary", {})

    timeline = [
        {
            "transaction_id": t["transaction_id"],
            "timestamp": t["timestamp"],
            "direction": t["direction"],
            "counterparty_masked": t["receiver_masked"] if t["direction"] == "OUTGOING" else t["sender_masked"],
            "banks": f"{t['sender_bank']} -> {t['receiver_bank']}",
            "amount_inr": t["amount"],
            "type": t["transaction_type"],
            "status": t["transaction_status"],
            "lien_status": t["lien_status"],
        }
        for t in txns[:20]
    ]

    # Build strictly grounded 14-section payload
    report_id = f"RPT_{uuid.uuid4().hex[:10].upper()}"
    generated_at = datetime.now().isoformat()

    payload: Dict[str, Any] = {
        "report_id": report_id,
        "generated_at": generated_at,
        "reproducibility_note": (
            "Reproducible dossier assembled directly from PostgreSQL investigation_cases, "
            "investigation_agent_findings, bank ledger tables, SQLite coordinator/RL logs, and live model outputs."
        ),
        "sections": {
            "1_case_identification_and_status": {
                "case_id": case["case_id"],
                "investigation_status": case["status"],
                "audit_status": case["audit_status"],
                "trigger_source": case["trigger_source"],
                "trigger_transaction_id": case.get("trigger_transaction_id"),
                "iteration_count": case["iteration_count"],
                "llm_mode": case["llm_mode"],
                "created_at": case["created_at"],
            },
            "2_executive_summary": {
                "verified_classification_notice": (
                    "SUSPICIOUS ACTIVITY UNDER INVESTIGATION — Not a confirmed fraud adjudication unless approved by human compliance review."
                ),
                "ai_assisted_summary": lead_agent.get("case_assessment", ""),
                "suspicion_tier": lead_agent.get("suspicion_tier", "MEDIUM"),
                "confirmed_fraud": False,
                "model_vs_fact_distinction": lead_agent.get("model_vs_fact_distinction", ""),
            },
            "3_suspicious_account_information": {
                "account_id": case["target_account_id"],
                "masked_account_id": case["masked_account_id"],
                "bank": case["bank"],
                "account_type": acc.get("account_type", "UNKNOWN"),
                "account_classification": acc.get("account_classification", "UNKNOWN"),
                "account_status": acc.get("account_status", "UNKNOWN"),
                "account_created_date": acc.get("account_created_date"),
                "home_location": acc.get("home_location"),
                "current_balance_inr": acc.get("current_balance", 0),
                "stored_behaviour_risk_score": risk_prof.get("risk_score", 0.0),
                "stored_behaviour_risk_level": risk_prof.get("risk_level", "LOW"),
                "profile_summary": prof,
            },
            "4_transaction_timeline": timeline,
            "5_incoming_and_outgoing_patterns": {
                "verified_metrics": tx_b.get("stats", {}),
                "ai_interpretation": {
                    "summary": tx_agent.get("summary", ""),
                    "velocity_assessment": tx_agent.get("velocity_assessment", ""),
                    "fund_movement_patterns": tx_agent.get("fund_movement_patterns", []),
                    "supporting_tx_ids": tx_agent.get("supporting_tx_ids", []),
                },
            },
            "6_graph_relationships_and_connections": {
                "verified_graph_metrics": {
                    "subgraph_node_count": gb.get("subgraph_node_count", 0),
                    "subgraph_edge_count": gb.get("subgraph_edge_count", 0),
                    "in_degree": gb.get("in_degree", 0),
                    "out_degree": gb.get("out_degree", 0),
                    "connected_accounts_masked": gb.get("connected_accounts_masked", []),
                    "sample_graph_paths": gb.get("sample_graph_paths", []),
                    "provenance": gb.get("provenance", {}),
                    "mule_network_id": gb.get("mule_network_id"),
                },
                "ai_interpretation": {
                    "summary": graph_agent.get("summary", ""),
                    "graph_evidence": graph_agent.get("graph_evidence", []),
                },
            },
            "7_existing_xgboost_findings": {
                "max_xgboost_risk_score": tx_b.get("stats", {}).get("max_xgboost_score", 0.0),
                "max_combined_risk_score": tx_b.get("stats", {}).get("max_combined_score", 0.0),
                "assessments": [
                    {
                        "assessment_id": x["assessment_id"],
                        "transaction_id": x["transaction_id"],
                        "xgboost_risk_score": x["xgboost_risk_score"],
                        "combined_risk_score": x["combined_risk_score"],
                        "risk_level": x["risk_level"],
                        "decision_status": x["decision_status"],
                        "flagged": x["flagged"],
                        "top_risk_factors": x["top_risk_factors"],
                    }
                    for x in xgb_rows[:10]
                ],
            },
            "8_existing_gatv2_findings": {
                "classification": gatv2.get("classification", case.get("gnn_classification", "UNKNOWN")),
                "mule_probability": float(gatv2.get("mule_probability", case.get("gnn_mule_probability", 0.0)) or 0.0),
                "gnn_risk_score": float(gatv2.get("gnn_risk_score", 0.0) or 0.0),
                "network_pattern": gatv2.get("network_pattern", "UNKNOWN"),
                "confidence": float(gatv2.get("confidence", 0.0) or 0.0),
                "explanation": gatv2.get("explanation", []),
                "model_loaded": bool(gatv2.get("model_loaded", False)),
            },
            "9_q_learning_investigation_path": {
                "primary_rl_action": rl_decs[0]["action"] if rl_decs else case.get("rl_action", "NONE"),
                "decisions": rl_decs[:10],
            },
            "10_historical_investigation_similarities": {
                "disclaimer": (
                    "Historical similarity is contextual pattern matching and NOT proof of shared criminal network membership."
                ),
                "similar_cases": case.get("similar_cases", []),
                "ai_context": lead_agent.get("similar_case_context", ""),
            },
            "11_evidence_supporting_suspicion": {
                "verified_facts": audit_agent.get("verified_facts", []),
                "key_evidence_points": lead_agent.get("key_evidence_points", []),
                "behavioural_deviations": beh_agent.get("behavioural_deviations", []),
                "active_liens": gb.get("active_liens", []),
            },
            "12_evidence_gaps_and_conflicts": {
                "audit_status": audit_agent.get("audit_status", case["audit_status"]),
                "conflicting_findings": audit_agent.get("conflicting_findings", []),
                "missing_information": audit_agent.get("missing_information", []),
                "unsupported_claims": audit_agent.get("unsupported_claims", []),
                "audit_notes": audit_agent.get("audit_notes", ""),
            },
            "13_suggested_next_steps": {
                "recommended_next_step": lead_agent.get("recommended_next_step", case.get("recommended_next_step", "")),
                "recommended_human_options": lead_agent.get("recommended_human_options", []),
            },
            "14_human_review_and_approval_status": {
                "human_review_status": case.get("human_review_status", "PENDING_REVIEW"),
                "reviewed_by": case.get("reviewed_by"),
                "review_notes": case.get("review_notes"),
                "report_approval_status": "DRAFT",
                "approved_by": None,
                "approved_at": None,
            },
        },
    }

    conn = get_phase2_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COALESCE(MAX(version), 0) FROM forensic_reports WHERE case_id = %s", (case_id,))
            next_ver = int(cur.fetchone()[0] or 0) + 1
            cur.execute(
                """
                INSERT INTO forensic_reports (
                    report_id, case_id, version, status, report_payload
                ) VALUES (%s, %s, %s, 'DRAFT', %s::jsonb)
                """,
                (report_id, case_id, next_ver, json.dumps(payload)),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    try:
        from security_v2.ed25519_signer import sign_report

        sign_report(
            report_id=report_id,
            case_id=case_id,
            report_payload=payload,
            signer_actor="FORENSIC_REPORT_SERVICE",
        )
    except Exception:
        pass

    return get_latest_forensic_report(case_id)


def get_latest_forensic_report(case_id: str) -> Optional[Dict[str, Any]]:
    initialize_phase2_tables()
    conn = get_phase2_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT report_id, case_id, version, status, report_payload,
                       approved_by, approved_at, created_at, updated_at
                FROM forensic_reports
                WHERE case_id = %s
                ORDER BY version DESC, id DESC LIMIT 1
                """,
                (case_id,),
            )
            r = cur.fetchone()
            if not r:
                return None
            return {
                "report_id": r[0],
                "case_id": r[1],
                "version": int(r[2]),
                "status": r[3],
                "report_payload": dict(r[4] or {}),
                "approved_by": r[5],
                "approved_at": r[6].isoformat() if r[6] else None,
                "created_at": r[7].isoformat() if r[7] else None,
                "updated_at": r[8].isoformat() if r[8] else None,
            }
    finally:
        conn.close()


def approve_forensic_report(case_id: str, approved_by: str, notes: str = "") -> Dict[str, Any]:
    """Transitions the latest DRAFT report for case_id to APPROVED."""
    initialize_phase2_tables()
    latest = get_latest_forensic_report(case_id)
    if not latest:
        raise ValueError(f"No forensic report exists for case {case_id}")

    payload = dict(latest["report_payload"])
    sec14 = payload.setdefault("sections", {}).setdefault("14_human_review_and_approval_status", {})
    sec14["report_approval_status"] = "APPROVED"
    sec14["approved_by"] = approved_by
    sec14["approved_at"] = datetime.now().isoformat()
    if notes:
        sec14["approval_notes"] = notes

    conn = get_phase2_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE forensic_reports
                SET status = 'APPROVED',
                    approved_by = %s,
                    approved_at = CURRENT_TIMESTAMP,
                    report_payload = %s::jsonb,
                    updated_at = CURRENT_TIMESTAMP
                WHERE report_id = %s
                """,
                (approved_by, json.dumps(payload), latest["report_id"]),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    try:
        from security_v2.ed25519_signer import sign_report

        sign_report(
            report_id=latest["report_id"],
            case_id=case_id,
            report_payload=payload,
            signer_actor=approved_by,
        )
    except Exception:
        pass

    return get_latest_forensic_report(case_id)


def answer_analyst_question(case_id: str, question: str) -> AssistantResponse:
    """
    Answers analyst questions strictly from stored case evidence, agent findings,
    and retrieved fraud intelligence memory. Refuses to fabricate unsupported claims.
    """
    case = get_investigation_case(case_id)
    if not case:
        raise ValueError(f"Investigation case {case_id} not found")

    evidence = collect_full_case_evidence(
        account_id=case["target_account_id"],
        bank=case["bank"],
        trigger_tx_id=case.get("trigger_transaction_id"),
    )
    agent_map = _latest_agent_map(case.get("agent_findings", []))
    tx_agent = agent_map.get("transaction_analyst", {}).get("structured_findings", {})
    graph_agent = agent_map.get("graph_investigator", {}).get("structured_findings", {})
    beh_agent = agent_map.get("behaviour_analyst", {}).get("structured_findings", {})
    audit_agent = agent_map.get("evidence_auditor", {}).get("structured_findings", {})
    lead_agent = agent_map.get("lead_investigator", {}).get("structured_findings", {}) or case.get("lead_summary", {})
    similar_cases = case.get("similar_cases", [])

    q_lower = question.lower().strip()
    ev_citations = list(tx_agent.get("supporting_tx_ids", [])[:5]) + [f"case:{case_id}"]
    mem_citations = [s["similar_case_id"] for s in similar_cases[:3]]

    # Explicitly refuse unsupported queries (e.g. external info not in evidence)
    unsupported_topics = ("aadhaar", "pan card", "passport", "ip geolocation isp", "credit bureau", "cibil", "criminal record")
    if any(tok in q_lower for tok in unsupported_topics):
        return AssistantResponse(
            case_id=case_id,
            question=question,
            answer=(
                "The retrieved case evidence and bank ledger records do not contain that information. "
                "Only PostgreSQL ledger, behavioural history, XGBoost, GATv2, Q-learning, and fraud memory records are available."
            ),
            grounded_in_evidence=False,
            evidence_citations=ev_citations[:3],
            memory_citations=[],
            llm_mode="evidence_boundary_check",
        )

    def _fallback_answer() -> str:
        if "why" in q_lower or "flag" in q_lower:
            return (
                f"Account {case['masked_account_id']} ({case['bank']}) has suspicion tier "
                f"{lead_agent.get('suspicion_tier', 'MEDIUM')} with XGBoost={case['xgboost_score']:.1f}/100, "
                f"Behaviour={case['behaviour_score']:.1f}/100, and GATv2={case['gnn_classification']} "
                f"({case['gnn_mule_probability']*100:.1f}% mule prob). "
                f"Key indicators: {'; '.join(lead_agent.get('key_evidence_points', [])[:4]) or tx_agent.get('summary', 'See findings')}."
            )
        if "pattern" in q_lower or "transaction" in q_lower or "velocity" in q_lower:
            patterns = tx_agent.get("fund_movement_patterns", []) or [tx_agent.get("velocity_assessment", "")]
            return (
                f"Transaction pattern findings: {tx_agent.get('summary', '')} "
                f"Patterns: {'; '.join([p for p in patterns if p]) or 'No abnormal pattern recorded.'} "
                f"Supporting transactions: {', '.join(tx_agent.get('supporting_tx_ids', [])[:5]) or 'None'}."
            )
        if "connect" in q_lower or "graph" in q_lower or "account" in q_lower or "network" in q_lower:
            conns = graph_agent.get("suspicious_connected_accounts", [])
            paths = graph_agent.get("graph_paths", [])
            return (
                f"Graph investigation summary: {graph_agent.get('summary', '')} "
                f"Connected counterparties ({len(conns)}): {', '.join(conns[:8]) or 'None'}. "
                f"Observed paths: {'; '.join(paths[:3]) or 'No multi-hop edges recorded.'}"
            )
        if "missing" in q_lower or "gap" in q_lower or "conflict" in q_lower or "audit" in q_lower:
            gaps = audit_agent.get("missing_information", [])
            confs = audit_agent.get("conflicting_findings", [])
            if not gaps and not confs:
                return f"Evidence Auditor status is {case['audit_status']} with no critical missing fields or conflicts."
            return (
                f"Audit status: {case['audit_status']}. "
                f"Missing evidence: {'; '.join(gaps) or 'None'}. "
                f"Conflicts: {'; '.join(confs) or 'None'}."
            )
        if "similar" in q_lower or "histor" in q_lower or "memory" in q_lower:
            if not similar_cases:
                return "No similar historical investigations are currently stored in PostgreSQL fraud memory for comparison."
            top = similar_cases[0]
            return (
                f"Retrieved {len(similar_cases)} historical case(s). Top match: {top['similar_case_id']} "
                f"({top['bank']} {top['masked_account_id']}, {top['similarity_percent']}% similarity, "
                f"outcome={top['human_review_status']}). Shared: {'; '.join(top['shared_characteristics'][:3])}. "
                f"Note: Similarity does not prove the same criminal network."
            )
        if "summar" in q_lower or "overview" in q_lower or "next" in q_lower:
            return (
                f"{lead_agent.get('case_assessment', '')} "
                f"Recommended next step: {case.get('recommended_next_step', '')}"
            )
        # General grounded answer or explicit statement if unanswerable
        return (
            f"Based on stored evidence for {case_id} ({case['masked_account_id']}): "
            f"{lead_agent.get('case_assessment', '')} "
            f"If your question asks for attributes outside ledger transactions, behaviour history, XGBoost, GATv2, Q-learning, or fraud memory, those records are not present in the evidence store."
        )

    sys_prompt = (
        "You are an ADSL SOC Investigation Assistant. Answer the analyst's question using ONLY "
        "the supplied case evidence, agent findings, and historical memory. If the answer is not "
        "supported by the provided evidence, explicitly state that the evidence does not support answering it. "
        "Never invent transactions, scores, or accounts, and never claim confirmed fraud."
    )
    context_payload = {
        "case_id": case_id,
        "masked_account_id": case["masked_account_id"],
        "bank": case["bank"],
        "ml_scores": {
            "xgboost": case["xgboost_score"],
            "behaviour": case["behaviour_score"],
            "gatv2_class": case["gnn_classification"],
            "gatv2_mule_prob": case["gnn_mule_probability"],
            "rl_action": case["rl_action"],
        },
        "transaction_stats": evidence.get("transaction_bundle", {}).get("stats", {}),
        "agent_findings": {
            "transaction_analyst": tx_agent,
            "graph_investigator": graph_agent,
            "behaviour_analyst": beh_agent,
            "evidence_auditor": audit_agent,
            "lead_investigator": lead_agent,
        },
        "similar_cases": similar_cases[:3],
        "question": question,
    }
    answer_text, mode = GLOBAL_GEMINI_CLIENT.generate_text(
        sys_prompt, json.dumps(context_payload), _fallback_answer
    )
    return AssistantResponse(
        case_id=case_id,
        question=question,
        answer=answer_text,
        grounded_in_evidence=True,
        evidence_citations=ev_citations[:6],
        memory_citations=mem_citations,
        llm_mode=mode,
    )
