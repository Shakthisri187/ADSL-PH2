"""
Five Modular Investigation Agents for ADSL Phase II:
1. TransactionAnalystAgent
2. GraphInvestigatorAgent
3. BehaviourAnalystAgent
4. EvidenceAuditorAgent
5. LeadInvestigatorAgent

Each agent receives ONLY the anonymized evidence slice needed for its role,
returns a strict Pydantic-validated JSON schema, and never executes SQL or
financial actions directly.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Tuple

from .evidence_tools import mask_account_id
from .llm_client import GLOBAL_GEMINI_CLIENT
from .schemas import (
    BehaviourAnalystOutput,
    EvidenceAuditorOutput,
    GraphInvestigatorOutput,
    LeadInvestigatorOutput,
    TransactionAnalystOutput,
)


def run_transaction_analyst(
    case_id: str,
    evidence: Dict[str, Any],
    iteration: int = 1,
) -> Tuple[TransactionAnalystOutput, List[str], int, str]:
    t0 = time.perf_counter()
    tx_b = evidence.get("transaction_bundle", {})
    stats = tx_b.get("stats", {})
    txns = tx_b.get("transactions", [])
    xgb = tx_b.get("xgboost_assessments", [])

    # Build strictly anonymized payload for LLM
    anonymized_txs = [
        {
            "transaction_id": t["transaction_id"],
            "direction": t["direction"],
            "counterparty": t["receiver_masked"] if t["direction"] == "OUTGOING" else t["sender_masked"],
            "cross_bank": t["sender_bank"] != t["receiver_bank"],
            "amount_inr": t["amount"],
            "timestamp": t["timestamp"],
            "type": t["transaction_type"],
            "channel": t["device_channel"],
            "location": t["location"],
            "recipient_is_new": t["recipient_is_new"],
            "status": t["transaction_status"],
            "lien_status": t["lien_status"],
        }
        for t in txns[:20]
    ]
    anonymized_xgb = [
        {
            "transaction_id": x["transaction_id"],
            "xgboost_risk_score": x["xgboost_risk_score"],
            "combined_risk_score": x["combined_risk_score"],
            "risk_level": x["risk_level"],
            "flagged": x["flagged"],
            "top_risk_factors": x["top_risk_factors"],
        }
        for x in xgb[:10]
    ]

    def _fallback() -> TransactionAnalystOutput:
        tx_ids = [t["transaction_id"] for t in txns[:8]]
        patterns: List[str] = []
        anomalies: List[str] = []

        total_tx = int(stats.get("total_recent_transactions", 0))
        in_amt = int(stats.get("total_incoming_amount", 0))
        out_amt = int(stats.get("total_outgoing_amount", 0))
        pt_ratio = float(stats.get("pass_through_ratio", 0.0))
        cross_cnt = int(stats.get("cross_bank_count", 0))
        new_rec = int(stats.get("new_recipient_outgoing_count", 0))
        flagged_cnt = int(stats.get("flagged_or_monitored_tx_count", 0))
        max_xgb = float(stats.get("max_xgboost_score", 0.0))

        if total_tx == 0:
            return TransactionAnalystOutput(
                summary=f"No ledger transactions found for {evidence['masked_account_id']}.",
                velocity_assessment="No recent transaction velocity observed.",
                fund_movement_patterns=[],
                anomalies_detected=[],
                supporting_tx_ids=[],
                confidence=0.35,
                needs_additional_data=True,
            )

        if pt_ratio >= 0.75 and out_amt > 0:
            patterns.append(
                f"High pass-through fund movement: INR {out_amt:,} outgoing vs INR {in_amt:,} incoming (ratio {pt_ratio:.2f})."
            )
        if cross_cnt > 0:
            patterns.append(f"Cross-bank activity: {cross_cnt} of {total_tx} recent transfers cross SBI/AXIS/IOB boundaries.")
        if new_rec > 0:
            patterns.append(f"New beneficiary transfers: {new_rec} outgoing transfers to first-time recipients.")
        if not patterns:
            patterns.append(
                f"Observed {stats.get('incoming_count', 0)} incoming (INR {in_amt:,}) and {stats.get('outgoing_count', 0)} outgoing (INR {out_amt:,}) transfers."
            )

        if max_xgb >= 60.0:
            anomalies.append(f"XGBoost transaction risk peaked at {max_xgb:.1f}/100 across retrieved assessments.")
        if flagged_cnt > 0:
            anomalies.append(f"{flagged_cnt} recent transactions carry MONITORING/HONEYPOT/RESTRICTED/LIEN status.")
        for x in xgb[:3]:
            for f in (x.get("top_risk_factors") or [])[:2]:
                if f not in anomalies:
                    anomalies.append(f"{f} (tx {x['transaction_id']})")

        vel_msg = (
            f"{total_tx} recent transactions analyzed across channels {stats.get('unique_channels', [])}; "
            f"{flagged_cnt} flagged/monitored."
        )
        summary = (
            f"Transaction Analyst reviewed {total_tx} ledger transactions for {evidence['masked_account_id']} "
            f"(inflow INR {in_amt:,}, outflow INR {out_amt:,}, max XGBoost {max_xgb:.1f}/100)."
        )
        return TransactionAnalystOutput(
            summary=summary,
            velocity_assessment=vel_msg,
            fund_movement_patterns=patterns,
            anomalies_detected=anomalies,
            supporting_tx_ids=tx_ids,
            confidence=0.82 if tx_ids else 0.45,
            needs_additional_data=(len(txns) == 0),
        )

    sys_prompt = (
        "You are the Transaction Analyst Agent in a financial-security SOC. "
        "Analyze ONLY the provided anonymized ledger transactions and XGBoost scores. "
        "Never invent transaction IDs or amounts, and never declare confirmed fraud."
    )
    user_prompt = json.dumps(
        {
            "case_id": case_id,
            "iteration": iteration,
            "masked_account_id": evidence["masked_account_id"],
            "stats": stats,
            "recent_transactions": anonymized_txs,
            "xgboost_assessments": anonymized_xgb,
        }
    )
    out, mode = GLOBAL_GEMINI_CLIENT.generate_structured(
        sys_prompt, user_prompt, TransactionAnalystOutput, _fallback
    )
    # Strictly filter cited tx_ids to retrieved set
    valid_tx_ids = {t["transaction_id"] for t in txns}
    out.supporting_tx_ids = [tid for tid in out.supporting_tx_ids if tid in valid_tx_ids]
    elapsed = int((time.perf_counter() - t0) * 1000)
    return out, out.supporting_tx_ids, elapsed, mode


def run_graph_investigator(
    case_id: str,
    evidence: Dict[str, Any],
    iteration: int = 1,
) -> Tuple[GraphInvestigatorOutput, List[str], int, str]:
    t0 = time.perf_counter()
    gb = evidence.get("graph_bundle", {})
    gatv2 = gb.get("gatv2", {})
    prov = gb.get("provenance", {})
    rl_decs = gb.get("rl_decisions", [])
    paths = gb.get("sample_graph_paths", [])
    connected = gb.get("connected_accounts_masked", [])

    def _fallback() -> GraphInvestigatorOutput:
        cls = gatv2.get("classification", "UNKNOWN")
        mule_prob = float(gatv2.get("mule_probability", 0.0) or 0.0)
        pattern = gatv2.get("network_pattern", "UNKNOWN")
        in_deg = int(gb.get("in_degree", 0))
        out_deg = int(gb.get("out_degree", 0))

        ev_list: List[str] = []
        if gb.get("subgraph_node_count", 0) > 0:
            ev_list.append(
                f"Ego-subgraph contains {gb['subgraph_node_count']} nodes and {gb['subgraph_edge_count']} directed edges "
                f"(in_degree={in_deg}, out_degree={out_deg})."
            )
        if prov.get("total_inflow", 0) > 0 or prov.get("total_outflow", 0) > 0:
            ev_list.append(
                f"Fund provenance: inflow INR {prov['total_inflow']:,} from {prov['upstream_count']} upstream sources, "
                f"outflow INR {prov['total_outflow']:,} to {prov['downstream_count']} downstream targets "
                f"(pass_through={prov['pass_through_ratio']:.2f})."
            )
        if gatv2.get("model_loaded"):
            ev_list.append(
                f"GATv2 inference: class={cls}, mule_prob={mule_prob:.3f}, risk_score={float(gatv2.get('gnn_risk_score', 0.0)):.1f}, pattern={pattern}."
            )
        for ex in (gatv2.get("explanation") or [])[:3]:
            ev_list.append(str(ex))
        if rl_decs:
            ev_list.append(
                f"Q-learning RL agent selected {rl_decs[0]['action']} (confidence={rl_decs[0]['confidence']}, hops={rl_decs[0]['hops_analyzed']})."
            )
        if gb.get("mule_network_id"):
            ev_list.append(f"Linked to clustered network {gb['mule_network_id']}.")

        summary = (
            f"Graph Investigator analyzed {gb.get('subgraph_node_count', 0)}-node subgraph around {evidence['masked_account_id']}: "
            f"GATv2={cls} ({mule_prob*100:.1f}% mule prob), {len(connected)} direct counterparties."
        )
        return GraphInvestigatorOutput(
            summary=summary,
            gatv2_classification=cls,
            gatv2_mule_probability=round(min(max(mule_prob, 0.0), 1.0), 4),
            network_pattern=pattern,
            suspicious_connected_accounts=connected[:12],
            graph_paths=paths[:10],
            graph_evidence=ev_list,
            confidence=0.84 if gb.get("subgraph_node_count", 0) > 1 else 0.45,
            needs_additional_data=(gb.get("subgraph_node_count", 0) <= 1),
        )

    sys_prompt = (
        "You are the Graph Investigator Agent in a multi-bank AML SOC. "
        "Analyze ONLY the provided NetworkX subgraph, Fund Provenance, GATv2 output, and Q-learning actions. "
        "Never invent graph edges or account identifiers."
    )
    user_prompt = json.dumps(
        {
            "case_id": case_id,
            "iteration": iteration,
            "masked_account_id": evidence["masked_account_id"],
            "subgraph_node_count": gb.get("subgraph_node_count", 0),
            "subgraph_edge_count": gb.get("subgraph_edge_count", 0),
            "in_degree": gb.get("in_degree", 0),
            "out_degree": gb.get("out_degree", 0),
            "connected_accounts_masked": connected[:15],
            "sample_graph_paths": paths[:10],
            "provenance": prov,
            "gatv2": {
                "classification": gatv2.get("classification"),
                "mule_probability": gatv2.get("mule_probability"),
                "gnn_risk_score": gatv2.get("gnn_risk_score"),
                "network_pattern": gatv2.get("network_pattern"),
                "explanation": gatv2.get("explanation", []),
                "model_loaded": gatv2.get("model_loaded", False),
            },
            "rl_decisions": [
                {
                    "action": d["action"],
                    "confidence": d["confidence"],
                    "reward": d["reward"],
                    "hops_analyzed": d["hops_analyzed"],
                    "reason": d["reason"],
                }
                for d in rl_decs[:5]
            ],
            "active_liens_count": len(gb.get("active_liens", [])),
        }
    )
    out, mode = GLOBAL_GEMINI_CLIENT.generate_structured(
        sys_prompt, user_prompt, GraphInvestigatorOutput, _fallback
    )
    # Enforce authoritative GATv2 metrics from model output
    out.gatv2_classification = str(gatv2.get("classification", out.gatv2_classification))
    out.gatv2_mule_probability = round(float(gatv2.get("mule_probability", out.gatv2_mule_probability) or 0.0), 4)
    refs = list(paths[:6]) + [f"GATv2:{out.gatv2_classification}"]
    elapsed = int((time.perf_counter() - t0) * 1000)
    return out, refs, elapsed, mode


def run_behaviour_analyst(
    case_id: str,
    evidence: Dict[str, Any],
    iteration: int = 1,
) -> Tuple[BehaviourAnalystOutput, List[str], int, str]:
    t0 = time.perf_counter()
    acc_b = evidence.get("account_bundle", {})
    acc = acc_b.get("account", {})
    prof = acc_b.get("profile", {})
    risk_prof = acc_b.get("stored_risk_profile", {})
    novelty = acc_b.get("novelty_assessment")
    bh_b = evidence.get("behaviour_bundle", {})
    agg = bh_b.get("aggregates", {})

    def _fallback() -> BehaviourAnalystOutput:
        comparisons: List[str] = []
        deviations: List[str] = []

        cls_type = prof.get("profile_kind") or acc.get("account_classification") or "PERSONAL"
        if prof.get("profile_kind") == "PERSONAL":
            comparisons.append(
                f"Personal baseline ({prof.get('occupation', 'N/A')}): expected typical tx INR {prof.get('typical_transaction_amount', 0):,}, "
                f"~{prof.get('expected_daily_tx_count', 0)}/day, hours {prof.get('typical_hours_start', 8)}-{prof.get('typical_hours_end', 22)}."
            )
        elif prof.get("profile_kind") == "BUSINESS":
            comparisons.append(
                f"Business baseline ({prof.get('business_category', 'N/A')}): expected avg tx INR {prof.get('avg_transaction_amount', 0):,}, "
                f"monthly turnover INR {prof.get('expected_monthly_turnover', 0):,}."
            )
        else:
            comparisons.append(
                f"No detailed personal/business profile row found; account type={acc.get('account_type', 'UNKNOWN')}, "
                f"expected_tx_range={acc.get('expected_tx_range', 'N/A')}."
            )

        comparisons.append(
            f"Stored behavioural risk score: {float(risk_prof.get('risk_score', 0.0)):.1f}/100 ({risk_prof.get('risk_level', 'LOW')})."
        )

        if agg.get("max_tx_1h", 0) >= 3:
            deviations.append(f"Hourly velocity spike: max {agg['max_tx_1h']} transactions within 1h window.")
        if agg.get("total_short_dwell", 0) > 0:
            deviations.append(f"Short dwell-time forwarding observed {agg['total_short_dwell']} times across {agg['days_recorded']} active days.")
        if agg.get("total_amount_splits", 0) > 0:
            deviations.append(f"Amount-splitting indicators recorded {agg['total_amount_splits']} times.")
        if agg.get("total_device_changes", 0) > 2 or agg.get("total_location_changes", 0) > 2:
            deviations.append(
                f"Channel/location shifts: {agg['total_device_changes']} device changes and {agg['total_location_changes']} location changes."
            )
        if agg.get("total_night_tx", 0) > 0:
            deviations.append(f"Off-hours activity: {agg['total_night_tx']} night-time transactions.")
        for rf in (risk_prof.get("risk_factors") or [])[:4]:
            if str(rf) not in deviations:
                deviations.append(str(rf))
        if novelty and novelty.get("is_anomalous"):
            deviations.append(
                f"EdgeGAE novelty anomaly score {novelty['novelty_score']:.1f}/100 ({novelty.get('risk_level', 'HIGH')})."
            )

        summary = (
            f"Behaviour Analyst evaluated {agg.get('days_recorded', 0)} behaviour_history days for {evidence['masked_account_id']}: "
            f"stored risk {float(risk_prof.get('risk_score', 0.0)):.1f}/100 ({risk_prof.get('risk_level', 'LOW')}), "
            f"{len(deviations)} behavioural deviations noted."
        )
        return BehaviourAnalystOutput(
            summary=summary,
            account_profile_type=cls_type,
            baseline_comparison=comparisons,
            behavioural_deviations=deviations,
            supporting_metrics={
                "stored_risk_score": risk_prof.get("risk_score", 0.0),
                "stored_risk_level": risk_prof.get("risk_level", "LOW"),
                **agg,
            },
            confidence=0.83 if agg.get("days_recorded", 0) > 0 else 0.45,
            needs_additional_data=(agg.get("days_recorded", 0) == 0),
        )

    sys_prompt = (
        "You are the Behaviour Analyst Agent in a multi-bank SOC. "
        "Compare observed behaviour_history metrics against the account's stored baseline profile. "
        "Cite only numbers present in the input."
    )
    user_prompt = json.dumps(
        {
            "case_id": case_id,
            "iteration": iteration,
            "masked_account_id": evidence["masked_account_id"],
            "account_meta": {
                "account_type": acc.get("account_type"),
                "account_classification": acc.get("account_classification"),
                "account_status": acc.get("account_status"),
                "home_location": acc.get("home_location"),
                "account_created_date": acc.get("account_created_date"),
                "expected_tx_range": acc.get("expected_tx_range"),
            },
            "profile": prof,
            "stored_risk_profile": risk_prof,
            "behaviour_aggregates": agg,
            "recent_behaviour_days": bh_b.get("history_days", [])[:10],
            "novelty_assessment": novelty,
        }
    )
    out, mode = GLOBAL_GEMINI_CLIENT.generate_structured(
        sys_prompt, user_prompt, BehaviourAnalystOutput, _fallback
    )
    refs = [f"behaviour_days:{agg.get('days_recorded', 0)}", f"stored_risk:{risk_prof.get('risk_score', 0.0)}"]
    elapsed = int((time.perf_counter() - t0) * 1000)
    return out, refs, elapsed, mode


def run_evidence_auditor(
    case_id: str,
    evidence: Dict[str, Any],
    tx_out: TransactionAnalystOutput,
    graph_out: GraphInvestigatorOutput,
    beh_out: BehaviourAnalystOutput,
    iteration: int = 1,
    max_iterations: int = 2,
) -> Tuple[EvidenceAuditorOutput, List[str], int, str]:
    """
    Cross-checks specialist findings against actual retrieved evidence:
    - Verifies cited transaction IDs actually exist in retrieved ledger records.
    - Identifies model-vs-model or model-vs-fact discrepancies.
    - Flags missing records (e.g., no profile, no behaviour_history, no RL decisions).
    - Separates ML predictions from verified ledger facts.
    """
    t0 = time.perf_counter()
    tx_b = evidence.get("transaction_bundle", {})
    tx_stats = tx_b.get("stats", {})
    valid_tx_ids = {t["transaction_id"] for t in tx_b.get("transactions", [])}
    acc = evidence.get("account_bundle", {}).get("account", {})
    prof = evidence.get("account_bundle", {}).get("profile", {})
    risk_prof = evidence.get("account_bundle", {}).get("stored_risk_profile", {})
    bh_agg = evidence.get("behaviour_bundle", {}).get("aggregates", {})
    gb = evidence.get("graph_bundle", {})
    gatv2 = gb.get("gatv2", {})

    def _deterministic_audit() -> EvidenceAuditorOutput:
        verified_facts: List[str] = []
        model_preds: List[str] = []
        unsupported: List[str] = []
        conflicts: List[str] = []
        missing: List[str] = []
        req_agents: List[str] = []

        # Verified facts
        if acc.get("exists"):
            verified_facts.append(
                f"Account {evidence['masked_account_id']} ({evidence['bank']}) status={acc.get('account_status')}, "
                f"created={acc.get('account_created_date')}, ledger_balance=INR {acc.get('current_balance', 0):,}."
            )
        else:
            missing.append("Target account record missing from bank ledger.")

        verified_facts.append(
            f"Ledger records confirm {tx_stats.get('total_recent_transactions', 0)} recent transactions "
            f"(inflow INR {tx_stats.get('total_incoming_amount', 0):,}, outflow INR {tx_stats.get('total_outgoing_amount', 0):,})."
        )
        if gb.get("subgraph_edge_count", 0) > 0:
            verified_facts.append(
                f"Transaction graph confirms {gb['subgraph_node_count']} nodes and {gb['subgraph_edge_count']} directed edges."
            )

        # Model predictions explicitly separated
        model_preds.append(
            f"XGBoost max transaction risk score: {tx_stats.get('max_xgboost_score', 0.0):.1f}/100 (statistical ML prediction, not proof of fraud)."
        )
        model_preds.append(
            f"Behavioural engine stored profile: {float(risk_prof.get('risk_score', 0.0)):.1f}/100 ({risk_prof.get('risk_level', 'LOW')})."
        )
        model_preds.append(
            f"GATv2 graph model: class={gatv2.get('classification', 'UNKNOWN')}, mule_prob={float(gatv2.get('mule_probability', 0.0)):.3f}."
        )
        if gb.get("rl_decisions"):
            model_preds.append(f"Q-learning RL agent action: {gb['rl_decisions'][0]['action']}.")

        # Check unsupported tx references
        bad_txs = [tid for tid in tx_out.supporting_tx_ids if tid not in valid_tx_ids]
        if bad_txs:
            unsupported.append(f"Transaction Analyst cited unverified transaction IDs: {bad_txs}")
            req_agents.append("transaction_analyst")

        # Check fraud terminology misuse
        for agent_label, text in (
            ("transaction_analyst", tx_out.summary),
            ("graph_investigator", graph_out.summary),
            ("behaviour_analyst", beh_out.summary),
        ):
            lowered = text.lower()
            if "confirmed fraud" in lowered or "proven criminal" in lowered:
                unsupported.append(f"{agent_label} asserted confirmed fraud without human adjudication.")

        # Detect model/evidence conflicts
        max_xgb = float(tx_stats.get("max_xgboost_score", 0.0))
        gnn_cls = gatv2.get("classification", "UNKNOWN")
        beh_score = float(risk_prof.get("risk_score", 0.0) or 0.0)

        if max_xgb >= 65.0 and gnn_cls == "NORMAL":
            conflicts.append(
                f"Model divergence: XGBoost flagged high transaction risk ({max_xgb:.1f}/100) while GATv2 classified ego-graph as NORMAL ({float(gatv2.get('mule_probability', 0.0))*100:.1f}%)."
            )
        if beh_score < 30.0 and (gnn_cls in ("MULE", "SUSPICIOUS") or max_xgb >= 65.0):
            conflicts.append(
                f"Baseline vs event conflict: Stored account behaviour risk is LOW ({beh_score:.1f}/100), contrasting with elevated transaction/graph signals."
            )
        if tx_stats.get("total_recent_transactions", 0) > 0 and bh_agg.get("days_recorded", 0) == 0:
            conflicts.append("Transactions exist in ledger, but behaviour_history has 0 aggregated daily rows.")
            missing.append("Daily behaviour_history aggregates missing for this account.")
            req_agents.append("behaviour_analyst")

        # Missing evidence checks
        if not prof:
            missing.append("Personal/business KYC profile row not present in profile tables.")
        if not tx_b.get("xgboost_assessments"):
            missing.append("No transaction_risk_assessments records linked to this account yet.")
        if not gb.get("rl_decisions"):
            missing.append("No Q-learning rl_graph_decisions recorded for this account's subgraph transactions.")

        reinvestigate = bool((unsupported or tx_out.needs_additional_data or graph_out.needs_additional_data) and iteration < max_iterations)
        if conflicts and not unsupported:
            audit_status = "CONFLICTS_FOUND"
        elif unsupported or reinvestigate:
            audit_status = "NEEDS_ADDITIONAL_EVIDENCE"
        else:
            audit_status = "VERIFIED"

        return EvidenceAuditorOutput(
            audit_status=audit_status,
            verified_facts=verified_facts,
            model_predictions_separated=model_preds,
            unsupported_claims=unsupported,
            conflicting_findings=conflicts,
            missing_information=missing,
            reinvestigation_requested=reinvestigate,
            requested_agents=sorted(set(req_agents)),
            audit_notes=(
                f"Audited iteration {iteration}/{max_iterations}: {len(verified_facts)} verified facts, "
                f"{len(conflicts)} conflicts, {len(missing)} gaps, {len(unsupported)} unsupported claims."
            ),
        )

    # Always run deterministic verification first so hallucinations are caught even if LLM runs
    det_audit = _deterministic_audit()

    if GLOBAL_GEMINI_CLIENT and False:
        # Placeholder kept unused; below we augment deterministic checks with LLM audit notes when configured
        pass

    sys_prompt = (
        "You are the Evidence Auditor Agent in a financial-security SOC. "
        "Verify specialist claims against retrieved facts, identify conflicts and missing evidence, "
        "and clearly separate ML predictions from verified ledger facts. Never declare confirmed fraud."
    )
    user_prompt = json.dumps(
        {
            "case_id": case_id,
            "iteration": iteration,
            "deterministic_checks": det_audit.model_dump(),
            "transaction_analyst": tx_out.model_dump(),
            "graph_investigator": graph_out.model_dump(),
            "behaviour_analyst": beh_out.model_dump(),
        }
    )
    out, mode = GLOBAL_GEMINI_CLIENT.generate_structured(
        sys_prompt, user_prompt, EvidenceAuditorOutput, lambda: det_audit
    )
    # Preserve mandatory deterministic guardrails
    for u in det_audit.unsupported_claims:
        if u not in out.unsupported_claims:
            out.unsupported_claims.append(u)
    for c in det_audit.conflicting_findings:
        if c not in out.conflicting_findings:
            out.conflicting_findings.append(c)
    if iteration >= max_iterations:
        out.reinvestigation_requested = False

    refs = [f"audit:{out.audit_status}", f"verified_facts:{len(out.verified_facts)}"]
    elapsed = int((time.perf_counter() - t0) * 1000)
    return out, refs, elapsed, mode


def run_lead_investigator(
    case_id: str,
    evidence: Dict[str, Any],
    tx_out: TransactionAnalystOutput,
    graph_out: GraphInvestigatorOutput,
    beh_out: BehaviourAnalystOutput,
    audit_out: EvidenceAuditorOutput,
    similar_cases: List[Dict[str, Any]],
    iteration: int = 1,
) -> Tuple[LeadInvestigatorOutput, List[str], int, str]:
    t0 = time.perf_counter()
    tx_stats = evidence.get("transaction_bundle", {}).get("stats", {})
    risk_prof = evidence.get("account_bundle", {}).get("stored_risk_profile", {})
    gatv2 = evidence.get("graph_bundle", {}).get("gatv2", {})

    def _fallback() -> LeadInvestigatorOutput:
        max_xgb = float(tx_stats.get("max_xgboost_score", 0.0) or 0.0)
        beh_score = float(risk_prof.get("risk_score", 0.0) or 0.0)
        gnn_score = float(gatv2.get("gnn_risk_score", 0.0) or 0.0)
        peak = max(max_xgb, beh_score, gnn_score)

        if peak >= 80.0:
            tier = "CRITICAL"
        elif peak >= 60.0:
            tier = "HIGH"
        elif peak >= 30.0:
            tier = "MEDIUM"
        else:
            tier = "LOW"

        key_pts = []
        if tx_out.anomalies_detected:
            key_pts.extend(tx_out.anomalies_detected[:2])
        if graph_out.graph_evidence:
            key_pts.extend(graph_out.graph_evidence[:2])
        if beh_out.behavioural_deviations:
            key_pts.extend(beh_out.behavioural_deviations[:2])
        if not key_pts:
            key_pts.append(tx_out.summary)

        sim_ctx = "No prior historical investigations in fraud memory."
        if similar_cases:
            top = similar_cases[0]
            sim_ctx = (
                f"Closest historical case {top['similar_case_id']} ({top['bank']} {top['masked_account_id']}) "
                f"has {top['similarity_percent']}% structural similarity (outcome: {top['human_review_status']}). "
                "Similarity is contextual only and does not prove a shared network."
            )

        if tier in ("CRITICAL", "HIGH"):
            next_step = (
                "Escalate to senior SOC investigator for KYC/source-of-funds verification and manual "
                "approval of restriction or lien retention."
            )
        elif tier == "MEDIUM":
            next_step = (
                "Maintain active behavioural monitoring and review next 24h cross-bank velocity before any enforcement."
            )
        else:
            next_step = "Keep under routine baseline observation; no restrictive enforcement warranted."

        assessment = (
            f"Consolidated multi-agent review for {evidence['masked_account_id']} ({evidence['bank']}) indicates "
            f"{tier} suspicion (peak score {peak:.1f}/100; XGBoost={max_xgb:.1f}, Behaviour={beh_score:.1f}, "
            f"GATv2={gatv2.get('classification', 'UNKNOWN')}). Audit status: {audit_out.audit_status}."
        )
        return LeadInvestigatorOutput(
            case_assessment=assessment,
            suspicion_tier=tier,
            confirmed_fraud=False,
            key_evidence_points=key_pts[:6],
            model_vs_fact_distinction=(
                "ML model outputs (XGBoost, GATv2, EdgeGAE, Q-learning) represent risk indicators only; "
                "verified facts derive strictly from PostgreSQL ledger rows and graph edges."
            ),
            disagreements_or_gaps=audit_out.conflicting_findings + audit_out.missing_information,
            similar_case_context=sim_ctx,
            recommended_next_step=next_step,
        )

    sys_prompt = (
        "You are the Lead Investigator Agent coordinating a financial-security investigation. "
        "Synthesize specialist outputs, respect Evidence Auditor findings, incorporate historical memory context "
        "without treating similarity as proof, and NEVER mark confirmed_fraud=true."
    )
    user_prompt = json.dumps(
        {
            "case_id": case_id,
            "iteration": iteration,
            "masked_account_id": evidence["masked_account_id"],
            "transaction_analyst": tx_out.model_dump(),
            "graph_investigator": graph_out.model_dump(),
            "behaviour_analyst": beh_out.model_dump(),
            "evidence_auditor": audit_out.model_dump(),
            "similar_historical_cases": similar_cases[:3],
        }
    )
    out, mode = GLOBAL_GEMINI_CLIENT.generate_structured(
        sys_prompt, user_prompt, LeadInvestigatorOutput, _fallback
    )
    out.confirmed_fraud = False  # Hard safety invariant
    refs = [f"tier:{out.suspicion_tier}", f"similar_cases:{len(similar_cases)}"]
    elapsed = int((time.perf_counter() - t0) * 1000)
    return out, refs, elapsed, mode
