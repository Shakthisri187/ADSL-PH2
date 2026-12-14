"""
PostgreSQL-Based Fraud Intelligence Memory (Feature 2).
- Stores anonymized investigation summaries, transaction characteristics,
  graph descriptors, GATv2 findings, RL actions, and human-reviewed outcomes.
- Uses Gemini text-embedding-004 when GEMINI_API_KEY is configured, and falls back
  to PostgreSQL DOUBLE PRECISION[] 16-dim structural descriptor vectors + cosine
  similarity when pgvector or Gemini API key is unavailable.
- Never stores raw PII (names, phones, raw account numbers, secrets).
"""

from __future__ import annotations

import json
import math
import uuid
from typing import Any, Dict, List, Optional, Tuple

from .evidence_tools import mask_account_id
from .llm_client import GLOBAL_GEMINI_CLIENT
from .schema import get_phase2_connection, initialize_phase2_tables

SIMILARITY_DISCLAIMER = (
    "Similarity reflects structural, behavioural, and graph-pattern resemblance across "
    "historical investigations; it is NOT proof that these accounts belong to the same criminal network."
)


def build_anonymized_memory_features(
    evidence: Dict[str, Any],
    lead_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extracts anonymized transaction profile, graph descriptors, and 16-dim structural vector."""
    acc = evidence.get("account_bundle", {}).get("account", {})
    risk_prof = evidence.get("account_bundle", {}).get("stored_risk_profile", {})
    tx_stats = evidence.get("transaction_bundle", {}).get("stats", {})
    bh_agg = evidence.get("behaviour_bundle", {}).get("aggregates", {})
    graph_b = evidence.get("graph_bundle", {})
    gatv2 = graph_b.get("gatv2", {})
    rl_decs = graph_b.get("rl_decisions", [])

    tx_cnt = max(int(tx_stats.get("total_recent_transactions", 0)), 1)
    out_cnt = max(int(tx_stats.get("outgoing_count", 0)), 1)
    xgb_score = float(tx_stats.get("max_xgboost_score", 0.0) or 0.0)
    beh_score = float(risk_prof.get("risk_score", 0.0) or 0.0)
    gnn_prob = float(gatv2.get("mule_probability", 0.0) or 0.0)
    in_deg = int(graph_b.get("in_degree", 0) or 0)
    out_deg = int(graph_b.get("out_degree", 0) or 0)
    pass_through = float(graph_b.get("provenance", {}).get("pass_through_ratio", 0.0) or 0.0)
    cross_ratio = float(tx_stats.get("cross_bank_count", 0)) / tx_cnt
    new_recip_ratio = float(tx_stats.get("new_recipient_outgoing_count", 0)) / out_cnt
    flagged_ratio = float(tx_stats.get("flagged_or_monitored_tx_count", 0)) / tx_cnt
    is_biz = 1.0 if (acc.get("account_classification") == "BUSINESS" or acc.get("account_type") == "BUSINESS") else 0.0

    descriptor_vector = [
        round(min(xgb_score / 100.0, 1.0), 4),
        round(min(beh_score / 100.0, 1.0), 4),
        round(min(max(gnn_prob, 0.0), 1.0), 4),
        round(min(in_deg / 15.0, 1.0), 4),
        round(min(out_deg / 15.0, 1.0), 4),
        round(min(pass_through / 2.0, 1.0), 4),
        round(min(cross_ratio, 1.0), 4),
        round(min(new_recip_ratio, 1.0), 4),
        round(min(float(bh_agg.get("max_tx_1h", 0)) / 10.0, 1.0), 4),
        round(min(float(bh_agg.get("total_short_dwell", 0)) / 10.0, 1.0), 4),
        round(min(float(bh_agg.get("total_amount_splits", 0)) / 10.0, 1.0), 4),
        round(min(float(bh_agg.get("total_night_tx", 0)) / 10.0, 1.0), 4),
        round(min(float(bh_agg.get("total_device_changes", 0)) / 10.0, 1.0), 4),
        round(min(float(bh_agg.get("total_location_changes", 0)) / 10.0, 1.0), 4),
        is_biz,
        round(min(flagged_ratio, 1.0), 4),
    ]

    anonymized_tx_profile = {
        "account_classification": acc.get("account_classification", "PERSONAL"),
        "account_type": acc.get("account_type", "SAVINGS"),
        "recent_tx_count": int(tx_stats.get("total_recent_transactions", 0)),
        "incoming_count": int(tx_stats.get("incoming_count", 0)),
        "outgoing_count": int(tx_stats.get("outgoing_count", 0)),
        "pass_through_ratio": round(pass_through, 3),
        "cross_bank_ratio": round(cross_ratio, 3),
        "new_recipient_ratio": round(new_recip_ratio, 3),
        "flagged_tx_ratio": round(flagged_ratio, 3),
        "max_tx_1h": int(bh_agg.get("max_tx_1h", 0)),
        "short_dwell_count": int(bh_agg.get("total_short_dwell", 0)),
        "amount_split_count": int(bh_agg.get("total_amount_splits", 0)),
        "night_tx_count": int(bh_agg.get("total_night_tx", 0)),
        "device_changes": int(bh_agg.get("total_device_changes", 0)),
        "location_changes": int(bh_agg.get("total_location_changes", 0)),
        "channels": tx_stats.get("unique_channels", []),
        "max_xgboost_score": round(xgb_score, 2),
        "behaviour_score": round(beh_score, 2),
    }

    graph_descriptors = {
        "in_degree": in_deg,
        "out_degree": out_deg,
        "subgraph_nodes": int(graph_b.get("subgraph_node_count", 0)),
        "subgraph_edges": int(graph_b.get("subgraph_edge_count", 0)),
        "connected_accounts_count": int(graph_b.get("connected_accounts_count", 0)),
        "network_pattern": gatv2.get("network_pattern", "UNKNOWN"),
        "fan_in_active": in_deg >= 3,
        "fan_out_active": out_deg >= 3,
        "rapid_pass_through": pass_through >= 0.7 and int(bh_agg.get("total_short_dwell", 0)) >= 1,
    }

    gatv2_findings = {
        "classification": gatv2.get("classification", "UNKNOWN"),
        "mule_probability": round(gnn_prob, 4),
        "gnn_risk_score": round(float(gatv2.get("gnn_risk_score", 0.0) or 0.0), 2),
        "network_pattern": gatv2.get("network_pattern", "UNKNOWN"),
    }

    rl_action = rl_decs[0]["action"] if rl_decs else "NONE"
    masked_id = evidence.get("masked_account_id") or mask_account_id(evidence.get("target_account_id", ""))
    bank = evidence.get("bank", "SBI")

    summary_text = (lead_summary or {}).get("case_assessment") or (
        f"Bank={bank}, Account={masked_id}, Classification={gatv2_findings['classification']} "
        f"(mule_prob={gnn_prob:.2f}), XGBoost={xgb_score:.1f}, Behaviour={beh_score:.1f}, "
        f"InDeg={in_deg}, OutDeg={out_deg}, PassThrough={pass_through:.2f}, "
        f"CrossBankRatio={cross_ratio:.2f}, Pattern={graph_descriptors['network_pattern']}."
    )

    return {
        "masked_account_id": masked_id,
        "bank": bank,
        "summary_text": summary_text,
        "anonymized_tx_profile": anonymized_tx_profile,
        "graph_descriptors": graph_descriptors,
        "gatv2_findings": gatv2_findings,
        "rl_action": rl_action,
        "descriptor_vector": descriptor_vector,
    }


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def _explain_similarity(
    curr_tx: Dict[str, Any],
    curr_graph: Dict[str, Any],
    curr_gatv2: Dict[str, Any],
    hist_tx: Dict[str, Any],
    hist_graph: Dict[str, Any],
    hist_gatv2: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    shared: List[str] = []
    diffs: List[str] = []

    if curr_gatv2.get("classification") == hist_gatv2.get("classification") and curr_gatv2.get("classification") != "UNKNOWN":
        shared.append(f"Matching GATv2 classification ({curr_gatv2.get('classification')})")
    elif curr_gatv2.get("classification") != hist_gatv2.get("classification"):
        diffs.append(
            f"GATv2 class differs (current: {curr_gatv2.get('classification')}, historical: {hist_gatv2.get('classification')})"
        )

    if curr_graph.get("network_pattern") == hist_graph.get("network_pattern") and curr_graph.get("network_pattern") != "UNKNOWN":
        shared.append(f"Same network pattern ({curr_graph.get('network_pattern')})")

    if curr_graph.get("fan_in_active") and hist_graph.get("fan_in_active"):
        shared.append("Both exhibit multi-sender fan-in convergence")
    if curr_graph.get("fan_out_active") and hist_graph.get("fan_out_active"):
        shared.append("Both exhibit multi-recipient fan-out dispersal")
    if curr_graph.get("rapid_pass_through") and hist_graph.get("rapid_pass_through"):
        shared.append("Both show rapid pass-through forwarding with short dwell time")

    if abs(float(curr_tx.get("cross_bank_ratio", 0)) - float(hist_tx.get("cross_bank_ratio", 0))) <= 0.25:
        shared.append(
            f"Comparable cross-bank transfer ratio (~{float(hist_tx.get('cross_bank_ratio', 0))*100:.0f}%)"
        )
    else:
        diffs.append(
            f"Cross-bank transfer ratio differs (current: {float(curr_tx.get('cross_bank_ratio', 0))*100:.0f}% vs historical: {float(hist_tx.get('cross_bank_ratio', 0))*100:.0f}%)"
        )

    c_xgb = float(curr_tx.get("max_xgboost_score", 0))
    h_xgb = float(hist_tx.get("max_xgboost_score", 0))
    if abs(c_xgb - h_xgb) <= 15.0:
        shared.append(f"Similar XGBoost risk band (current {c_xgb:.1f} vs historical {h_xgb:.1f})")
    else:
        diffs.append(f"XGBoost score gap (current {c_xgb:.1f} vs historical {h_xgb:.1f})")

    if curr_tx.get("account_classification") != hist_tx.get("account_classification"):
        diffs.append(
            f"Account type differs ({curr_tx.get('account_classification')} vs {hist_tx.get('account_classification')})"
        )

    if not shared:
        shared.append("Comparable composite behavioural & structural feature profile")
    if not diffs:
        diffs.append("Different account entities and transaction time windows")
    return shared[:5], diffs[:4]


def save_case_to_memory(
    case_id: str,
    evidence: Dict[str, Any],
    lead_summary: Optional[Dict[str, Any]] = None,
    investigation_outcome: str = "SUSPICIOUS_UNDER_REVIEW",
    human_review_status: str = "PENDING_REVIEW",
) -> str:
    """Stores or updates a completed investigation in PostgreSQL investigation_memory & investigation_embeddings."""
    initialize_phase2_tables()
    feats = build_anonymized_memory_features(evidence, lead_summary=lead_summary)
    embed_res = GLOBAL_GEMINI_CLIENT.embed_text(feats["summary_text"])
    if embed_res is not None:
        emb_vec, emb_model = embed_res
    else:
        emb_vec = feats["descriptor_vector"]
        emb_model = "structural-descriptor-v1"

    conn = get_phase2_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT memory_id FROM investigation_memory WHERE case_id = %s", (case_id,))
            existing = cur.fetchone()
            memory_id = existing[0] if existing else f"MEM_{uuid.uuid4().hex[:12].upper()}"

            if existing:
                cur.execute(
                    """
                    UPDATE investigation_memory
                    SET summary_text = %s,
                        anonymized_tx_profile = %s::jsonb,
                        graph_descriptors = %s::jsonb,
                        gatv2_findings = %s::jsonb,
                        rl_action = %s,
                        investigation_outcome = %s,
                        human_review_status = %s,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE memory_id = %s
                    """,
                    (
                        feats["summary_text"],
                        json.dumps(feats["anonymized_tx_profile"]),
                        json.dumps(feats["graph_descriptors"]),
                        json.dumps(feats["gatv2_findings"]),
                        feats["rl_action"],
                        investigation_outcome,
                        human_review_status,
                        memory_id,
                    ),
                )
            else:
                cur.execute(
                    """
                    INSERT INTO investigation_memory (
                        memory_id, case_id, masked_account_id, bank, summary_text,
                        anonymized_tx_profile, graph_descriptors, gatv2_findings,
                        rl_action, investigation_outcome, human_review_status
                    ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s)
                    """,
                    (
                        memory_id,
                        case_id,
                        feats["masked_account_id"],
                        feats["bank"],
                        feats["summary_text"],
                        json.dumps(feats["anonymized_tx_profile"]),
                        json.dumps(feats["graph_descriptors"]),
                        json.dumps(feats["gatv2_findings"]),
                        feats["rl_action"],
                        investigation_outcome,
                        human_review_status,
                    ),
                )

            cur.execute(
                """
                INSERT INTO investigation_embeddings (
                    memory_id, embedding_model, embedding_dim, embedding_vector, descriptor_vector
                ) VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (memory_id) DO UPDATE SET
                    embedding_model = EXCLUDED.embedding_model,
                    embedding_dim = EXCLUDED.embedding_dim,
                    embedding_vector = EXCLUDED.embedding_vector,
                    descriptor_vector = EXCLUDED.descriptor_vector
                """,
                (
                    memory_id,
                    emb_model,
                    len(emb_vec),
                    emb_vec,
                    feats["descriptor_vector"],
                ),
            )
        conn.commit()
        return memory_id
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def retrieve_similar_cases(
    case_id: Optional[str],
    evidence: Dict[str, Any],
    top_k: int = 5,
    persist_links: bool = True,
) -> List[Dict[str, Any]]:
    """Retrieves top-k similar historical investigation records from PostgreSQL."""
    initialize_phase2_tables()
    curr = build_anonymized_memory_features(evidence)
    embed_res = GLOBAL_GEMINI_CLIENT.embed_text(curr["summary_text"])
    curr_emb_vec = embed_res[0] if embed_res else None
    curr_emb_model = embed_res[1] if embed_res else "structural-descriptor-v1"

    conn = get_phase2_connection()
    matches: List[Dict[str, Any]] = []
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT m.memory_id, m.case_id, m.masked_account_id, m.bank, m.summary_text,
                       m.anonymized_tx_profile, m.graph_descriptors, m.gatv2_findings,
                       m.rl_action, m.investigation_outcome, m.human_review_status,
                       m.created_at, e.embedding_model, e.embedding_vector, e.descriptor_vector
                FROM investigation_memory m
                JOIN investigation_embeddings e ON m.memory_id = e.memory_id
                WHERE (%s IS NULL OR m.case_id <> %s)
                ORDER BY m.created_at DESC
                LIMIT 200
                """,
                (case_id, case_id),
            )
            rows = cur.fetchall()

        scored: List[Dict[str, Any]] = []
        for r in rows:
            (
                mem_id, hist_case_id, masked_acc, bank, summary_text,
                hist_tx, hist_graph, hist_gatv2, rl_act, outcome,
                human_status, created_at, hist_emb_model, hist_emb_vec, hist_desc_vec
            ) = r

            desc_sim = _cosine_similarity(curr["descriptor_vector"], list(hist_desc_vec or []))
            if curr_emb_vec and hist_emb_model == curr_emb_model and len(curr_emb_vec) == len(hist_emb_vec or []):
                emb_sim = _cosine_similarity(curr_emb_vec, list(hist_emb_vec))
                sim_score = round(0.55 * emb_sim + 0.45 * desc_sim, 4)
            else:
                sim_score = round(desc_sim, 4)

            shared, diffs = _explain_similarity(
                curr["anonymized_tx_profile"],
                curr["graph_descriptors"],
                curr["gatv2_findings"],
                dict(hist_tx or {}),
                dict(hist_graph or {}),
                dict(hist_gatv2 or {}),
            )

            scored.append(
                {
                    "memory_id": mem_id,
                    "similar_case_id": hist_case_id,
                    "masked_account_id": masked_acc,
                    "bank": bank,
                    "similarity_score": sim_score,
                    "similarity_percent": round(sim_score * 100.0, 1),
                    "summary_text": summary_text,
                    "shared_characteristics": shared,
                    "key_differences": diffs,
                    "gatv2_findings": dict(hist_gatv2 or {}),
                    "rl_action": rl_act,
                    "investigation_outcome": outcome,
                    "human_review_status": human_status,
                    "created_at": created_at.isoformat() if created_at else None,
                    "disclaimer": SIMILARITY_DISCLAIMER,
                }
            )

        scored.sort(key=lambda x: x["similarity_score"], reverse=True)
        matches = scored[:top_k]

        if persist_links and case_id and matches:
            with conn.cursor() as cur:
                for m in matches:
                    cur.execute(
                        """
                        INSERT INTO investigation_case_links (
                            source_case_id, similar_memory_id, similarity_score,
                            shared_characteristics, key_differences
                        ) VALUES (%s, %s, %s, %s::jsonb, %s::jsonb)
                        ON CONFLICT (source_case_id, similar_memory_id) DO UPDATE SET
                            similarity_score = EXCLUDED.similarity_score,
                            shared_characteristics = EXCLUDED.shared_characteristics,
                            key_differences = EXCLUDED.key_differences
                        """,
                        (
                            case_id,
                            m["memory_id"],
                            m["similarity_score"],
                            json.dumps(m["shared_characteristics"]),
                            json.dumps(m["key_differences"]),
                        ),
                    )
            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return matches


def update_memory_human_outcome(
    case_id: str,
    human_status: str,
    reviewer_id: str,
    notes: str = "",
) -> None:
    """Records a human review decision and updates corresponding fraud intelligence memory."""
    initialize_phase2_tables()
    conn = get_phase2_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO investigation_outcomes (case_id, human_status, reviewer_id, notes)
                VALUES (%s, %s, %s, %s)
                """,
                (case_id, human_status, reviewer_id, notes),
            )
            cur.execute(
                """
                UPDATE investigation_cases
                SET human_review_status = %s,
                    reviewed_by = %s,
                    review_notes = %s,
                    status = 'REVIEWED',
                    updated_at = CURRENT_TIMESTAMP
                WHERE case_id = %s
                """,
                (human_status, reviewer_id, notes, case_id),
            )
            cur.execute(
                """
                UPDATE investigation_memory
                SET human_review_status = %s,
                    investigation_outcome = %s,
                    updated_at = CURRENT_TIMESTAMP
                WHERE case_id = %s
                """,
                (human_status, human_status, case_id),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
