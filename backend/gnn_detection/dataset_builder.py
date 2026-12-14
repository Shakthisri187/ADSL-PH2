"""
GNN Dataset Builder.
Converts the live NetworkX transaction graph into PyTorch Geometric Data objects
for GNN training, validation, and testing.

Stage B-4 Enhancements:
  - Rolling cumulative historical graph construction (55% / 70% / 85% / 100%).
  - Strict prediction-time feature isolation (features strictly <= prediction cutoff;
    labels from subsequent cumulative outcome horizon).
  - Clean graph reconstruction from exact deterministic transaction slices
    (equal-timestamp boundary protection and zero edge/attribute inheritance).
  - Strict duplicate transaction_id validation across chronological stream.
  - Point-in-time risk_assessments hydration bounded by both eligible_tx_ids and cutoff_ts.
  - Training-only normalization fitting (compute_training_norm_params on G_feat^train)
    and frozen application to validation, test, and deterministic training ego-subgraphs.
"""

import json
import math
import os
import random
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import torch
from torch_geometric.data import Data

from network_monitoring.graph_engine import (
    TransactionNetworkGraph,
    _parse_strict_bool,
    _parse_strict_timestamp,
)

from .config import (
    DATASET_SPLITS,
    EDGE_FEATURE_DIM,
    LABEL_MULE,
    LABEL_NORMAL,
    LABEL_SUSPICIOUS,
    NODE_FEATURE_DIM,
    NUM_CLASSES,
    SCALER_PATH_V2,
)
from .graph_features import build_pyg_tensors_from_graph, compute_training_norm_params
from .labels import generate_labels, get_label_distribution

BANK_PRIORITY: Dict[str, int] = {"SBI": 1, "AXIS": 2, "IOB": 3}


def _parse_tx_timestamp(ts_val: Any) -> Tuple[datetime, str]:
    """Parses transaction timestamp strictly; falls back to datetime.min only if None."""
    if ts_val is None:
        return datetime.min, datetime.min.isoformat()
    dt = _parse_strict_timestamp(ts_val, field_name="transaction_timestamp")
    return dt, dt.isoformat()


def _extract_chronological_transactions(graph: nx.DiGraph) -> List[Dict[str, Any]]:
    """
    Extracts all individual transactions from graph, validates global uniqueness
    of transaction_id (raising ValueError on duplicates or empty IDs), and sorts
    deterministically by (timestamp_dt, transaction_id, sender_account_id, receiver_account_id).
    """
    extracted: List[Dict[str, Any]] = []
    seen_tx_ids: Dict[str, Tuple[str, str, str]] = {}

    for u, v, d in graph.edges(data=True):
        u_bank = str(graph.nodes[u].get("bank", "SBI")) if graph.has_node(u) else "SBI"
        v_bank = str(graph.nodes[v].get("bank", "SBI")) if graph.has_node(v) else "SBI"
        tx_recs = d.get("tx_records")

        if isinstance(tx_recs, list) and len(tx_recs) > 0:
            for r in tx_recs:
                tx_id = str(r.get("transaction_id", "")).strip()
                if not tx_id:
                    raise ValueError(
                        f"Missing or empty transaction_id in tx_records on edge ({u} -> {v})."
                    )
                sender = str(r.get("sender_account_id") or r.get("sender") or u).strip()
                receiver = str(r.get("receiver_account_id") or r.get("receiver") or v).strip()
                ts_raw = r.get("timestamp", r.get("transaction_timestamp"))
                ts_dt, ts_iso = _parse_tx_timestamp(ts_raw)

                sig = (sender, receiver, ts_iso)
                if tx_id in seen_tx_ids:
                    raise ValueError(
                        f"Duplicate transaction_id '{tx_id}' detected in chronological transaction "
                        f"stream: first seen as {seen_tx_ids[tx_id]}, duplicate seen as {sig}."
                    )
                seen_tx_ids[tx_id] = sig

                extracted.append({
                    "transaction_id": tx_id,
                    "sender_account_id": sender,
                    "receiver_account_id": receiver,
                    "sender_bank": str(r.get("sender_bank") or u_bank),
                    "receiver_bank": str(r.get("receiver_bank") or v_bank),
                    "amount": float(r.get("amount", 0.0) or 0.0),
                    "transaction_type": str(r.get("transaction_type") or d.get("transaction_type") or "UPI"),
                    "transaction_timestamp": ts_dt,
                    "timestamp_dt": ts_dt,
                    "timestamp_iso": ts_iso,
                    "recipient_is_new": _parse_strict_bool(
                        r.get("recipient_is_new", False), field_name="recipient_is_new"
                    ),
                    "transaction_status": str(r.get("status") or r.get("transaction_status") or "COMPLETED"),
                })
        else:
            tx_id = str(d.get("transaction_id", "")).strip()
            if not tx_id:
                raise ValueError(
                    f"Missing or empty transaction_id on single-record edge ({u} -> {v})."
                )
            sender = str(u).strip()
            receiver = str(v).strip()
            ts_raw = d.get("timestamp", d.get("transaction_timestamp"))
            ts_dt, ts_iso = _parse_tx_timestamp(ts_raw)

            sig = (sender, receiver, ts_iso)
            if tx_id in seen_tx_ids:
                raise ValueError(
                    f"Duplicate transaction_id '{tx_id}' detected across graph edges: "
                    f"first seen as {seen_tx_ids[tx_id]}, duplicate seen as {sig}."
                )
            seen_tx_ids[tx_id] = sig

            extracted.append({
                "transaction_id": tx_id,
                "sender_account_id": sender,
                "receiver_account_id": receiver,
                "sender_bank": str(d.get("sender_bank") or u_bank),
                "receiver_bank": str(d.get("receiver_bank") or v_bank),
                "amount": float(d.get("amount", 0.0) or 0.0),
                "transaction_type": str(d.get("transaction_type") or "UPI"),
                "transaction_timestamp": ts_dt,
                "timestamp_dt": ts_dt,
                "timestamp_iso": ts_iso,
                "recipient_is_new": _parse_strict_bool(
                    d.get("recipient_is_new", False), field_name="recipient_is_new"
                ),
                "transaction_status": str(d.get("status") or d.get("transaction_status") or "COMPLETED"),
            })

    extracted.sort(
        key=lambda item: (
            item["timestamp_dt"],
            item["transaction_id"],
            item["sender_account_id"],
            item["receiver_account_id"],
        )
    )
    return extracted


def _build_graph_from_transactions(
    tx_slice: List[Dict[str, Any]],
    base_graph: Optional[nx.DiGraph] = None,
) -> nx.DiGraph:
    """
    Cleanly reconstructs a NetworkX DiGraph strictly from tx_slice using a fresh
    TransactionNetworkGraph instance.
    - Retains ONLY account nodes referenced in tx_slice and their non-transaction
      metadata (bank, account-level is_monitored) from base_graph.
    - Removes all existing transaction edges, tx_records, aggregated edge values,
      and node risk/propagated_risk fields from base_graph.
    - Validates that transaction_ids in tx_slice are globally unique (no silent set collapse).
    """
    seen_slice_ids: Set[str] = set()
    for r in tx_slice:
        tx_id = str(r.get("transaction_id", "")).strip()
        if not tx_id:
            raise ValueError("Transaction in tx_slice is missing a non-empty transaction_id.")
        if tx_id in seen_slice_ids:
            raise ValueError(
                f"Duplicate transaction_id '{tx_id}' detected in tx_slice passed to "
                f"_build_graph_from_transactions()."
            )
        seen_slice_ids.add(tx_id)

    tg = TransactionNetworkGraph()

    # Add sanitized account nodes for endpoints in tx_slice
    for r in tx_slice:
        u = str(r["sender_account_id"]).strip()
        v = str(r["receiver_account_id"]).strip()
        u_bank = str(r.get("sender_bank") or "SBI")
        v_bank = str(r.get("receiver_bank") or "SBI")

        if base_graph is not None and base_graph.has_node(u):
            u_bank = str(base_graph.nodes[u].get("bank", u_bank))
        if base_graph is not None and base_graph.has_node(v):
            v_bank = str(base_graph.nodes[v].get("bank", v_bank))

        tg.add_account_node(u, u_bank, risk_score=0.0, propagated_risk=0.0)
        tg.add_account_node(v, v_bank, risk_score=0.0, propagated_risk=0.0)

        if base_graph is not None:
            if base_graph.has_node(u) and bool(base_graph.nodes[u].get("is_monitored", False)):
                tg.set_account_monitoring(u, True)
            if base_graph.has_node(v) and bool(base_graph.nodes[v].get("is_monitored", False)):
                tg.set_account_monitoring(v, True)

        tg.add_transaction_edge(
            {
                "transaction_id": str(r["transaction_id"]).strip(),
                "sender_account_id": u,
                "receiver_account_id": v,
                "sender_bank": u_bank,
                "receiver_bank": v_bank,
                "amount": float(r.get("amount", 0.0) or 0.0),
                "transaction_type": str(r.get("transaction_type") or "UPI"),
                "transaction_timestamp": r.get("timestamp_dt") or r.get("transaction_timestamp"),
                "recipient_is_new": _parse_strict_bool(
                    r.get("recipient_is_new", False), field_name="recipient_is_new"
                ),
                "transaction_status": str(r.get("transaction_status") or r.get("status") or "COMPLETED"),
            },
            strict_dedup=True,
        )

    if set(tg.transactions_by_id.keys()) != seen_slice_ids:
        raise RuntimeError(
            "Reconstructed graph transaction ID set does not match supplied tx_slice."
        )

    return tg.graph


def _validate_assessment_row(
    row: Tuple[Any, ...],
    expected_bank: str,
) -> Dict[str, Any]:
    """
    Explicitly validates a risk_assessments row:
    (assessment_id, transaction_id, account_id, bank_name, role, final_risk_score, assessment_timestamp)
    Raises ValueError on NULL/empty/malformed fields, NaN/Inf/out-of-range scores,
    invalid roles, or bank_name mismatches.
    """
    if len(row) < 7:
        raise ValueError(f"Expected 7 columns in risk_assessments row, got {len(row)}.")

    raw_aid, raw_txid, raw_acc, raw_bank, raw_role, raw_score, raw_ts = row[:7]

    if raw_aid is None or isinstance(raw_aid, bool) or str(raw_aid).strip() == "":
        raise ValueError(f"Invalid or NULL assessment_id: {raw_aid!r}")
    assessment_id = str(raw_aid).strip()

    tx_id = "" if raw_txid is None else str(raw_txid).strip()
    if not tx_id:
        raise ValueError(f"NULL or empty transaction_id in assessment {assessment_id}")

    acc_id = "" if raw_acc is None else str(raw_acc).strip()
    if not acc_id:
        raise ValueError(f"NULL or empty account_id in assessment {assessment_id}")

    bank_str = "" if raw_bank is None else str(raw_bank).strip().upper()
    if not bank_str or bank_str != expected_bank.strip().upper():
        raise ValueError(
            f"Bank mismatch in assessment {assessment_id}: row bank_name={raw_bank!r}, "
            f"expected={expected_bank!r}"
        )

    role_str = "" if raw_role is None else str(raw_role).strip().upper()
    if role_str not in {"SENDER", "RECEIVER"}:
        raise ValueError(f"Invalid role {raw_role!r} in assessment {assessment_id}")

    if raw_score is None or isinstance(raw_score, bool):
        raise ValueError(f"NULL or boolean final_risk_score in assessment {assessment_id}")
    try:
        score = float(raw_score)
    except Exception as exc:
        raise ValueError(
            f"Non-numeric final_risk_score {raw_score!r} in assessment {assessment_id}"
        ) from exc
    if math.isnan(score) or math.isinf(score) or score < 0.0 or score > 100.0:
        raise ValueError(
            f"Out-of-range or non-finite final_risk_score {score!r} in assessment {assessment_id}"
        )

    if raw_ts is None:
        raise ValueError(f"NULL assessment_timestamp in assessment {assessment_id}")
    ts_dt = _parse_strict_timestamp(raw_ts, field_name="assessment_timestamp")
    ts_iso = ts_dt.isoformat()

    return {
        "assessment_id": assessment_id,
        "transaction_id": tx_id,
        "account_id": acc_id,
        "bank_name": bank_str,
        "role": role_str,
        "final_risk_score": score,
        "assessment_ts": ts_dt,
        "assessment_ts_iso": ts_iso,
    }


def _hydrate_snapshot_risk_scores(
    snapshot_graph: nx.DiGraph,
    eligible_tx_ids: Set[str],
    cutoff_ts: Optional[datetime],
    tx_order: Optional[Dict[str, int]] = None,
    custom_rows_by_bank: Optional[Dict[str, List[Tuple[Any, ...]]]] = None,
) -> Dict[str, Any]:
    """
    Hydrates point-in-time account risk_score onto snapshot_graph nodes.
    Enforces BOTH:
      1. row.transaction_id in eligible_tx_ids (exact slice membership)
      2. row.assessment_timestamp <= cutoff_ts (no future assessment leakage)

    Validates all fetched rows in Python (never filtering NULL timestamps silently in SQL)
    and selects the latest eligible assessment per account using the globally deterministic
    tie-breaker:
      (tx_order[tx_id], assessment_ts, 1 if role == "SENDER" else 0, BANK_PRIORITY[bank], assessment_id)
    """
    if not isinstance(eligible_tx_ids, set):
        raise ValueError("eligible_tx_ids must be a set of unique transaction IDs.")

    tx_order_map = tx_order or {}
    tx_id_list = sorted(eligible_tx_ids)

    rows_by_bank: Dict[str, List[Tuple[Any, ...]]] = {}
    if custom_rows_by_bank is not None:
        rows_by_bank = custom_rows_by_bank
    elif tx_id_list:
        try:
            from simulator.db_connection import BANK_NAMES, get_bank_connection
            for b_name in BANK_NAMES:
                conn = get_bank_connection(b_name)
                cur = conn.cursor()
                cur.execute(
                    "SELECT assessment_id, transaction_id, account_id, bank_name, role, "
                    "final_risk_score, assessment_timestamp "
                    "FROM risk_assessments WHERE transaction_id = ANY(%s)",
                    (tx_id_list,),
                )
                rows_by_bank[b_name] = cur.fetchall()
                cur.close()
                conn.close()
        except Exception as exc:
            rows_by_bank = {}

    total_fetched = sum(len(v) for v in rows_by_bank.values())
    eligible_count = 0
    excluded_post_cutoff = 0
    excluded_ineligible_tx = 0

    best_for_account: Dict[str, Tuple[Tuple[int, datetime, int, int, str], float]] = {}

    for b_name, rows in rows_by_bank.items():
        for raw_row in rows:
            parsed = _validate_assessment_row(raw_row, expected_bank=b_name)
            tx_id = parsed["transaction_id"]
            a_ts = parsed["assessment_ts"]

            if tx_id not in eligible_tx_ids:
                excluded_ineligible_tx += 1
                continue

            if cutoff_ts is not None and a_ts > cutoff_ts:
                excluded_post_cutoff += 1
                continue

            eligible_count += 1
            acc_id = parsed["account_id"]
            if not snapshot_graph.has_node(acc_id):
                continue

            sort_key = (
                int(tx_order_map.get(tx_id, -1)),
                a_ts,
                1 if parsed["role"] == "SENDER" else 0,
                int(BANK_PRIORITY.get(parsed["bank_name"], 99)),
                str(parsed["assessment_id"]),
            )
            prev = best_for_account.get(acc_id)
            if prev is None or sort_key > prev[0]:
                best_for_account[acc_id] = (sort_key, parsed["final_risk_score"])

    # If rows were fetched (or custom_rows_by_bank was provided), reset all nodes to 0.0
    # and apply only the hydrated point-in-time scores.
    if total_fetched > 0 or custom_rows_by_bank is not None:
        for n in snapshot_graph.nodes():
            snapshot_graph.nodes[n]["risk_score"] = 0.0
        for acc_id, (_, score) in best_for_account.items():
            snapshot_graph.nodes[acc_id]["risk_score"] = round(float(score), 2)

    return {
        "eligible_tx_count": len(eligible_tx_ids),
        "cutoff_timestamp": cutoff_ts.isoformat() if isinstance(cutoff_ts, datetime) else None,
        "rows_fetched": total_fetched,
        "rows_eligible": eligible_count,
        "rows_excluded_post_cutoff": excluded_post_cutoff,
        "rows_excluded_ineligible_tx": excluded_ineligible_tx,
        "accounts_hydrated": len(best_for_account),
    }


def _nx_to_pyg_data(
    graph: nx.DiGraph,
    labels: Optional[Dict[str, int]] = None,
    norm_params: Optional[Dict[str, float]] = None,
    deduplicate_ancestors: bool = True,
    eval_nodes: Optional[Set[str]] = None,
    pre_cutoff_labels: Optional[Dict[str, int]] = None,
) -> Optional[Data]:
    """
    Converts a NetworkX DiGraph to a torch_geometric.data.Data object.
    If labels is None, generates them from topology.
    Returns None if graph has fewer than 2 nodes.
    """
    if graph.number_of_nodes() < 2:
        return None

    tensors = build_pyg_tensors_from_graph(
        graph,
        norm_params=norm_params,
        deduplicate_ancestors=deduplicate_ancestors,
        max_cycles_per_scc=None,
        max_scc_seconds=None,
        cycle_mode="per_node_bfs",
        canonical_order=True,
    )
    num_nodes = tensors["num_nodes"]
    node_mapping = tensors["node_mapping"]

    if num_nodes < 2:
        return None

    if labels is None:
        labels = generate_labels(graph)

    y_list: List[int] = []
    eval_mask_list: List[bool] = []
    transition_mask_list: List[bool] = []

    for idx in range(num_nodes):
        account_id = node_mapping[idx]
        lbl = int(labels.get(account_id, LABEL_NORMAL))
        y_list.append(lbl)

        is_in_eval = True if eval_nodes is None else (account_id in eval_nodes)
        eval_mask_list.append(bool(is_in_eval))

        if pre_cutoff_labels is not None:
            pre_lbl = int(pre_cutoff_labels.get(account_id, LABEL_NORMAL))
            is_transition = bool(is_in_eval and (pre_lbl != lbl))
        else:
            is_transition = False
        transition_mask_list.append(is_transition)

    # Node features tensor [N, 22]
    x = torch.tensor(tensors["x"], dtype=torch.float)

    # Edge index tensor [2, E]
    ei = tensors["edge_index"]
    if not ei[0]:
        idx_list = list(range(num_nodes))
        edge_index = torch.tensor([idx_list, idx_list], dtype=torch.long)
        edge_attr = torch.zeros((num_nodes, EDGE_FEATURE_DIM), dtype=torch.float)
    else:
        edge_index = torch.tensor(ei, dtype=torch.long)
        edge_attr = torch.tensor(tensors["edge_attr"], dtype=torch.float)

    y = torch.tensor(y_list, dtype=torch.long)
    eval_mask = torch.tensor(eval_mask_list, dtype=torch.bool)
    transition_eval_mask = torch.tensor(transition_mask_list, dtype=torch.bool)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        num_nodes=num_nodes,
    )
    data.node_mapping = node_mapping
    data.eval_mask = eval_mask
    data.transition_eval_mask = transition_eval_mask
    data.norm_mode = tensors.get("norm_mode", "graph_local_fallback")
    data.norm_params_used = tensors.get("norm_params_used", {})
    return data


def _build_rolling_temporal_splits(
    graph: nx.DiGraph,
    train_feat_ratio: float = 0.55,
    train_ratio: float = DATASET_SPLITS["train"],
    val_ratio: float = DATASET_SPLITS["val"],
    hydrate_risk: bool = True,
) -> Dict[str, Any]:
    """
    Constructs the rolling cumulative historical feature graphs and subsequent
    outcome graphs across the 55% / 70% / 85% / 100% horizons:
      - Train:      G_feat^train = T[0 : N_55], G_outcome^train = T[0 : N_70], obs = T[N_55 : N_70]
      - Validation: G_feat^val   = T[0 : N_70], G_outcome^val   = T[0 : N_85], obs = T[N_70 : N_85]
      - Test:       G_feat^test  = T[0 : N_85], G_outcome^test  = T[0 : M],    obs = T[N_85 : M]
    """
    tx_list = _extract_chronological_transactions(graph)
    m_total = len(tx_list)

    if m_total < 8:
        g_clean = _build_graph_from_transactions(tx_list, base_graph=graph) if m_total > 0 else graph.copy()
        lbls = generate_labels(g_clean)
        all_nodes = set(g_clean.nodes())
        return {
            "g_feat_train": g_clean,
            "g_feat_val": g_clean,
            "g_feat_test": g_clean,
            "g_out_train": g_clean,
            "g_out_val": g_clean,
            "g_out_test": g_clean,
            "train_labels": lbls,
            "val_labels": lbls,
            "test_labels": lbls,
            "train_pre_labels": lbls,
            "val_pre_labels": lbls,
            "test_pre_labels": lbls,
            "train_eval_nodes": all_nodes,
            "val_eval_nodes": all_nodes,
            "test_eval_nodes": all_nodes,
            "diagnostics": {
                "total_transactions": m_total,
                "label_source": "topology_heuristic_proxy_future_horizon",
            },
        }

    tx_order = {r["transaction_id"]: idx for idx, r in enumerate(tx_list)}

    n55 = max(1, int(m_total * train_feat_ratio))
    n70 = max(n55 + 1, int(m_total * train_ratio))
    n85 = max(n70 + 1, int(m_total * (train_ratio + val_ratio)))
    n85 = min(n85, m_total - 1)

    # Exact index-based slices (equal-timestamp boundary protection)
    train_ctx_txs = tx_list[:n55]
    train_obs_txs = tx_list[n55:n70]
    train_out_txs = tx_list[:n70]

    val_ctx_txs = tx_list[:n70]
    val_obs_txs = tx_list[n70:n85]
    val_out_txs = tx_list[:n85]

    test_ctx_txs = tx_list[:n85]
    test_obs_txs = tx_list[n85:]
    test_out_txs = tx_list[:]

    # Prediction cutoff timestamps
    t_55 = train_ctx_txs[-1]["timestamp_dt"]
    t_70 = val_ctx_txs[-1]["timestamp_dt"]
    t_85 = test_ctx_txs[-1]["timestamp_dt"]
    t_100 = test_out_txs[-1]["timestamp_dt"]

    # Clean reconstruction of outcome graphs (before risk hydration) for topology labels
    g_out_train = _build_graph_from_transactions(train_out_txs, base_graph=graph)
    g_out_val = _build_graph_from_transactions(val_out_txs, base_graph=graph)
    g_out_test = _build_graph_from_transactions(test_out_txs, base_graph=graph)

    train_labels = generate_labels(g_out_train)
    val_labels = generate_labels(g_out_val)
    test_labels = generate_labels(g_out_test)

    # Clean reconstruction of prediction-time feature graphs
    g_feat_train = _build_graph_from_transactions(train_ctx_txs, base_graph=graph)
    g_feat_val = _build_graph_from_transactions(val_ctx_txs, base_graph=graph)
    g_feat_test = _build_graph_from_transactions(test_ctx_txs, base_graph=graph)

    train_pre_labels = generate_labels(g_feat_train)
    val_pre_labels = generate_labels(g_feat_val)
    test_pre_labels = generate_labels(g_feat_test)

    # Hydrate point-in-time risk scores strictly up to each prediction cutoff
    train_ctx_ids = {r["transaction_id"] for r in train_ctx_txs}
    val_ctx_ids = {r["transaction_id"] for r in val_ctx_txs}
    test_ctx_ids = {r["transaction_id"] for r in test_ctx_txs}

    if hydrate_risk:
        risk_diag_train = _hydrate_snapshot_risk_scores(
            g_feat_train, train_ctx_ids, t_55, tx_order=tx_order
        )
        risk_diag_val = _hydrate_snapshot_risk_scores(
            g_feat_val, val_ctx_ids, t_70, tx_order=tx_order
        )
        risk_diag_test = _hydrate_snapshot_risk_scores(
            g_feat_test, test_ctx_ids, t_85, tx_order=tx_order
        )
    else:
        risk_diag_train = {"hydrated": False}
        risk_diag_val = {"hydrated": False}
        risk_diag_test = {"hydrated": False}

    def _window_accounts(obs_slice: List[Dict[str, Any]]) -> Set[str]:
        accs: Set[str] = set()
        for r in obs_slice:
            accs.add(str(r["sender_account_id"]).strip())
            accs.add(str(r["receiver_account_id"]).strip())
        return accs

    train_obs_accounts = _window_accounts(train_obs_txs)
    val_obs_accounts = _window_accounts(val_obs_txs)
    test_obs_accounts = _window_accounts(test_obs_txs)

    train_feat_nodes = set(g_feat_train.nodes())
    val_feat_nodes = set(g_feat_val.nodes())
    test_feat_nodes = set(g_feat_test.nodes())

    train_eval_nodes = train_obs_accounts & train_feat_nodes
    val_eval_nodes = val_obs_accounts & val_feat_nodes
    test_eval_nodes = test_obs_accounts & test_feat_nodes

    diagnostics = {
        "label_source": "topology_heuristic_proxy_future_horizon",
        "label_limitation_note": (
            "Labels are derived from generate_labels() topology heuristics on the cumulative "
            "outcome graph (G_outcome) at the end of each observation window, whereas node/edge "
            "features are extracted strictly from the pre-cutoff feature graph (G_feat)."
        ),
        "total_transactions": m_total,
        "indices": {"n55": n55, "n70": n70, "n85": n85, "n100": m_total},
        "cutoffs": {
            "t_55_train_pred": t_55.isoformat(),
            "t_70_val_pred": t_70.isoformat(),
            "t_85_test_pred": t_85.isoformat(),
            "t_100_test_obs_end": t_100.isoformat(),
        },
        "train": {
            "ctx_tx_count": len(train_ctx_txs),
            "obs_tx_count": len(train_obs_txs),
            "outcome_tx_count": len(train_out_txs),
            "feat_nodes": g_feat_train.number_of_nodes(),
            "feat_edges": g_feat_train.number_of_edges(),
            "eval_mask_nodes": len(train_eval_nodes),
            "cold_start_obs_accounts": len(train_obs_accounts - train_feat_nodes),
            "risk_hydration": risk_diag_train,
        },
        "val": {
            "ctx_tx_count": len(val_ctx_txs),
            "obs_tx_count": len(val_obs_txs),
            "outcome_tx_count": len(val_out_txs),
            "feat_nodes": g_feat_val.number_of_nodes(),
            "feat_edges": g_feat_val.number_of_edges(),
            "eval_mask_nodes": len(val_eval_nodes),
            "cold_start_obs_accounts": len(val_obs_accounts - val_feat_nodes),
            "risk_hydration": risk_diag_val,
        },
        "test": {
            "ctx_tx_count": len(test_ctx_txs),
            "obs_tx_count": len(test_obs_txs),
            "outcome_tx_count": len(test_out_txs),
            "feat_nodes": g_feat_test.number_of_nodes(),
            "feat_edges": g_feat_test.number_of_edges(),
            "eval_mask_nodes": len(test_eval_nodes),
            "cold_start_obs_accounts": len(test_obs_accounts - test_feat_nodes),
            "risk_hydration": risk_diag_test,
        },
    }

    return {
        "g_feat_train": g_feat_train,
        "g_feat_val": g_feat_val,
        "g_feat_test": g_feat_test,
        "g_out_train": g_out_train,
        "g_out_val": g_out_val,
        "g_out_test": g_out_test,
        "train_labels": train_labels,
        "val_labels": val_labels,
        "test_labels": test_labels,
        "train_pre_labels": train_pre_labels,
        "val_pre_labels": val_pre_labels,
        "test_pre_labels": test_pre_labels,
        "train_eval_nodes": train_eval_nodes,
        "val_eval_nodes": val_eval_nodes,
        "test_eval_nodes": test_eval_nodes,
        "train_ctx_txs": train_ctx_txs,
        "val_ctx_txs": val_ctx_txs,
        "test_ctx_txs": test_ctx_txs,
        "train_obs_txs": train_obs_txs,
        "val_obs_txs": val_obs_txs,
        "test_obs_txs": test_obs_txs,
        "diagnostics": diagnostics,
    }


def _split_by_time(
    graph: nx.DiGraph,
    train_ratio: float = DATASET_SPLITS["train"],
    val_ratio: float = DATASET_SPLITS["val"],
    hydrate_risk: bool = False,
) -> Tuple[nx.DiGraph, nx.DiGraph, nx.DiGraph]:
    """
    Returns the cumulative prediction-time feature graphs (g_feat_train, g_feat_val, g_feat_test)
    built cleanly from exact historical transaction slices (55% / 70% / 85%).
    """
    splits = _build_rolling_temporal_splits(
        graph,
        train_feat_ratio=0.55,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        hydrate_risk=hydrate_risk,
    )
    return splits["g_feat_train"], splits["g_feat_val"], splits["g_feat_test"]


def _slice_subgraph_from_parent_data(
    parent_data: Data,
    visited_sorted: List[str],
    acc_to_parent_idx: Dict[str, int],
) -> Optional[Data]:
    """
    Constructs a feature-preserving subgraph Data object by slicing node features,
    labels, masks, and induced edges/edge_attr directly from parent_data (train_data).
    Guarantees that subgraph nodes retain their exact full-training-graph 22-dim
    feature vectors without recomputing degree-collapsed subgraph features.
    """
    p_indices: List[int] = [
        acc_to_parent_idx[acc]
        for acc in visited_sorted
        if acc in acc_to_parent_idx
    ]
    n_sub = len(p_indices)
    if n_sub < 2:
        return None

    sub_node_mapping: Dict[int, str] = {
        int(sub_i): str(parent_data.node_mapping[p_idx])
        for sub_i, p_idx in enumerate(p_indices)
    }
    p_to_sub: Dict[int, int] = {
        int(p_idx): int(sub_i)
        for sub_i, p_idx in enumerate(p_indices)
    }

    idx_tensor = torch.tensor(p_indices, dtype=torch.long)
    sub_x = parent_data.x[idx_tensor].clone()
    sub_y = parent_data.y[idx_tensor].clone()

    if getattr(parent_data, "eval_mask", None) is not None:
        sub_eval_mask = parent_data.eval_mask[idx_tensor].clone()
    else:
        sub_eval_mask = torch.ones(n_sub, dtype=torch.bool)

    if getattr(parent_data, "transition_eval_mask", None) is not None:
        sub_transition_mask = parent_data.transition_eval_mask[idx_tensor].clone()
    else:
        sub_transition_mask = torch.zeros(n_sub, dtype=torch.bool)

    parent_ei = parent_data.edge_index
    parent_ea = parent_data.edge_attr
    num_parent_edges = int(parent_ei.size(1))

    selected_edge_positions: List[int] = []
    sub_src: List[int] = []
    sub_dst: List[int] = []

    for pos in range(num_parent_edges):
        u_p = int(parent_ei[0, pos].item())
        v_p = int(parent_ei[1, pos].item())
        if u_p in p_to_sub and v_p in p_to_sub:
            selected_edge_positions.append(pos)
            sub_src.append(p_to_sub[u_p])
            sub_dst.append(p_to_sub[v_p])

    if selected_edge_positions:
        sub_edge_index = torch.tensor([sub_src, sub_dst], dtype=torch.long)
        edge_pos_tensor = torch.tensor(selected_edge_positions, dtype=torch.long)
        sub_edge_attr = parent_ea[edge_pos_tensor].clone()
    else:
        idx_list = list(range(n_sub))
        sub_edge_index = torch.tensor([idx_list, idx_list], dtype=torch.long)
        sub_edge_attr = torch.zeros((n_sub, EDGE_FEATURE_DIM), dtype=torch.float)

    sub_data = Data(
        x=sub_x,
        edge_index=sub_edge_index,
        edge_attr=sub_edge_attr,
        y=sub_y,
        num_nodes=n_sub,
    )
    sub_data.node_mapping = sub_node_mapping
    sub_data.eval_mask = sub_eval_mask
    sub_data.transition_eval_mask = sub_transition_mask
    sub_data.norm_mode = getattr(parent_data, "norm_mode", "training_fitted")
    sub_data.norm_params_used = dict(getattr(parent_data, "norm_params_used", {}))
    return sub_data


def _augment_with_subgraphs(
    graph: nx.DiGraph,
    labels: Dict[str, int],
    num_subgraphs: int = 20,
    min_nodes: int = 10,
    max_nodes: int = 80,
    norm_params: Optional[Dict[str, float]] = None,
    seed: int = 42,
    parent_data: Optional[Data] = None,
) -> List[Data]:
    """
    Creates multiple training Data objects by sampling deterministic ego-subgraphs
    exclusively from the training feature graph.
    When parent_data (train_data) is provided, slices pre-computed node features,
    edge_attr, labels, and eval_mask directly from parent_data so subgraph nodes
    retain their true full-graph topological features.
    """
    all_nodes = sorted(graph.nodes())
    if len(all_nodes) < min_nodes:
        return []

    acc_to_parent_idx: Optional[Dict[str, int]] = None
    if parent_data is not None and getattr(parent_data, "node_mapping", None) is not None:
        acc_to_parent_idx = {
            str(acc_id): int(p_idx)
            for p_idx, acc_id in parent_data.node_mapping.items()
        }
        if len(acc_to_parent_idx) != int(parent_data.num_nodes):
            raise ValueError(
                f"parent_data.node_mapping size ({len(acc_to_parent_idx)}) does not match "
                f"parent_data.num_nodes ({parent_data.num_nodes})."
            )

    rng = random.Random(seed)
    mule_nodes = [n for n in all_nodes if labels.get(n, 0) == LABEL_MULE]

    aug_data_list: List[Data] = []
    for _ in range(num_subgraphs):
        if mule_nodes and rng.random() < 0.5:
            seed_node = rng.choice(mule_nodes)
        else:
            seed_node = rng.choice(all_nodes)

        visited = {seed_node}
        current_layer = [seed_node]
        for _ in range(3):
            next_layer_set: Set[str] = set()
            for n in current_layer:
                next_layer_set.update(graph.successors(n))
                next_layer_set.update(graph.predecessors(n))
            next_layer_set -= visited
            next_layer = sorted(next_layer_set)
            visited.update(next_layer)
            current_layer = next_layer
            if len(visited) >= max_nodes or not current_layer:
                break

        if len(visited) < 3:
            continue

        visited_sorted = sorted(visited)
        if len(visited_sorted) > max_nodes:
            visited_sorted = visited_sorted[:max_nodes]

        if parent_data is not None and acc_to_parent_idx is not None:
            data = _slice_subgraph_from_parent_data(
                parent_data=parent_data,
                visited_sorted=visited_sorted,
                acc_to_parent_idx=acc_to_parent_idx,
            )
        else:
            sub = graph.subgraph(visited_sorted).copy()
            sub_labels = {n: labels.get(n, LABEL_NORMAL) for n in sub.nodes()}
            data = _nx_to_pyg_data(
                sub,
                labels=sub_labels,
                norm_params=norm_params,
            )

        if data is not None:
            aug_data_list.append(data)

    return aug_data_list


def build_dataset(
    graph: Optional[nx.DiGraph] = None,
    save_scaler_path: Optional[str] = SCALER_PATH_V2,
    hydrate_risk: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Main dataset builder (Stage B-4 V2).

    1. Uses the provided graph (or hydrates from PostgreSQL).
    2. Builds rolling cumulative historical feature graphs (55% / 70% / 85%) and
       cumulative outcome graphs (70% / 85% / 100%) with strict prediction-time isolation.
    3. Fits normalization parameters exclusively on G_feat^train (55% slice).
    4. Applies frozen training normalization parameters to train, val, test, and aug_data.
    5. Persists normalization parameters to save_scaler_path (SCALER_PATH_V2).
    """
    if graph is None:
        from network_monitoring.graph_engine import GLOBAL_NETWORK_GRAPH
        graph = GLOBAL_NETWORK_GRAPH.graph

    if graph.number_of_nodes() < 4:
        try:
            from simulator.db_connection import BANK_NAMES, get_bank_connection
            from network_monitoring.graph_engine import GLOBAL_NETWORK_GRAPH
            for b_name in BANK_NAMES:
                try:
                    conn = get_bank_connection(b_name)
                    cur = conn.cursor()
                    cur.execute(
                        "SELECT transaction_id, sender_account_id, receiver_account_id, "
                        "sender_bank, receiver_bank, amount, transaction_type, "
                        "transaction_timestamp, recipient_is_new, transaction_status "
                        "FROM transactions ORDER BY transaction_timestamp DESC LIMIT 10000"
                    )
                    rows = cur.fetchall()
                    for r in rows:
                        GLOBAL_NETWORK_GRAPH.add_account_node(r[1], r[3] or b_name)
                        GLOBAL_NETWORK_GRAPH.add_account_node(r[2], r[4] or b_name)
                        GLOBAL_NETWORK_GRAPH.add_transaction_edge({
                            "transaction_id": str(r[0]),
                            "sender_account_id": str(r[1]),
                            "receiver_account_id": str(r[2]),
                            "sender_bank": str(r[3] or b_name),
                            "receiver_bank": str(r[4] or b_name),
                            "amount": float(r[5] or 1000),
                            "transaction_type": str(r[6] or "TRANSFER"),
                            "transaction_timestamp": r[7].isoformat() if hasattr(r[7], "isoformat") else str(r[7]),
                            "recipient_is_new": bool(r[8]),
                            "transaction_status": str(r[9] or "COMPLETED"),
                        })
                    cur.close()
                    conn.close()
                except Exception as inner_e:
                    print(f"[GNN Dataset] DB hydration for {b_name} error: {inner_e}")
            graph = GLOBAL_NETWORK_GRAPH.graph
        except Exception as e:
            print(f"[GNN Dataset] DB hydration error: {e}")

    if graph.number_of_nodes() < 4:
        print("[GNN Dataset] Graph too small — need at least 4 nodes for training.")
        return {
            "train_data": None,
            "val_data": None,
            "test_data": None,
            "aug_data": [],
            "full_labels": {},
            "label_dist": {},
            "num_nodes": 0,
            "num_edges": 0,
            "norm_params": {},
            "scaler_path": None,
            "split_diagnostics": {},
        }

    print(f"[GNN Dataset] Building from graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

    # Build rolling temporal feature & outcome splits
    splits = _build_rolling_temporal_splits(
        graph,
        train_feat_ratio=0.55,
        train_ratio=DATASET_SPLITS["train"],
        val_ratio=DATASET_SPLITS["val"],
        hydrate_risk=hydrate_risk,
    )

    g_feat_train = splits["g_feat_train"]
    g_feat_val = splits["g_feat_val"]
    g_feat_test = splits["g_feat_test"]

    train_labels = splits["train_labels"]
    val_labels = splits["val_labels"]
    test_labels = splits["test_labels"]

    # Fit normalization parameters EXCLUSIVELY on G_feat^train
    norm_params = compute_training_norm_params(g_feat_train)

    if save_scaler_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_scaler_path)), exist_ok=True)
        scaler_payload = {
            "norm_params": norm_params,
            "fitted_on": "g_feat_train (T[0 : N_55])",
            "train_cutoff": splits["diagnostics"].get("cutoffs", {}).get("t_55_train_pred"),
            "train_feat_nodes": g_feat_train.number_of_nodes(),
            "train_feat_edges": g_feat_train.number_of_edges(),
        }
        with open(save_scaler_path, "w") as f:
            json.dump(scaler_payload, f, indent=2)

    # Convert feature graphs to PyG Data objects using frozen training norm_params
    train_data = (
        _nx_to_pyg_data(
            g_feat_train,
            labels={n: train_labels.get(n, LABEL_NORMAL) for n in g_feat_train.nodes()},
            norm_params=norm_params,
            eval_nodes=splits["train_eval_nodes"],
            pre_cutoff_labels=splits["train_pre_labels"],
        )
        if g_feat_train.number_of_nodes() >= 2
        else None
    )

    val_data = (
        _nx_to_pyg_data(
            g_feat_val,
            labels={n: val_labels.get(n, LABEL_NORMAL) for n in g_feat_val.nodes()},
            norm_params=norm_params,
            eval_nodes=splits["val_eval_nodes"],
            pre_cutoff_labels=splits["val_pre_labels"],
        )
        if g_feat_val.number_of_nodes() >= 2
        else None
    )

    test_data = (
        _nx_to_pyg_data(
            g_feat_test,
            labels={n: test_labels.get(n, LABEL_NORMAL) for n in g_feat_test.nodes()},
            norm_params=norm_params,
            eval_nodes=splits["test_eval_nodes"],
            pre_cutoff_labels=splits["test_pre_labels"],
        )
        if g_feat_test.number_of_nodes() >= 2
        else None
    )

    # Augment training set exclusively from G_feat^train by slicing full-graph features from train_data
    aug_data = _augment_with_subgraphs(
        g_feat_train,
        train_labels,
        num_subgraphs=30,
        min_nodes=6,
        max_nodes=100,
        norm_params=norm_params,
        seed=seed,
        parent_data=train_data,
    )
    print(f"[GNN Dataset] Augmented with {len(aug_data)} training-only subgraph samples.")

    full_labels = test_labels
    label_dist = get_label_distribution(full_labels)
    print(
        f"[GNN Dataset] Label distribution: "
        f"NORMAL={label_dist.get('NORMAL', 0)}, "
        f"SUSPICIOUS={label_dist.get('SUSPICIOUS', 0)}, "
        f"MULE={label_dist.get('MULE', 0)}"
    )

    return {
        "train_data": train_data,
        "val_data": val_data,
        "test_data": test_data,
        "aug_data": aug_data,
        "full_labels": full_labels,
        "train_labels": train_labels,
        "val_labels": val_labels,
        "test_labels": test_labels,
        "label_dist": label_dist,
        "num_nodes": graph.number_of_nodes(),
        "num_edges": graph.number_of_edges(),
        "norm_params": norm_params,
        "scaler_path": save_scaler_path,
        "split_diagnostics": splits["diagnostics"],
        "splits": splits,
    }
