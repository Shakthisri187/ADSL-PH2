"""
ADSL V3-E3 Isolated Dataset Builder.

Wraps the accepted V2 rolling temporal splits without modifying `dataset_builder.py`
or any V2 artifacts, and appends the 20 strictly pre-cutoff temporal features to
produce [N, 42] node features and [E, 10] edge features.
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import networkx as nx
import torch

from gnn_detection.config import DATASET_SPLITS, LABEL_MULE, LABEL_NORMAL, LABEL_SUSPICIOUS
from gnn_detection.dataset_builder import (
    _augment_with_subgraphs,
    _build_rolling_temporal_splits,
    _nx_to_pyg_data,
)
from gnn_detection.graph_features import compute_training_norm_params
from network_monitoring.graph_engine import GLOBAL_NETWORK_GRAPH
from simulator.db_connection import BANK_NAMES, get_bank_connection

from .config_v3 import V3_MODELS_DIR
from .features_v3 import (
    _parse_dt,
    apply_temporal_norm,
    extract_raw_temporal_features,
    fit_temporal_norm_params,
)

V3_E3_DIR = os.path.join(V3_MODELS_DIR, "e3")
V3_E3_SCALER_PATH = os.path.join(V3_E3_DIR, "v3_e3_scaler.json")


def _max_graph_timestamp(graph: nx.DiGraph) -> datetime:
    max_ts: Optional[datetime] = None
    for _, _, edata in graph.edges(data=True):
        for rec in edata.get("tx_records", []) or []:
            raw_ts = rec.get("timestamp", rec.get("transaction_timestamp"))
            if raw_ts is None:
                continue
            ts = _parse_dt(raw_ts)
            if max_ts is None or ts > max_ts:
                max_ts = ts
    if max_ts is None:
        raise ValueError("Cannot determine t_cut from empty graph.")
    return max_ts


def _attach_temporal_features(
    pyg_data: Any,
    graph: nx.DiGraph,
    t_cut: datetime,
    norm_params_v3: Dict[str, Any],
    strict_cutoff: bool = True,
) -> Dict[str, Any]:
    node_list = [pyg_data.node_mapping[i] for i in range(int(pyg_data.num_nodes))]
    raw_ext = extract_raw_temporal_features(
        graph=graph,
        node_list=node_list,
        t_cut=t_cut,
        strict_cutoff=strict_cutoff,
    )
    x_20, imp_counts = apply_temporal_norm(raw_ext, norm_params_v3)
    pyg_data.x_v2 = pyg_data.x
    pyg_data.x_temporal = x_20
    pyg_data.x = torch.cat([pyg_data.x, x_20], dim=1)
    pyg_data.t_cut = raw_ext["t_cut"]
    pyg_data.v3_imputation_counts = imp_counts
    pyg_data.v3_norm_params_used = norm_params_v3
    return {
        "raw_extracted": raw_ext,
        "x_20": x_20,
        "imputation_counts": imp_counts,
    }


def _hydrate_graph_read_only() -> nx.DiGraph:
    graph = GLOBAL_NETWORK_GRAPH.graph
    if graph.number_of_nodes() < 4:
        for b_name in BANK_NAMES:
            conn = get_bank_connection(b_name)
            cur = conn.cursor()
            cur.execute(
                "SELECT transaction_id, sender_account_id, receiver_account_id, "
                "sender_bank, receiver_bank, amount, transaction_type, "
                "transaction_timestamp, recipient_is_new, transaction_status "
                "FROM transactions ORDER BY transaction_timestamp DESC LIMIT 10000"
            )
            for r in cur.fetchall():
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
        graph = GLOBAL_NETWORK_GRAPH.graph
    return graph


def build_v3_e3_dataset(
    graph: Optional[nx.DiGraph] = None,
    save_scaler_path: Optional[str] = None,
    hydrate_risk: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Constructs the isolated V3-E3 dataset with [N, 42] node features and [E, 10]
    edge features using identical V2 rolling temporal splits and training-only
    normalization/imputation.
    """
    if graph is None:
        graph = _hydrate_graph_read_only()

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

    t_cut_train = _max_graph_timestamp(g_feat_train)
    t_cut_val = _max_graph_timestamp(g_feat_val)
    t_cut_test = _max_graph_timestamp(g_feat_test)

    # V2 training-only normalization
    norm_params_v2 = compute_training_norm_params(g_feat_train)

    train_data = _nx_to_pyg_data(
        g_feat_train,
        labels={n: splits["train_labels"].get(n, LABEL_NORMAL) for n in g_feat_train.nodes()},
        norm_params=norm_params_v2,
        eval_nodes=splits["train_eval_nodes"],
        pre_cutoff_labels=splits["train_pre_labels"],
    )
    val_data = _nx_to_pyg_data(
        g_feat_val,
        labels={n: splits["val_labels"].get(n, LABEL_NORMAL) for n in g_feat_val.nodes()},
        norm_params=norm_params_v2,
        eval_nodes=splits["val_eval_nodes"],
        pre_cutoff_labels=splits["val_pre_labels"],
    )
    test_data = _nx_to_pyg_data(
        g_feat_test,
        labels={n: splits["test_labels"].get(n, LABEL_NORMAL) for n in g_feat_test.nodes()},
        norm_params=norm_params_v2,
        eval_nodes=splits["test_eval_nodes"],
        pre_cutoff_labels=splits["test_pre_labels"],
    )

    # Fit V3 temporal normalization + acceleration medians EXCLUSIVELY on G_feat^train
    train_node_list = [train_data.node_mapping[i] for i in range(int(train_data.num_nodes))]
    raw_train = extract_raw_temporal_features(
        graph=g_feat_train,
        node_list=train_node_list,
        t_cut=t_cut_train,
        strict_cutoff=True,
    )
    norm_params_v3 = fit_temporal_norm_params(raw_train)

    tr_info = _attach_temporal_features(train_data, g_feat_train, t_cut_train, norm_params_v3, strict_cutoff=True)
    va_info = _attach_temporal_features(val_data, g_feat_val, t_cut_val, norm_params_v3, strict_cutoff=True)
    te_info = _attach_temporal_features(test_data, g_feat_test, t_cut_test, norm_params_v3, strict_cutoff=True)

    # Build augmented subgraphs from train_data (now 42D) so each subgraph slices 42D features directly
    aug_data = _augment_with_subgraphs(
        g_feat_train,
        splits["train_labels"],
        num_subgraphs=30,
        norm_params=norm_params_v2,
        seed=seed,
        parent_data=train_data,
    )
    for d_aug in aug_data:
        if d_aug is not None:
            d_aug.v3_norm_params_used = norm_params_v3

    if save_scaler_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_scaler_path)), exist_ok=True)
        with open(save_scaler_path, "w") as f:
            json.dump(
                {
                    "norm_params_v2": norm_params_v2,
                    "norm_params_v3": norm_params_v3,
                    "t_cut_train": t_cut_train.isoformat(),
                },
                f,
                indent=2,
            )

    return {
        "train_data": train_data,
        "val_data": val_data,
        "test_data": test_data,
        "aug_data": aug_data,
        "norm_params_v2": norm_params_v2,
        "norm_params_v3": norm_params_v3,
        "raw_train_temporal": raw_train,
        "imputation_stats": {
            "train": tr_info["imputation_counts"],
            "val": va_info["imputation_counts"],
            "test": te_info["imputation_counts"],
        },
        "split_diagnostics": splits["diagnostics"],
    }
