"""
Feature extraction and training-only scaling for the novelty-detection models.

Feature sets
------------
  full22           All 22 canonical node features + 10 edge features from
                   gnn_detection.graph_features.build_pyg_tensors_from_graph.
  no_rule9         Removes the 13 label-defining node features (leaving 9 node
                   features + 10 edge features).
  full22_temporal  Q2 secondary run: all 22 canonical features + 5 generic
                   temporal/flow features computed strictly from transaction
                   timestamps and amounts (zero labels).

All normalisation parameters (graph norm_params and feature StandardScaler) are
fitted ONLY on the normal-only training graph and frozen for val and test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch

from gnn_detection.config import EDGE_FEATURE_NAMES, NODE_FEATURE_NAMES
from gnn_detection.graph_features import (
    build_pyg_tensors_from_graph,
    compute_training_norm_params,
)

LABEL_DEFINING_13 = frozenset({
    "total_tx_count",
    "sent_count",
    "received_count",
    "unique_sender_count",
    "unique_recipient_count",
    "fan_in_score",
    "fan_out_score",
    "short_dwell_count",
    "amount_split_flag",
    "degree_centrality",
    "in_degree",
    "out_degree",
    "has_cycle",
})

KEEP_INDICES_FULL22 = list(range(len(NODE_FEATURE_NAMES)))
KEEP_INDICES_NO_RULE9 = [
    i for i, name in enumerate(NODE_FEATURE_NAMES) if name not in LABEL_DEFINING_13
]

TEMPORAL_FEATURE_NAMES = [
    "recent_activity_ratio",
    "max_idle_gap_norm",
    "flow_through_ratio",
    "recent_counterparty_novelty",
    "median_dwell_log_norm",
]

FEATURE_SETS = ("full22", "no_rule9", "full22_temporal")


class SafeStandardScaler:
    """Zero-mean, unit-variance scaler fitted on training rows only; constant cols -> 0."""

    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "SafeStandardScaler":
        self.mean_ = x.mean(axis=0).astype(np.float32)
        std = x.std(axis=0).astype(np.float32)
        self.std_ = np.where(std < 1e-7, 1.0, std).astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        z = (x.astype(np.float32) - self.mean_) / self.std_
        return np.clip(z, -10.0, 10.0).astype(np.float32)


@dataclass
class GraphTensors:
    x: np.ndarray                     # [N, F_node] float32 (scaled)
    x_raw: np.ndarray                 # [N, F_node] float32 (pre-scaler)
    edge_index: np.ndarray            # [2, E] int64
    edge_attr: np.ndarray             # [E, 10] float32 (scaled)
    node_ids: List[str]               # idx -> account_id
    id_to_idx: Dict[str, int]         # account_id -> idx
    active_mask: np.ndarray           # [N] bool (active in graph or recent window)
    feature_names: List[str]

    def to_torch(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.x, dtype=torch.float32, device=device),
            torch.tensor(self.edge_index, dtype=torch.long, device=device),
            torch.tensor(self.edge_attr, dtype=torch.float32, device=device),
        )


def _compute_temporal_node_features(
    graph: nx.DiGraph,
    node_ids: List[str],
    cutoff_ts: datetime,
    recent_days: float = 8.4,
    horizon_days: float = 56.0,
) -> np.ndarray:
    """
    Computes 5 generic temporal/flow features per node strictly from timestamps
    and amounts present in `graph` (all <= cutoff_ts). Zero labels used.
    """
    recent_start = cutoff_ts - timedelta(days=recent_days)
    n = len(node_ids)
    out = np.zeros((n, len(TEMPORAL_FEATURE_NAMES)), dtype=np.float32)
    log_week = math.log1p(86400.0 * 7.0)

    # Collect per-node records in one pass over edges
    tx_ts: Dict[str, List[datetime]] = {a: [] for a in node_ids}
    in_amt: Dict[str, float] = {a: 0.0 for a in node_ids}
    out_amt: Dict[str, float] = {a: 0.0 for a in node_ids}
    old_cp: Dict[str, set] = {a: set() for a in node_ids}
    rec_cp: Dict[str, set] = {a: set() for a in node_ids}
    dwells: Dict[str, List[float]] = {a: [] for a in node_ids}

    for u, v, d in graph.edges(data=True):
        recs = d.get("tx_records") or []
        for r in recs:
            ts = r["timestamp"]
            amt = float(r["amount"])
            tx_ts[u].append(ts)
            tx_ts[v].append(ts)
            out_amt[u] += amt
            in_amt[v] += amt
            if ts > recent_start:
                rec_cp[u].add(v)
                rec_cp[v].add(u)
            else:
                old_cp[u].add(v)
                old_cp[v].add(u)
            dw = float(r.get("dwell_time_seconds", -1.0))
            if dw >= 0.0:
                dwells[u].append(dw)

    for i, a in enumerate(node_ids):
        ts_list = sorted(tx_ts[a])
        tot = len(ts_list)
        if tot > 0:
            rec_cnt = sum(1 for t in ts_list if t > recent_start)
            out[i, 0] = rec_cnt / float(tot)
            # Max gap between consecutive transactions (in days / horizon_days)
            if tot >= 2:
                max_gap_s = max(
                    (ts_list[k] - ts_list[k - 1]).total_seconds() for k in range(1, tot)
                )
            else:
                max_gap_s = 0.0
            out[i, 1] = min(1.0, (max_gap_s / 86400.0) / max(1.0, horizon_days))

        ia, oa = in_amt[a], out_amt[a]
        denom = max(ia, oa)
        out[i, 2] = (min(ia, oa) / denom) if denom > 0.0 else 0.0

        rc = rec_cp[a]
        if rc:
            out[i, 3] = len(rc - old_cp[a]) / float(len(rc))

        dw_list = dwells[a]
        if dw_list:
            med = float(np.median(dw_list))
            out[i, 4] = min(1.0, math.log1p(max(0.0, med)) / log_week)
        else:
            out[i, 4] = 1.0

    return out


def _active_in_window(graph: nx.DiGraph, node_ids: List[str], window_start: datetime) -> np.ndarray:
    active = set()
    for u, v, d in graph.edges(data=True):
        for r in d.get("tx_records") or []:
            if r["timestamp"] > window_start:
                active.add(u)
                active.add(v)
    return np.array([a in active for a in node_ids], dtype=bool)


def build_feature_bundle(
    dataset: Any,
    feature_set: str = "full22",
) -> Dict[str, GraphTensors]:
    """
    Converts train / val / test_known / test_heldout / test_mixed graphs from a
    NoveltyDataset into scaled GraphTensors with training-only normalisation.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set={feature_set!r}; choose from {FEATURE_SETS}")

    g_train = dataset.graphs["train"]
    norm_params = compute_training_norm_params(g_train)
    tl = dataset.manifest["timeline"]
    t_start = datetime.fromisoformat(tl["start"])
    t_train = datetime.fromisoformat(tl["t_train"])
    t_val = datetime.fromisoformat(tl["t_val"])
    t_test = datetime.fromisoformat(tl["t_test"])
    horizon_days = float(dataset.config.background.days)
    recent_days = horizon_days * (dataset.config.test_frac - dataset.config.val_frac)

    cutoffs = {
        "train": t_train,
        "val": t_val,
        "test_known": t_test,
        "test_heldout": t_test,
        "test_mixed": t_test,
    }
    active_starts = {
        "train": t_start - timedelta(seconds=1),
        "val": t_train,
        "test_known": t_val,
        "test_heldout": t_val,
        "test_mixed": t_val,
    }

    if feature_set == "no_rule9":
        keep_idx = KEEP_INDICES_NO_RULE9
        feat_names = [NODE_FEATURE_NAMES[i] for i in keep_idx]
    elif feature_set == "full22":
        keep_idx = KEEP_INDICES_FULL22
        feat_names = list(NODE_FEATURE_NAMES)
    else:
        keep_idx = KEEP_INDICES_FULL22
        feat_names = list(NODE_FEATURE_NAMES) + list(TEMPORAL_FEATURE_NAMES)

    raw_items: Dict[str, Dict[str, Any]] = {}
    for name in ("train", "val", "test_known", "test_heldout", "test_mixed"):
        g = dataset.graphs[name]
        t = build_pyg_tensors_from_graph(g, norm_params=norm_params, canonical_order=True)
        node_ids = [t["node_mapping"][i] for i in range(t["num_nodes"])]
        x_base = np.array(t["x"], dtype=np.float32)[:, keep_idx]
        if feature_set == "full22_temporal":
            x_temp = _compute_temporal_node_features(
                g, node_ids, cutoff_ts=cutoffs[name],
                recent_days=recent_days, horizon_days=horizon_days,
            )
            x_raw = np.concatenate([x_base, x_temp], axis=1)
        else:
            x_raw = x_base

        ei = np.array(t["edge_index"], dtype=np.int64)
        ea = np.array(t["edge_attr"], dtype=np.float32)
        if ea.ndim == 1:
            ea = ea.reshape(0, len(EDGE_FEATURE_NAMES))
        active_mask = _active_in_window(g, node_ids, active_starts[name])
        raw_items[name] = {
            "x_raw": x_raw,
            "edge_index": ei,
            "edge_attr": ea,
            "node_ids": node_ids,
            "active_mask": active_mask,
        }

    # Fit scalers STRICTLY on train active nodes & train edges
    tr = raw_items["train"]
    x_scaler = SafeStandardScaler().fit(tr["x_raw"][tr["active_mask"]])
    e_scaler = SafeStandardScaler().fit(tr["edge_attr"]) if len(tr["edge_attr"]) > 0 else None

    bundle: Dict[str, GraphTensors] = {}
    for name, item in raw_items.items():
        x_scaled = x_scaler.transform(item["x_raw"])
        ea_scaled = e_scaler.transform(item["edge_attr"]) if e_scaler is not None else item["edge_attr"]
        bundle[name] = GraphTensors(
            x=x_scaled,
            x_raw=item["x_raw"],
            edge_index=item["edge_index"],
            edge_attr=ea_scaled,
            node_ids=item["node_ids"],
            id_to_idx={a: i for i, a in enumerate(item["node_ids"])},
            active_mask=item["active_mask"],
            feature_names=feat_names,
        )
    return bundle
