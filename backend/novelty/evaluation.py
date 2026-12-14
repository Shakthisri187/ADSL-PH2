"""
Evaluation utilities for Phase 2 novelty detection.

Strict protocol
---------------
* Thresholds are picked ONLY on the normal-only validation graph (`val`) at fixed
  false positive rates (1% and 5%) using the empirical quantile of active normal
  nodes in `val`. Mule labels are NEVER used to choose thresholds.
* Test metrics are computed separately on `test_known` and `test_heldout` (and
  optionally per-topology and per-lookalike-kind).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def select_val_thresholds(
    val_scores: np.ndarray,
    val_active_mask: np.ndarray,
    fpr_targets: Tuple[float, ...] = (0.01, 0.05),
) -> Dict[str, float]:
    """
    Picks anomaly score thresholds on normal-only validation scores such that
    approximately `fpr` of active normal validation nodes exceed the threshold.
    """
    active_scores = np.asarray(val_scores, dtype=np.float64)[np.asarray(val_active_mask, dtype=bool)]
    if len(active_scores) == 0:
        return {f"fpr_{int(round(f * 100))}": 0.0 for f in fpr_targets}
    out: Dict[str, float] = {}
    for f in fpr_targets:
        q = float(np.quantile(active_scores, 1.0 - f))
        out[f"fpr_{int(round(f * 100))}"] = q
    return out


def evaluate_node_scores(
    scores: np.ndarray,
    id_to_idx: Dict[str, int],
    eval_rows: List[Dict[str, Any]],
    thresholds: Dict[str, float],
) -> Dict[str, Any]:
    """
    Computes ROC-AUC, PR-AUC, recall/precision/actual-FPR at each fixed-FPR
    threshold, per-topology recall, and lookalike false-positive rates.
    """
    idxs = np.array([id_to_idx[r["account_id"]] for r in eval_rows], dtype=int)
    y_true = np.array([int(r["y"]) for r in eval_rows], dtype=int)
    y_score = np.asarray(scores, dtype=np.float64)[idxs]

    # Guard against NaN/Inf
    y_score = np.nan_to_num(y_score, nan=0.0, posinf=1e6, neginf=-1e6)

    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_score)) if has_both else 0.5
    pr_auc = float(average_precision_score(y_true, y_score)) if has_both else 0.0

    out: Dict[str, Any] = {
        "n_eval": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }

    pos_mask = y_true == 1
    neg_mask = y_true == 0

    for tkey, thr in thresholds.items():
        pred = y_score > thr
        tp = int((pred & pos_mask).sum())
        fp = int((pred & neg_mask).sum())
        fn = int((~pred & pos_mask).sum())
        tn = int((~pred & neg_mask).sum())
        recall = tp / max(1, tp + fn)
        precision = tp / max(1, tp + fp)
        actual_fpr = fp / max(1, fp + tn)
        out[f"recall@{tkey}"] = float(recall)
        out[f"precision@{tkey}"] = float(precision)
        out[f"actual_fpr@{tkey}"] = float(actual_fpr)
        out[f"tp@{tkey}"] = tp
        out[f"fp@{tkey}"] = fp

        # Per-topology recall and per-lookalike FPR at this threshold
        topo_hits: Dict[str, List[int]] = defaultdict(list)
        look_hits: Dict[str, List[int]] = defaultdict(list)
        for row, p in zip(eval_rows, pred):
            if row["y"] == 1:
                topo_hits[row["topology"]].append(int(p))
            elif row["is_lookalike"]:
                look_hits[row["lookalike_kind"]].append(int(p))
        out[f"per_topology_recall@{tkey}"] = {
            k: float(np.mean(v)) for k, v in sorted(topo_hits.items())
        }
        out[f"lookalike_fpr@{tkey}"] = {
            k: float(np.mean(v)) for k, v in sorted(look_hits.items())
        }

    return out


def evaluate_edge_scores(
    edge_scores: np.ndarray,
    edge_index: np.ndarray,
    node_ids: List[str],
    graph: Any,
    family_prefix: str,  # "K" for known, "H" for heldout
) -> Dict[str, float]:
    """
    Optional edge-level evaluation for EdgeGAE: an edge is positive if any
    transaction on that edge has a tx_id starting with `family_prefix`.
    """
    y_edge = []
    for k in range(edge_index.shape[1]):
        u = node_ids[int(edge_index[0, k])]
        v = node_ids[int(edge_index[1, k])]
        recs = graph.edges[u, v].get("tx_records") or []
        is_pos = any(str(r.get("transaction_id", "")).startswith(family_prefix) for r in recs)
        y_edge.append(1 if is_pos else 0)
    y_arr = np.array(y_edge, dtype=int)
    s_arr = np.nan_to_num(np.asarray(edge_scores, dtype=np.float64), nan=0.0)
    if len(np.unique(y_arr)) < 2:
        return {"edge_roc_auc": 0.5, "edge_pr_auc": 0.0, "n_pos_edges": int(y_arr.sum())}
    return {
        "edge_roc_auc": float(roc_auc_score(y_arr, s_arr)),
        "edge_pr_auc": float(average_precision_score(y_arr, s_arr)),
        "n_pos_edges": int(y_arr.sum()),
    }


def aggregate_runs(runs: List[Dict[str, Any]], keys: Iterable[str]) -> Dict[str, Dict[str, float]]:
    """Computes mean and sample std across a list of run metric dicts."""
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in runs if k in r]
        if not vals:
            continue
        arr = np.array(vals, dtype=np.float64)
        out[k] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "n": int(len(arr)),
        }
    return out
