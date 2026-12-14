"""
ADSL V3-E3 Pre-Cutoff Temporal Velocity, Recency, Acceleration & Burst Features.

Strictly computes all 20 node-level features in-memory from `G_feat` edge
`tx_records` with `timestamp <= t_cut`. Never accesses `behaviour_history`,
`risk_assessments`, `G_outcome`, or any downstream detector/containment fields.
"""

import math
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch

from gnn_detection.graph_features import _parse_dwell, _safe_float

V3_GROUP_A_NAMES: List[str] = [
    "in_tx_1h",
    "in_tx_6h",
    "in_tx_24h",
    "out_tx_1h",
    "out_tx_6h",
    "out_tx_24h",
    "in_amt_24h",
    "out_amt_24h",
    "tx_amt_std_24h",
]

V3_GROUP_B1_NAMES: List[str] = [
    "recency_last_in",
    "recency_last_out",
    "recency_last_any",
]

V3_GROUP_B2_NAMES: List[str] = [
    "freq_accel_in",
    "freq_accel_out",
    "amt_accel",
    "counterparty_accel",
]

V3_GROUP_D_NAMES: List[str] = [
    "burst_min_interval_24h",
    "rapid_in_to_out_ratio_24h",  # Clipped rapid-outflow-to-inflow ratio (not a forwarding probability)
    "unique_counterparties_24h",
    "rapid_forward_streak",
]

V3_TEMPORAL_FEATURE_NAMES: List[str] = (
    V3_GROUP_A_NAMES + V3_GROUP_B1_NAMES + V3_GROUP_B2_NAMES + V3_GROUP_D_NAMES
)
V3_TEMPORAL_FEATURE_DIM = len(V3_TEMPORAL_FEATURE_NAMES)  # 20

# Indices within the 20-dim temporal block
GROUP_A_INDICES = list(range(0, 9))
GROUP_B_INDICES = list(range(9, 16))
GROUP_D_INDICES = list(range(16, 20))

ACCEL_INDICES = list(range(12, 16))
MAX_NORM_INDICES = list(range(0, 9)) + [18, 19]  # Group A + unique_counterparties_24h + rapid_forward_streak
INHERENT_01_INDICES = [9, 10, 11, 16, 17]       # Group B1 + burst_min_interval_24h + rapid_in_to_out_ratio_24h

T_CAP_RECENCY_SEC = 30.0 * 86400.0  # 2,592,000s (30 days)
T_DAY_SEC = 86400.0
MIN_HIST_TX_FOR_ACCEL = 2
ACCEL_EPS = 1e-4
RAPID_DWELL_MAX_SEC = 120.0


def _parse_dt(ts_val: Any) -> datetime:
    if isinstance(ts_val, datetime):
        dt = ts_val
    else:
        s = str(ts_val or "").strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
    if dt.tzinfo is not None:
        dt = dt.replace(tzinfo=None)
    return dt


def _log1p_nonneg(val: float) -> float:
    return math.log1p(max(0.0, float(val)))


def _max_contiguous_rapid_streak(sorted_out_recs: List[Dict[str, Any]]) -> int:
    """
    Computes the maximum contiguous run length of outgoing transactions with
    0.0 <= dwell_time_seconds <= 120.0 in timestamp-sorted outgoing order.
    """
    best = 0
    cur = 0
    for rec in sorted_out_recs:
        dwell = _parse_dwell(rec.get("dwell_time_seconds", -1.0))
        if 0.0 <= dwell <= RAPID_DWELL_MAX_SEC:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def extract_raw_temporal_features(
    graph: nx.DiGraph,
    node_list: List[str],
    t_cut: datetime,
    strict_cutoff: bool = True,
) -> Dict[str, Any]:
    """
    Extracts raw (pre-normalization) 20-dim temporal features for `node_list`
    strictly from `G_feat` edge `tx_records` with `timestamp <= t_cut`.

    Returns:
        {
          "raw_matrix": np.ndarray [N, 20] float64,
          "accel_valid_mask": np.ndarray [N, 4] bool (True where hist_count >= 2),
          "node_ids": List[str],
          "t_cut": str,
        }
    """
    t_cut_dt = _parse_dt(t_cut)
    t_1h = t_cut_dt - timedelta(hours=1)
    t_6h = t_cut_dt - timedelta(hours=6)
    t_24h = t_cut_dt - timedelta(hours=24)

    in_recs: Dict[str, List[Dict[str, Any]]] = {n: [] for n in node_list}
    out_recs: Dict[str, List[Dict[str, Any]]] = {n: [] for n in node_list}
    all_unique_recs: Dict[str, Dict[str, Dict[str, Any]]] = {n: {} for n in node_list}

    for u, v, edata in graph.edges(data=True):
        tx_list = edata.get("tx_records")
        if not isinstance(tx_list, list):
            continue
        for rec in tx_list:
            raw_ts = rec.get("timestamp", rec.get("transaction_timestamp"))
            if raw_ts is None:
                continue
            ts = _parse_dt(raw_ts)
            if ts > t_cut_dt:
                if strict_cutoff:
                    raise ValueError(
                        f"Temporal leakage detected: tx {rec.get('transaction_id')} has "
                        f"timestamp {ts.isoformat()} > t_cut {t_cut_dt.isoformat()}."
                    )
                continue

            tx_id = str(rec.get("transaction_id", "")).strip()
            amt = max(0.0, _safe_float(rec.get("amount", 0.0), 0.0))
            dwell = _parse_dwell(rec.get("dwell_time_seconds", -1.0))
            norm_rec = {
                "transaction_id": tx_id,
                "sender": str(u),
                "receiver": str(v),
                "timestamp": ts,
                "amount": amt,
                "dwell_time_seconds": dwell,
            }
            if v in in_recs:
                in_recs[v].append(norm_rec)
            if u in out_recs:
                out_recs[u].append(norm_rec)
            if u in all_unique_recs and tx_id:
                all_unique_recs[u][tx_id] = norm_rec
            if v in all_unique_recs and tx_id:
                all_unique_recs[v][tx_id] = norm_rec

    n_nodes = len(node_list)
    raw_mat = np.zeros((n_nodes, V3_TEMPORAL_FEATURE_DIM), dtype=np.float64)
    accel_valid = np.zeros((n_nodes, 4), dtype=bool)

    log_t_cap = _log1p_nonneg(T_CAP_RECENCY_SEC)
    log_day = _log1p_nonneg(T_DAY_SEC)

    for idx, node in enumerate(node_list):
        inc = sorted(in_recs[node], key=lambda r: (r["timestamp"], r["transaction_id"]))
        out = sorted(out_recs[node], key=lambda r: (r["timestamp"], r["transaction_id"]))
        uniq = sorted(all_unique_recs[node].values(), key=lambda r: (r["timestamp"], r["transaction_id"]))

        # Deduplicate inc/out by transaction_id for exact counts
        inc_uniq = list({r["transaction_id"]: r for r in inc}.values()) if inc else []
        out_uniq = list({r["transaction_id"]: r for r in out}.values()) if out else []

        # ── Group A: Velocity (9) ────────────────────────────────────────────
        inc_1h = [r for r in inc_uniq if r["timestamp"] > t_1h]
        inc_6h = [r for r in inc_uniq if r["timestamp"] > t_6h]
        inc_24h = [r for r in inc_uniq if r["timestamp"] > t_24h]

        out_1h = [r for r in out_uniq if r["timestamp"] > t_1h]
        out_6h = [r for r in out_uniq if r["timestamp"] > t_6h]
        out_24h = [r for r in out_uniq if r["timestamp"] > t_24h]

        uniq_24h = [r for r in uniq if r["timestamp"] > t_24h]

        raw_mat[idx, 0] = _log1p_nonneg(len(inc_1h))
        raw_mat[idx, 1] = _log1p_nonneg(len(inc_6h))
        raw_mat[idx, 2] = _log1p_nonneg(len(inc_24h))
        raw_mat[idx, 3] = _log1p_nonneg(len(out_1h))
        raw_mat[idx, 4] = _log1p_nonneg(len(out_6h))
        raw_mat[idx, 5] = _log1p_nonneg(len(out_24h))
        raw_mat[idx, 6] = _log1p_nonneg(sum(r["amount"] for r in inc_24h))
        raw_mat[idx, 7] = _log1p_nonneg(sum(r["amount"] for r in out_24h))
        if len(uniq_24h) >= 2:
            amts_24h = [r["amount"] for r in uniq_24h]
            raw_mat[idx, 8] = _log1p_nonneg(float(np.std(amts_24h, ddof=0)))
        else:
            raw_mat[idx, 8] = 0.0

        # ── Group B1: Recency (3) ────────────────────────────────────────────
        if inc_uniq:
            dt_in = max(0.0, (t_cut_dt - inc_uniq[-1]["timestamp"]).total_seconds())
            raw_mat[idx, 9] = 1.0 - min(1.0, _log1p_nonneg(dt_in) / log_t_cap)
        else:
            raw_mat[idx, 9] = 0.0

        if out_uniq:
            dt_out = max(0.0, (t_cut_dt - out_uniq[-1]["timestamp"]).total_seconds())
            raw_mat[idx, 10] = 1.0 - min(1.0, _log1p_nonneg(dt_out) / log_t_cap)
        else:
            raw_mat[idx, 10] = 0.0

        raw_mat[idx, 11] = max(raw_mat[idx, 9], raw_mat[idx, 10])

        # ── Group B2: Non-Overlapping Signed Acceleration (4) ────────────────
        inc_hist = [r for r in inc_uniq if r["timestamp"] <= t_24h]
        out_hist = [r for r in out_uniq if r["timestamp"] <= t_24h]
        uniq_hist = [r for r in uniq if r["timestamp"] <= t_24h]

        if uniq_hist:
            span_hist_h = max(24.0, (t_24h - uniq_hist[0]["timestamp"]).total_seconds() / 3600.0)
        else:
            span_hist_h = 24.0

        # 13: freq_accel_in
        if len(inc_hist) >= MIN_HIST_TX_FOR_ACCEL:
            r_rec = len(inc_24h) / 24.0
            r_hist = len(inc_hist) / span_hist_h
            raw_mat[idx, 12] = math.log((r_rec + ACCEL_EPS) / (r_hist + ACCEL_EPS))
            accel_valid[idx, 0] = True

        # 14: freq_accel_out
        if len(out_hist) >= MIN_HIST_TX_FOR_ACCEL:
            r_rec = len(out_24h) / 24.0
            r_hist = len(out_hist) / span_hist_h
            raw_mat[idx, 13] = math.log((r_rec + ACCEL_EPS) / (r_hist + ACCEL_EPS))
            accel_valid[idx, 1] = True

        # 15: amt_accel
        if len(uniq_hist) >= MIN_HIST_TX_FOR_ACCEL:
            mean_hist = sum(r["amount"] for r in uniq_hist) / float(len(uniq_hist))
            mean_rec = (sum(r["amount"] for r in uniq_24h) / float(len(uniq_24h))) if uniq_24h else 0.0
            raw_mat[idx, 14] = math.log((mean_rec + 1.0) / (mean_hist + 1.0))
            accel_valid[idx, 2] = True

        # 16: counterparty_accel
        if len(uniq_hist) >= MIN_HIST_TX_FOR_ACCEL:
            cp_hist = {
                r["sender"] if r["receiver"] == node else r["receiver"]
                for r in uniq_hist
            }
            cp_rec = {
                r["sender"] if r["receiver"] == node else r["receiver"]
                for r in uniq_24h
            }
            r_cp_rec = len(cp_rec) / 24.0
            r_cp_hist = len(cp_hist) / span_hist_h
            raw_mat[idx, 15] = math.log((r_cp_rec + ACCEL_EPS) / (r_cp_hist + ACCEL_EPS))
            accel_valid[idx, 3] = True

        # ── Group D: Burst & Forwarding (4) ──────────────────────────────────
        if len(uniq_24h) >= 2:
            gaps = [
                max(0.0, (uniq_24h[k + 1]["timestamp"] - uniq_24h[k]["timestamp"]).total_seconds())
                for k in range(len(uniq_24h) - 1)
            ]
            min_gap = min(gaps)
            raw_mat[idx, 16] = 1.0 - min(1.0, _log1p_nonneg(min_gap) / log_day)
        else:
            raw_mat[idx, 16] = 0.0

        # 18: rapid_in_to_out_ratio_24h (clipped rapid-outflow-to-inflow ratio)
        if out_24h:
            rapid_out_cnt = sum(
                1 for r in out_24h if 0.0 <= r["dwell_time_seconds"] <= RAPID_DWELL_MAX_SEC
            )
            raw_mat[idx, 17] = min(1.0, float(rapid_out_cnt) / float(max(1, len(inc_24h))))
        else:
            raw_mat[idx, 17] = 0.0

        # 19: unique_counterparties_24h
        cp_24h = {
            r["sender"] if r["receiver"] == node else r["receiver"]
            for r in uniq_24h
        }
        raw_mat[idx, 18] = _log1p_nonneg(len(cp_24h))

        # 20: rapid_forward_streak
        raw_mat[idx, 19] = _log1p_nonneg(_max_contiguous_rapid_streak(out_uniq))

    return {
        "raw_matrix": raw_mat,
        "accel_valid_mask": accel_valid,
        "node_ids": list(node_list),
        "t_cut": t_cut_dt.isoformat(),
    }


def fit_temporal_norm_params(raw_train: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fits training-only normalization and acceleration imputation statistics
    exclusively on `G_feat^train`.
    """
    mat = raw_train["raw_matrix"]
    valid = raw_train["accel_valid_mask"]

    max_scales: Dict[str, float] = {}
    for col_idx in MAX_NORM_INDICES:
        name = V3_TEMPORAL_FEATURE_NAMES[col_idx]
        max_val = float(np.max(mat[:, col_idx])) if mat.shape[0] > 0 else 1.0
        max_scales[name] = max(1.0, max_val)

    accel_stats: Dict[str, Dict[str, float]] = {}
    for a_i, col_idx in enumerate(ACCEL_INDICES):
        name = V3_TEMPORAL_FEATURE_NAMES[col_idx]
        v_mask = valid[:, a_i]
        vals = mat[v_mask, col_idx]
        if vals.size > 0:
            med = float(np.median(vals))
            mean = float(np.mean(vals))
            std = max(1e-3, float(np.std(vals, ddof=0)))
        else:
            med, mean, std = 0.0, 0.0, 1.0
        accel_stats[name] = {
            "median": med,
            "mean": mean,
            "std": std,
            "valid_train_nodes": int(vals.size),
            "imputed_train_nodes": int(mat.shape[0] - vals.size),
        }

    return {
        "feature_names": list(V3_TEMPORAL_FEATURE_NAMES),
        "max_scales": max_scales,
        "accel_stats": accel_stats,
    }


def apply_temporal_norm(
    raw_extracted: Dict[str, Any],
    norm_params_v3: Dict[str, Any],
) -> Tuple[torch.Tensor, Dict[str, int]]:
    """
    Applies frozen training-fitted normalization and acceleration median
    imputation to `raw_extracted`. Returns (tensor [N, 20], imputation_counts).
    """
    mat = raw_extracted["raw_matrix"].copy()
    valid = raw_extracted["accel_valid_mask"]
    n_nodes = mat.shape[0]
    out = np.zeros_like(mat, dtype=np.float32)

    max_scales = norm_params_v3["max_scales"]
    accel_stats = norm_params_v3["accel_stats"]

    for col_idx in MAX_NORM_INDICES:
        name = V3_TEMPORAL_FEATURE_NAMES[col_idx]
        denom = max(1.0, float(max_scales[name]))
        out[:, col_idx] = np.clip(mat[:, col_idx] / denom, 0.0, 1.0).astype(np.float32)

    for col_idx in INHERENT_01_INDICES:
        out[:, col_idx] = np.clip(mat[:, col_idx], 0.0, 1.0).astype(np.float32)

    imputation_counts: Dict[str, int] = {}
    for a_i, col_idx in enumerate(ACCEL_INDICES):
        name = V3_TEMPORAL_FEATURE_NAMES[col_idx]
        st = accel_stats[name]
        v_mask = valid[:, a_i]
        imp_mask = ~v_mask
        imputation_counts[name] = int(np.sum(imp_mask))
        col_vals = mat[:, col_idx].copy()
        if n_nodes > 0:
            col_vals[imp_mask] = float(st["median"])
            z = (col_vals - float(st["mean"])) / max(1e-3, float(st["std"]))
            out[:, col_idx] = np.tanh(z).astype(np.float32)

    return torch.tensor(out, dtype=torch.float32), imputation_counts


def select_temporal_subset(
    x_42: torch.Tensor,
    exp_id: str,
) -> torch.Tensor:
    """
    Slices [N, 42] into the approved experiment feature dimension:
      - E3-A: 22 V2 + 9 Velocity (31)
      - E3-B: 22 V2 + 7 Recency/Accel (29)
      - E3-C / E3-D: 22 V2 + 20 All Temporal (42)
    """
    eid = str(exp_id).upper().strip()
    if eid in ("E3-C", "E3C", "E3-D", "E3D"):
        return x_42
    v2_part = x_42[:, :22]
    t_part = x_42[:, 22:]
    if eid in ("E3-A", "E3A"):
        return torch.cat([v2_part, t_part[:, GROUP_A_INDICES]], dim=1)
    if eid in ("E3-B", "E3B"):
        return torch.cat([v2_part, t_part[:, GROUP_B_INDICES]], dim=1)
    raise ValueError(f"Unknown E3 experiment ID: {exp_id!r}")
