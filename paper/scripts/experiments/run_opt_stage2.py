"""
Stage 2: Causally Valid Feature Optimization (Validation-Only Selection).

Loads the winning Stage 1 loss/training config from stage1_results.json.
Evaluates causally valid edge, temporal, and incident-edge-aggregation feature families
strictly on g_feat_split (<= split cutoff_ts), with normalization fitted ONLY on train_data.
Evaluates on val_data.eval_mask ONLY across all 5 data seeds [101, 202, 303, 404, 505].

Saves results to:
  backend/models/adsl_opt_optimization/stage2_feature_optimization/stage2_results.json
"""

import copy
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from adsl_opt.model_opt import BiDirGatedEdgeGATv2
from gnn_detection.config import GNN_HYPERPARAMS, NUM_CLASSES
from gnn_detection.dataset_builder import _augment_with_subgraphs, build_dataset
from gnn_detection.trainer import _set_reproducible_seed
from gnn_detection_v3.trainer_v3 import _compute_v3_augmented_subgraph_loss
from network_monitoring.graph_engine import _parse_strict_timestamp
from scripts.run_adsl_opt_benchmark import _compute_metrics, _select_mule_theta_on_val
from scripts.run_opt_stage1 import _build_stage1_criterion
from scripts.run_paper_phase1_phase2 import DATA_SEEDS, generate_synthetic_graph

OPT_DIR = os.path.join(BACKEND_DIR, "models", "adsl_opt_optimization")
STAGE1_RESULTS = os.path.join(OPT_DIR, "stage1_loss_optimization", "stage1_results.json")
STAGE2_DIR = os.path.join(OPT_DIR, "stage2_feature_optimization")
os.makedirs(STAGE2_DIR, exist_ok=True)


def _extract_causal_edge_and_node_extras(g_feat: Any) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts strictly causal (<= cutoff_ts of g_feat) extra features:
      - node_temporal: [N, 6] (act_1h, act_6h, act_24h, recent_vs_hist, mean_inter_tx_log, min_dwell_log)
      - edge_causal:   [E, 6] (rel_tx_amt, sender_amt_z, receiver_amt_z, log_edge_gap, pair_repeat_log, decay_1h)
    Node order matches sorted(g_feat.nodes()), edge order matches g_feat.edges() as built in _nx_to_pyg_data.
    """
    nodes = list(g_feat.nodes())
    node_idx = {n: i for i, n in enumerate(nodes)}
    n_nodes = len(nodes)

    node_ts: Dict[str, List[float]] = {n: [] for n in nodes}
    node_amts: Dict[str, List[float]] = {n: [] for n in nodes}
    node_dwells: Dict[str, List[float]] = {n: [] for n in nodes}
    max_ts = 0.0

    edge_records_list = []
    for u, v, d in g_feat.edges(data=True):
        recs = d.get("tx_records")
        if not isinstance(recs, list) or not recs:
            ts_val = _parse_strict_timestamp(d.get("timestamp") or d.get("transaction_timestamp")).timestamp()
            amt = float(d.get("amount", 0.0) or 0.0)
            recs = [{"timestamp": ts_val, "amount": amt, "dwell": float(d.get("dwell_time_seconds", -1.0) or -1.0)}]
        parsed_recs = []
        for r in recs:
            ts_raw = r.get("timestamp", r.get("transaction_timestamp"))
            ts_sec = float(ts_raw) if isinstance(ts_raw, (int, float)) else _parse_strict_timestamp(ts_raw).timestamp()
            amt = float(r.get("amount", 0.0) or 0.0)
            dw = float(r.get("dwell", d.get("dwell_time_seconds", -1.0)) or -1.0)
            parsed_recs.append((ts_sec, amt, dw))
            max_ts = max(max_ts, ts_sec)
            node_ts[u].append(ts_sec)
            node_ts[v].append(ts_sec)
            node_amts[u].append(amt)
            node_amts[v].append(amt)
            if dw >= 0.0:
                node_dwells[v].append(dw)
        edge_records_list.append((u, v, parsed_recs))

    # Node temporal [N, 6]
    node_temp = np.zeros((n_nodes, 6), dtype=np.float32)
    node_mean_amt = {}
    node_std_amt = {}
    for n, i in node_idx.items():
        ts_arr = sorted(node_ts[n])
        amts = node_amts[n]
        node_mean_amt[n] = float(np.mean(amts)) if amts else 0.0
        node_std_amt[n] = float(np.std(amts)) if len(amts) > 1 else 1.0

        c1 = sum(1 for t in ts_arr if (max_ts - t) <= 3600.0)
        c6 = sum(1 for t in ts_arr if (max_ts - t) <= 21600.0)
        c24 = sum(1 for t in ts_arr if (max_ts - t) <= 86400.0)
        span_h = max(1.0, (max_ts - ts_arr[0]) / 3600.0) if ts_arr else 1.0
        hist_rate = len(ts_arr) / span_h
        mean_gap = float(np.mean(np.diff(ts_arr))) if len(ts_arr) > 1 else 86400.0
        min_dw = float(min(node_dwells[n])) if node_dwells[n] else 86400.0

        node_temp[i, 0] = math.log1p(c1)
        node_temp[i, 1] = math.log1p(c6)
        node_temp[i, 2] = math.log1p(c24)
        node_temp[i, 3] = c1 / max(0.1, hist_rate)
        node_temp[i, 4] = math.log1p(max(0.0, mean_gap))
        node_temp[i, 5] = math.log1p(max(0.0, min_dw))

    # Edge causal [E, 6]
    edge_causal = np.zeros((len(edge_records_list), 6), dtype=np.float32)
    for e_i, (u, v, recs) in enumerate(edge_records_list):
        recs_s = sorted(recs, key=lambda x: x[0])
        last_ts, last_amt, _ = recs_s[-1]
        u_mu, u_sd = node_mean_amt.get(u, 0.0), max(node_std_amt.get(u, 1.0), 1.0)
        v_mu, v_sd = node_mean_amt.get(v, 0.0), max(node_std_amt.get(v, 1.0), 1.0)
        gap = (recs_s[-1][0] - recs_s[-2][0]) if len(recs_s) > 1 else 86400.0
        edge_causal[e_i, 0] = last_amt / max(u_mu, 1.0)
        edge_causal[e_i, 1] = (last_amt - u_mu) / u_sd
        edge_causal[e_i, 2] = (last_amt - v_mu) / v_sd
        edge_causal[e_i, 3] = math.log1p(max(0.0, gap))
        edge_causal[e_i, 4] = math.log1p(len(recs_s))
        edge_causal[e_i, 5] = math.exp(-max(0.0, max_ts - last_ts) / 3600.0)

    return node_temp, edge_causal


def _compute_incident_edge_agg(data: Any) -> np.ndarray:
    """
    Computes 16 split-local incident edge aggregation features per node:
      mean & max of edge_attr[:, :4] (or selected 4 cols) + in/out edge count ratios -> 16 dims.
    Strictly uses data.edge_index and data.edge_attr from the same split.
    """
    n = data.num_nodes
    ei = data.edge_index.cpu().numpy()
    ea = data.edge_attr.cpu().numpy()
    # Use 4 key edge dims: 0(amount), 2(velocity), 4(norm_dwell), 9(rapid_fwd)
    cols = [0, 2, 4, 9] if ea.shape[1] >= 10 else list(range(min(4, ea.shape[1])))
    sub = ea[:, cols]

    out_mean = np.zeros((n, 4), dtype=np.float32)
    out_max = np.zeros((n, 4), dtype=np.float32)
    in_mean = np.zeros((n, 4), dtype=np.float32)
    in_max = np.zeros((n, 4), dtype=np.float32)
    out_cnt = np.zeros(n, dtype=np.float32)
    in_cnt = np.zeros(n, dtype=np.float32)

    for idx in range(ei.shape[1]):
        u, v = int(ei[0, idx]), int(ei[1, idx])
        vec = sub[idx]
        out_mean[u] += vec
        out_cnt[u] += 1.0
        out_max[u] = np.maximum(out_max[u], vec) if out_cnt[u] > 1.0 else vec

        in_mean[v] += vec
        in_cnt[v] += 1.0
        in_max[v] = np.maximum(in_max[v], vec) if in_cnt[v] > 1.0 else vec

    out_mean /= np.maximum(out_cnt[:, None], 1.0)
    in_mean /= np.maximum(in_cnt[:, None], 1.0)
    return np.concatenate([out_mean, out_max, in_mean, in_max], axis=1).astype(np.float32)


def build_stage2_dataset(ds: Dict[str, Any], ds_seed: int, use_edge_causal: bool, use_node_temp: bool, use_inc_agg: bool) -> Dict[str, Any]:
    out = copy.deepcopy(ds)
    splits = ds["splits"]
    tr_nt, tr_ec = _extract_causal_edge_and_node_extras(splits["g_feat_train"])
    va_nt, va_ec = _extract_causal_edge_and_node_extras(splits["g_feat_val"])
    te_nt, te_ec = _extract_causal_edge_and_node_extras(splits["g_feat_test"])

    # Training-only normalization for extras
    nt_mu, nt_sd = tr_nt.mean(axis=0, keepdims=True), np.maximum(tr_nt.std(axis=0, keepdims=True), 1e-6)
    ec_mu, ec_sd = tr_ec.mean(axis=0, keepdims=True), np.maximum(tr_ec.std(axis=0, keepdims=True), 1e-6)

    for key, nt, ec in (("train_data", tr_nt, tr_ec), ("val_data", va_nt, va_ec), ("test_data", te_nt, te_ec)):
        d = out[key]
        x_parts = [d.x]
        if use_node_temp:
            x_parts.append(torch.tensor((nt - nt_mu) / nt_sd, dtype=torch.float32))
        if use_inc_agg:
            inc = _compute_incident_edge_agg(d)
            x_parts.append(torch.tensor(inc, dtype=torch.float32))
        d.x = torch.cat(x_parts, dim=1)
        if use_edge_causal:
            ec_norm = torch.tensor((ec - ec_mu) / ec_sd, dtype=torch.float32)
            # Align edge count (in case self-loops or ordering matches g_feat.edges())
            if ec_norm.shape[0] == d.edge_attr.shape[0]:
                d.edge_attr = torch.cat([d.edge_attr, ec_norm], dim=1)

    # Rebuild aug_data from updated train_data
    out["aug_data"] = _augment_with_subgraphs(
        splits["g_feat_train"],
        ds["train_labels"],
        num_subgraphs=30,
        min_nodes=6,
        max_nodes=100,
        norm_params=ds["norm_params"],
        seed=ds_seed,
        parent_data=out["train_data"],
    )
    return out


STAGE2_EXPERIMENTS = [
    {"id": "S2_CTRL", "use_edge_causal": False, "use_node_temp": False, "use_inc_agg": False},
    {"id": "S2_EDGE_CAUSAL", "use_edge_causal": True, "use_node_temp": False, "use_inc_agg": False},
    {"id": "S2_NODE_TEMPORAL", "use_edge_causal": False, "use_node_temp": True, "use_inc_agg": False},
    {"id": "S2_INCIDENT_AGG", "use_edge_causal": False, "use_node_temp": False, "use_inc_agg": True},
    {"id": "S2_EDGE_PLUS_TEMP", "use_edge_causal": True, "use_node_temp": True, "use_inc_agg": False},
    {"id": "S2_TEMP_PLUS_AGG", "use_edge_causal": False, "use_node_temp": True, "use_inc_agg": True},
    {"id": "S2_FULL_ABC", "use_edge_causal": True, "use_node_temp": True, "use_inc_agg": True},
]


def main():
    t0 = time.time()
    with open(STAGE1_RESULTS, "r") as f:
        s1 = json.load(f)
    s1_cfg = s1["best_config"]
    print(f"=== Stage 2: Feature Optimization (using Stage 1 winner: {s1['best_experiment_id']}) ===")

    base_datasets = {}
    for ds_seed in DATA_SEEDS:
        g = generate_synthetic_graph(ds_seed, n_steps=2800)
        base_datasets[ds_seed] = build_dataset(graph=g, save_scaler_path=None, hydrate_risk=False, seed=ds_seed)

    results = []
    for exp in STAGE2_EXPERIMENTS:
        seed_metrics = []
        t_exp = time.time()
        for ds_seed in DATA_SEEDS:
            ds = build_stage2_dataset(base_datasets[ds_seed], ds_seed, exp["use_edge_causal"], exp["use_node_temp"], exp["use_inc_agg"])
            _set_reproducible_seed(42)
            train_data, val_data = ds["train_data"], ds["val_data"]
            aug_subgraphs = ds.get("aug_data", [])

            model = BiDirGatedEdgeGATv2(
                train_data.x.shape[1], train_data.edge_attr.shape[1],
                GNN_HYPERPARAMS["hidden_dim"], 16, float(s1_cfg["dropout"]), NUM_CLASSES, True, True
            )
            criterion = _build_stage1_criterion(s1_cfg, train_data.y[train_data.eval_mask])
            optimizer = torch.optim.AdamW(model.parameters(), lr=float(s1_cfg["lr"]), weight_decay=float(s1_cfg["wd"]))
            scheduler = (
                ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=10, min_lr=1e-5)
                if s1_cfg["sched"] == "plateau"
                else CosineAnnealingLR(optimizer, T_max=GNN_HYPERPARAMS["epochs"], eta_min=1e-5)
            )

            best_val_f1, best_state, pat = -1.0, None, 0
            v_mask = val_data.eval_mask.cpu().numpy().astype(bool)
            v_true = val_data.y.cpu().numpy()[v_mask]

            for _ep in range(1, GNN_HYPERPARAMS["epochs"] + 1):
                model.train()
                optimizer.zero_grad()
                logits = model(train_data.x, train_data.edge_index, edge_attr=train_data.edge_attr)
                loss = criterion(logits[train_data.eval_mask], train_data.y[train_data.eval_mask])
                if aug_subgraphs:
                    aug_l, aug_cnt, _ = _compute_v3_augmented_subgraph_loss(model, aug_subgraphs, criterion, torch.device("cpu"))
                    if aug_cnt > 0:
                        loss = loss + 0.15 * aug_l
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    v_preds = model(val_data.x, val_data.edge_index, edge_attr=val_data.edge_attr)[val_data.eval_mask].argmax(dim=-1).cpu().numpy()
                    v_mf1 = float(f1_score(v_true, v_preds, average="macro", zero_division=0))
                if s1_cfg["sched"] == "plateau":
                    scheduler.step(v_mf1)
                else:
                    scheduler.step()
                if v_mf1 > best_val_f1:
                    best_val_f1 = v_mf1
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    pat = 0
                else:
                    pat += 1
                    if pat >= 35:
                        break

            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                p_val = F.softmax(model(val_data.x, val_data.edge_index, edge_attr=val_data.edge_attr), dim=-1).cpu().numpy()
            y_val = val_data.y.cpu().numpy()
            theta = _select_mule_theta_on_val(p_val, y_val, v_mask, beta=1.5)["theta"]
            m = _compute_metrics(p_val, y_val, v_mask, mule_theta=theta)
            seed_metrics.append({
                "data_seed": ds_seed,
                "node_dim": int(train_data.x.shape[1]),
                "edge_dim": int(train_data.edge_attr.shape[1]),
                "val_macro_f1": float(m["f1_score"]),
                "val_mule_precision": float(m["per_class"]["MULE"]["precision"]),
                "val_mule_recall": float(m["per_class"]["MULE"]["recall"]),
                "val_mule_f1": float(m["per_class"]["MULE"]["f1_score"]),
                "val_normal_f1": float(m["per_class"]["NORMAL"]["f1_score"]),
                "val_suspicious_f1": float(m["per_class"]["SUSPICIOUS"]["f1_score"]),
                "val_roc_auc": float(m["mule_roc_auc"] or 0.5),
                "val_pr_auc": float(m["mule_pr_auc"] or 0.0),
            })

        agg = {"id": exp["id"], "config": exp, "duration_sec": round(time.time() - t_exp, 2), "per_data_seed": seed_metrics}
        for k in ("val_macro_f1", "val_mule_precision", "val_mule_recall", "val_mule_f1", "val_normal_f1", "val_suspicious_f1", "val_roc_auc", "val_pr_auc"):
            vals = [r[k] for r in seed_metrics]
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 4)
        agg["balanced_val_score"] = round(
            0.35 * agg["val_macro_f1_mean"] + 0.35 * agg["val_mule_f1_mean"] + 0.30 * agg["val_pr_auc_mean"], 4
        )
        results.append(agg)
        print(
            f"  {exp['id']:18s} | val_macro_f1={agg['val_macro_f1_mean']:.4f} | "
            f"val_mule_f1={agg['val_mule_f1_mean']:.4f} | val_pr_auc={agg['val_pr_auc_mean']:.4f} | bal={agg['balanced_val_score']:.4f}"
        )

    results_sorted = sorted(results, key=lambda x: x["balanced_val_score"], reverse=True)
    best = results_sorted[0]
    with open(os.path.join(STAGE2_DIR, "stage2_results.json"), "w") as f:
        json.dump({
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "stage1_winner": s1["best_experiment_id"],
            "best_experiment_id": best["id"],
            "best_config": best["config"],
            "experiments_ranked": results_sorted,
        }, f, indent=2)
    print(f"Stage 2 complete in {time.time() - t0:.1f}s! Best: {best['id']} (bal={best['balanced_val_score']})")


if __name__ == "__main__":
    main()
