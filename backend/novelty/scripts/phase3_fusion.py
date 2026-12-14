"""
Phase 3: Supervised vs. Novelty vs. Combined Fusion Benchmark.

Compares on identical test_known and test_heldout graphs (5 data seeds x 3 model seeds):
  1. Supervised only:
       - XGBoost (22 node features)
       - ADSL OPT (BiDirGatedEdgeGATv2, 22 node + 10 edge features)
       - Sup_Blend (0.57 XGBoost + 0.43 ADSL OPT, matching 0.40:0.30 live weights)
  2. Novelty only (trained STRICTLY on normal-only train, NEVER sees any mule):
       - EdgeGAE (22 node + 10 edge features)
  3. Combined Fusion:
       - Fusion_OR_matched : (Sup_Blend > thr_2.5%) OR (EdgeGAE > thr_2.5%)  [~5% FPR budget]
       - Fusion_OR_union   : (Sup_Blend > thr_5%)   OR (EdgeGAE > thr_5%)
       - Fusion_Blend      : 0.35 * norm(XGBoost) + 0.35 * norm(ADSL_OPT) + 0.30 * norm(EdgeGAE)
       - Fusion_ExtraFeat  : XGBoost trained on [22 node features + EdgeGAE novelty score]

Fairness protocol
-----------------
* Supervised models are trained on `train_sup` (normal 0-55% + KNOWN patterns injected
  in 0-55%) and validated on `val_sup` (normal 0-70% + KNOWN patterns in 0-70%).
  They NEVER see any held-out topology during training or validation.
* EdgeGAE is trained STRICTLY on normal-only `train` (0-55%) and early-stopped on
  normal-only `val` (0-70%).
* Every variant's decision threshold is selected strictly on normal active accounts in
  `val` at 5% FPR (and 1% FPR) so recall/precision/FPR comparisons are apples-to-apples.

Reproduce (from backend/):
    python -m novelty.scripts.phase3_fusion --data-seeds 101 202 303 404 505 --model-seeds 42 123 456
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from adsl_opt.model_opt import BiDirGatedEdgeGATv2  # noqa: E402
from gnn_detection.graph_features import (  # noqa: E402
    build_pyg_tensors_from_graph,
    compute_training_norm_params,
)

from novelty.dataset_gen import (  # noqa: E402
    DatasetConfig,
    POSITIVE_ROLES,
    _inject_known,
    build_dataset,
    build_graph,
)
from novelty.evaluation import aggregate_runs, evaluate_node_scores, select_val_thresholds  # noqa: E402
from novelty.features import SafeStandardScaler, build_feature_bundle  # noqa: E402
from novelty.models import EdgeGAEScorer, set_model_seed  # noqa: E402
from novelty.world import BackgroundConfig, World  # noqa: E402

ARTIFACT_DIR = Path(BACKEND_DIR) / "novelty" / "artifacts" / "phase3"

VARIANT_ORDER = [
    "XGBoost (Sup)",
    "ADSL_OPT (Sup)",
    "Sup_Blend (XGB+OPT)",
    "EdgeGAE (Novelty)",
    "Fusion_OR_matched",
    "Fusion_OR_union",
    "Fusion_Blend",
    "Fusion_ExtraFeat",
]

METRIC_KEYS = [
    "roc_auc",
    "pr_auc",
    "recall@fpr_5",
    "precision@fpr_5",
    "actual_fpr@fpr_5",
    "recall@fpr_1",
    "precision@fpr_1",
]


def md_table(headers: List[str], rows: List[List[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def fmt_ms(agg: Dict[str, Dict[str, float]], key: str) -> str:
    if key not in agg:
        return "n/a"
    return f"{agg[key]['mean']:.4f} ± {agg[key]['std']:.4f}"


def _build_supervised_train_val(ds: Any, seed: int) -> Tuple[Any, np.ndarray, Any, np.ndarray]:
    """
    Constructs supervised training (0-55%) and validation (0-70%) graphs by adding
    KNOWN-only mule patterns (from patterns.py) onto the exact same normal base
    graphs. Held-out topologies are NEVER touched.
    """
    tl = ds.manifest["timeline"]
    t_start = datetime.fromisoformat(tl["start"])
    t_train = datetime.fromisoformat(tl["t_train"])
    t_val = datetime.fromisoformat(tl["t_val"])

    world = World(seed, n_per_bank=ds.config.n_per_bank)

    # Inject KNOWN patterns into train window (0-55%) and val window (55-70%)
    tr_k_ev, tr_k_truth, _, _ = _inject_known(
        world, seed + 10000, ds.config.known_instances_per_pattern * 2, t_start + timedelta(days=2), t_train
    )
    va_k_ev, va_k_truth, _, _ = _inject_known(
        world, seed + 20000, ds.config.known_instances_per_pattern, t_train, t_val
    )

    def _add_known_to_graph(base_graph: Any, extra_events: List[Any], prefix: str) -> Any:
        # Clone existing graph transactions + append known events chronologically
        g_copy = copy.deepcopy(base_graph)
        # Rebuild cleanly via TransactionNetworkGraph to keep dwell times consistent
        from novelty.events import Event
        all_evs: List[Event] = []
        seen_ids = set()
        for u, v, d in g_copy.edges(data=True):
            for r in d.get("tx_records") or []:
                tid = r["transaction_id"]
                if tid in seen_ids:
                    continue
                seen_ids.add(tid)
                all_evs.append(Event(
                    ts=r["timestamp"], sender=u, receiver=v,
                    amount=int(r["amount"]), tx_type=r["transaction_type"],
                    family="normal", topology="BASE", tx_id=tid,
                ))
        for i, e in enumerate(sorted(extra_events, key=lambda x: (x.ts, x.sender, x.receiver))):
            e.tx_id = f"{prefix}{seed}-{i:05d}"
            all_evs.append(e)
        return build_graph(world, all_evs)

    g_tr_sup = _add_known_to_graph(ds.graphs["train"], tr_k_ev, "ST")
    g_va_sup = _add_known_to_graph(ds.graphs["val"], tr_k_ev + va_k_ev, "SV")

    tr_pos = {r["account_id"] for r in tr_k_truth if r["role"] in POSITIVE_ROLES}
    va_pos = {r["account_id"] for r in (tr_k_truth + va_k_truth) if r["role"] in POSITIVE_ROLES}

    node_ids = sorted(g_tr_sup.nodes(), key=str)
    y_tr = np.array([1 if a in tr_pos else 0 for a in node_ids], dtype=np.int64)
    y_va = np.array([1 if a in va_pos else 0 for a in node_ids], dtype=np.int64)
    return g_tr_sup, y_tr, g_va_sup, y_va


def _extract_sup_tensors(
    g_tr_sup: Any,
    g_va_sup: Any,
    norm_params: Dict[str, float],
    x_scaler: SafeStandardScaler,
    e_scaler: SafeStandardScaler,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    out = []
    for g in (g_tr_sup, g_va_sup):
        t = build_pyg_tensors_from_graph(g, norm_params=norm_params, canonical_order=True)
        x = x_scaler.transform(np.array(t["x"], dtype=np.float32))
        ei = np.array(t["edge_index"], dtype=np.int64)
        ea = e_scaler.transform(np.array(t["edge_attr"], dtype=np.float32))
        out.append((x, ei, ea))
    return out[0], out[1]


def _train_adsl_opt(
    tr_tup: Tuple[np.ndarray, np.ndarray, np.ndarray],
    y_tr: np.ndarray,
    va_tup: Tuple[np.ndarray, np.ndarray, np.ndarray],
    y_va: np.ndarray,
    seed: int,
    epochs: int = 70,
) -> BiDirGatedEdgeGATv2:
    set_model_seed(seed)
    device = torch.device("cpu")
    x_tr, ei_tr, ea_tr = [torch.tensor(a, dtype=dt, device=device) for a, dt in zip(tr_tup, (torch.float32, torch.long, torch.float32))]
    x_va, ei_va, ea_va = [torch.tensor(a, dtype=dt, device=device) for a, dt in zip(va_tup, (torch.float32, torch.long, torch.float32))]
    yt = torch.tensor(y_tr, dtype=torch.long, device=device)
    yv = torch.tensor(y_va, dtype=torch.long, device=device)

    model = BiDirGatedEdgeGATv2(
        node_feature_dim=x_tr.shape[1],
        edge_feature_dim=ea_tr.shape[1],
        hidden_dim=64,
        edge_emb_dim=16,
        dropout=0.30,
        num_classes=2,
    ).to(device)

    pos_cnt = max(1, int(y_tr.sum()))
    neg_cnt = max(1, int((y_tr == 0).sum()))
    pos_w = min(20.0, (neg_cnt / pos_cnt) ** 0.5)
    weights = torch.tensor([1.0, pos_w], dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-4)
    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    wait = 0

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(x_tr, ei_tr, edge_attr=ea_tr)
        loss = F.cross_entropy(logits, yt, weight=weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            v_logits = model(x_va, ei_va, edge_attr=ea_va)
            v_prob = F.softmax(v_logits, dim=-1)[:, 1].cpu().numpy()
            v_auc = float(roc_auc_score(y_va, v_prob)) if len(np.unique(y_va)) == 2 else 0.5
        if v_auc > best_auc + 1e-4:
            best_auc = v_auc
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= 15:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def _predict_opt(model: BiDirGatedEdgeGATv2, tensors: Any) -> np.ndarray:
    x, ei, ea = tensors.to_torch(torch.device("cpu"))
    logits = model(x, ei, edge_attr=ea)
    return F.softmax(logits, dim=-1)[:, 1].cpu().numpy().astype(np.float64)


def _z_norm_on_val(val_scores: np.ndarray, val_mask: np.ndarray, *arrays: np.ndarray) -> List[np.ndarray]:
    ref = np.asarray(val_scores, dtype=np.float64)[val_mask]
    mu = float(ref.mean())
    sd = max(1e-6, float(ref.std()))
    return [((np.asarray(a, dtype=np.float64) - mu) / sd) for a in arrays]


def _eval_binary_predictions(
    pred_5: np.ndarray,
    pred_1: np.ndarray,
    continuous_score: np.ndarray,
    id_to_idx: Dict[str, int],
    eval_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    idxs = np.array([id_to_idx[r["account_id"]] for r in eval_rows], dtype=int)
    y_true = np.array([int(r["y"]) for r in eval_rows], dtype=int)
    y_score = np.nan_to_num(continuous_score[idxs], nan=0.0)
    has_both = len(np.unique(y_true)) == 2
    out: Dict[str, Any] = {
        "roc_auc": float(roc_auc_score(y_true, y_score)) if has_both else 0.5,
        "pr_auc": float(average_precision_score(y_true, y_score)) if has_both else 0.0,
    }
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    for tag, pred_full in (("fpr_5", pred_5), ("fpr_1", pred_1)):
        pred = pred_full[idxs]
        tp = int((pred & pos_mask).sum())
        fp = int((pred & neg_mask).sum())
        fn = int((~pred & pos_mask).sum())
        tn = int((~pred & neg_mask).sum())
        out[f"recall@{tag}"] = tp / max(1, tp + fn)
        out[f"precision@{tag}"] = tp / max(1, tp + fp)
        out[f"actual_fpr@{tag}"] = fp / max(1, fp + tn)
        # Per-topology & lookalike breakdown
        topo_hits: Dict[str, List[int]] = {}
        look_hits: Dict[str, List[int]] = {}
        for row, p in zip(eval_rows, pred):
            if row["y"] == 1:
                topo_hits.setdefault(row["topology"], []).append(int(p))
            elif row["is_lookalike"]:
                look_hits.setdefault(row["lookalike_kind"], []).append(int(p))
        out[f"per_topology_recall@{tag}"] = {k: float(np.mean(v)) for k, v in sorted(topo_hits.items())}
        out[f"lookalike_fpr@{tag}"] = {k: float(np.mean(v)) for k, v in sorted(look_hits.items())}
    return out


def run_phase3(
    data_seeds: List[int],
    model_seeds: List[int],
    n_per_bank: int = 600,
    scale: float = 1.0,
    epochs: int = 75,
) -> Dict[str, Any]:
    t0 = time.time()
    cfg = DatasetConfig(n_per_bank=n_per_bank, background=BackgroundConfig(scale=scale))
    runs: Dict[str, List[Dict[str, Any]]] = {v: [] for v in VARIANT_ORDER}

    for d_seed in data_seeds:
        t_ds = time.time()
        print(f"[phase3] seed={d_seed} building normal + supervised splits ...", flush=True)
        ds = build_dataset(d_seed, cfg)
        bundle = build_feature_bundle(ds, "full22")
        tr, va = bundle["train"], bundle["val"]
        te_k, te_h = bundle["test_known"], bundle["test_heldout"]
        known_rows = ds.eval_rows("test_known")
        heldout_rows = ds.eval_rows("test_heldout")

        # Build supervised train/val graphs (KNOWN topologies only) using train-only norm/scalers
        g_tr_sup, y_tr_sup, g_va_sup, y_va_sup = _build_supervised_train_val(ds, d_seed)
        norm_params = compute_training_norm_params(ds.graphs["train"])
        x_scaler = SafeStandardScaler().fit(tr.x_raw[tr.active_mask])
        e_scaler = SafeStandardScaler().fit(
            np.array(build_pyg_tensors_from_graph(ds.graphs["train"], norm_params=norm_params, canonical_order=True)["edge_attr"], dtype=np.float32)
        )
        tr_sup_tup, va_sup_tup = _extract_sup_tensors(g_tr_sup, g_va_sup, norm_params, x_scaler, e_scaler)

        # Wrap supervised tensors as GraphTensors for EdgeGAE scoring (for Fusion_ExtraFeat)
        from novelty.features import GraphTensors
        tr_sup_gt = GraphTensors(tr_sup_tup[0], tr_sup_tup[0], tr_sup_tup[1], tr_sup_tup[2], tr.node_ids, tr.id_to_idx, tr.active_mask, tr.feature_names)
        va_sup_gt = GraphTensors(va_sup_tup[0], va_sup_tup[0], va_sup_tup[1], va_sup_tup[2], va.node_ids, va.id_to_idx, va.active_mask, va.feature_names)

        for m_seed in model_seeds:
            # 1. XGBoost (Supervised only on known patterns)
            pos_w = max(1.0, float((y_tr_sup == 0).sum()) / max(1, int(y_tr_sup.sum())))
            xgb = XGBClassifier(
                n_estimators=150, max_depth=4, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.85, scale_pos_weight=pos_w,
                eval_metric="logloss", random_state=m_seed, n_jobs=1,
            )
            xgb.fit(tr_sup_tup[0], y_tr_sup)
            s_xgb_va = xgb.predict_proba(va.x)[:, 1].astype(np.float64)
            s_xgb_k = xgb.predict_proba(te_k.x)[:, 1].astype(np.float64)
            s_xgb_h = xgb.predict_proba(te_h.x)[:, 1].astype(np.float64)

            # 2. ADSL OPT (BiDirGatedEdgeGATv2, Supervised only on known patterns)
            opt_model = _train_adsl_opt(tr_sup_tup, y_tr_sup, va_sup_tup, y_va_sup, seed=m_seed, epochs=epochs)
            s_opt_va = _predict_opt(opt_model, va)
            s_opt_k = _predict_opt(opt_model, te_k)
            s_opt_h = _predict_opt(opt_model, te_h)

            # 3. EdgeGAE (Novelty only — trained STRICTLY on normal-only train/val)
            gae = EdgeGAEScorer(seed=m_seed, epochs=epochs).fit(tr, va)
            s_gae_va = gae.score_nodes(va)
            s_gae_k = gae.score_nodes(te_k)
            s_gae_h = gae.score_nodes(te_h)

            # Z-normalize all 3 scores strictly using normal-only `val` active nodes
            z_xgb_va, z_xgb_k, z_xgb_h = _z_norm_on_val(s_xgb_va, va.active_mask, s_xgb_va, s_xgb_k, s_xgb_h)
            z_opt_va, z_opt_k, z_opt_h = _z_norm_on_val(s_opt_va, va.active_mask, s_opt_va, s_opt_k, s_opt_h)
            z_gae_va, z_gae_k, z_gae_h = _z_norm_on_val(s_gae_va, va.active_mask, s_gae_va, s_gae_k, s_gae_h)

            # Sup_Blend (0.57 XGB + 0.43 OPT, matching 0.40:0.30 live weights)
            s_sup_va = 0.57 * z_xgb_va + 0.43 * z_opt_va
            s_sup_k = 0.57 * z_xgb_k + 0.43 * z_opt_k
            s_sup_h = 0.57 * z_xgb_h + 0.43 * z_opt_h

            # Fusion_Blend (b1: extra term in final blend: 0.35 XGB + 0.35 OPT + 0.30 EdgeGAE)
            s_bl_va = 0.35 * z_xgb_va + 0.35 * z_opt_va + 0.30 * z_gae_va
            s_bl_k = 0.35 * z_xgb_k + 0.35 * z_opt_k + 0.30 * z_gae_k
            s_bl_h = 0.35 * z_xgb_h + 0.35 * z_opt_h + 0.30 * z_gae_h

            # Fusion_ExtraFeat (b2: EdgeGAE novelty score as an extra feature to XGBoost)
            nov_tr_sup = gae.score_nodes(tr_sup_gt).reshape(-1, 1)
            x_tr_meta = np.hstack([tr_sup_tup[0], nov_tr_sup])
            xgb_meta = XGBClassifier(
                n_estimators=150, max_depth=4, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.85, scale_pos_weight=pos_w,
                eval_metric="logloss", random_state=m_seed, n_jobs=1,
            )
            xgb_meta.fit(x_tr_meta, y_tr_sup)
            s_ef_va = xgb_meta.predict_proba(np.hstack([va.x, s_gae_va.reshape(-1, 1)]))[:, 1].astype(np.float64)
            s_ef_k = xgb_meta.predict_proba(np.hstack([te_k.x, s_gae_k.reshape(-1, 1)]))[:, 1].astype(np.float64)
            s_ef_h = xgb_meta.predict_proba(np.hstack([te_h.x, s_gae_h.reshape(-1, 1)]))[:, 1].astype(np.float64)

            # Score-based variants evaluated at 1% and 5% normal-only val FPR
            score_variants = {
                "XGBoost (Sup)": (s_xgb_va, s_xgb_k, s_xgb_h),
                "ADSL_OPT (Sup)": (s_opt_va, s_opt_k, s_opt_h),
                "Sup_Blend (XGB+OPT)": (s_sup_va, s_sup_k, s_sup_h),
                "EdgeGAE (Novelty)": (s_gae_va, s_gae_k, s_gae_h),
                "Fusion_Blend": (s_bl_va, s_bl_k, s_bl_h),
                "Fusion_ExtraFeat": (s_ef_va, s_ef_k, s_ef_h),
            }
            for vname, (sv, sk, sh) in score_variants.items():
                thrs = select_val_thresholds(sv, va.active_mask, fpr_targets=(0.01, 0.05))
                runs[vname].append({
                    "data_seed": d_seed, "model_seed": m_seed,
                    "test_known": evaluate_node_scores(sk, te_k.id_to_idx, known_rows, thrs),
                    "test_heldout": evaluate_node_scores(sh, te_h.id_to_idx, heldout_rows, thrs),
                })

            # Fusion_OR_matched: (Sup_Blend > thr_2.5%) OR (EdgeGAE > thr_2.5%) [targets ~5% FPR]
            # and at 1% budget: (Sup_Blend > thr_0.5%) OR (EdgeGAE > thr_0.5%)
            t_sup_m5 = float(np.quantile(s_sup_va[va.active_mask], 1.0 - 0.025))
            t_gae_m5 = float(np.quantile(s_gae_va[va.active_mask], 1.0 - 0.025))
            t_sup_m1 = float(np.quantile(s_sup_va[va.active_mask], 1.0 - 0.005))
            t_gae_m1 = float(np.quantile(s_gae_va[va.active_mask], 1.0 - 0.005))
            max_k = np.maximum(s_sup_k - t_sup_m5, s_gae_k - t_gae_m5)
            max_h = np.maximum(s_sup_h - t_sup_m5, s_gae_h - t_gae_m5)
            runs["Fusion_OR_matched"].append({
                "data_seed": d_seed, "model_seed": m_seed,
                "test_known": _eval_binary_predictions(
                    (s_sup_k > t_sup_m5) | (s_gae_k > t_gae_m5),
                    (s_sup_k > t_sup_m1) | (s_gae_k > t_gae_m1),
                    max_k, te_k.id_to_idx, known_rows,
                ),
                "test_heldout": _eval_binary_predictions(
                    (s_sup_h > t_sup_m5) | (s_gae_h > t_gae_m5),
                    (s_sup_h > t_sup_m1) | (s_gae_h > t_gae_m1),
                    max_h, te_h.id_to_idx, heldout_rows,
                ),
            })

            # Fusion_OR_union: (Sup_Blend > thr_5%) OR (EdgeGAE > thr_5%)
            t_sup_5 = float(np.quantile(s_sup_va[va.active_mask], 1.0 - 0.05))
            t_gae_5 = float(np.quantile(s_gae_va[va.active_mask], 1.0 - 0.05))
            t_sup_1 = float(np.quantile(s_sup_va[va.active_mask], 1.0 - 0.01))
            t_gae_1 = float(np.quantile(s_gae_va[va.active_mask], 1.0 - 0.01))
            runs["Fusion_OR_union"].append({
                "data_seed": d_seed, "model_seed": m_seed,
                "test_known": _eval_binary_predictions(
                    (s_sup_k > t_sup_5) | (s_gae_k > t_gae_5),
                    (s_sup_k > t_sup_1) | (s_gae_k > t_gae_1),
                    np.maximum(s_sup_k - t_sup_5, s_gae_k - t_gae_5), te_k.id_to_idx, known_rows,
                ),
                "test_heldout": _eval_binary_predictions(
                    (s_sup_h > t_sup_5) | (s_gae_h > t_gae_5),
                    (s_sup_h > t_sup_1) | (s_gae_h > t_gae_1),
                    np.maximum(s_sup_h - t_sup_5, s_gae_h - t_gae_5), te_h.id_to_idx, heldout_rows,
                ),
            })

        print(f"[phase3] seed={d_seed} done in {time.time() - t_ds:.1f}s", flush=True)

    summary = {}
    for v in VARIANT_ORDER:
        vr = runs[v]
        summary[v] = {
            "n_runs": len(vr),
            "test_known": aggregate_runs([r["test_known"] for r in vr], METRIC_KEYS),
            "test_heldout": aggregate_runs([r["test_heldout"] for r in vr], METRIC_KEYS),
            "heldout_per_topology_recall@fpr_5": _agg_nested(
                [r["test_heldout"]["per_topology_recall@fpr_5"] for r in vr]
            ),
            "heldout_lookalike_fpr@fpr_5": _agg_nested(
                [r["test_heldout"]["lookalike_fpr@fpr_5"] for r in vr]
            ),
        }

    meta = {
        "command": "python -m novelty.scripts.phase3_fusion " + " ".join(sys.argv[1:]),
        "data_seeds": data_seeds,
        "model_seeds": model_seeds,
        "total_seconds": round(time.time() - t0, 2),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        },
    }
    return {"meta": meta, "summary": summary, "runs": runs}


def _agg_nested(dicts: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = sorted({k for d in dicts for k in d})
    return aggregate_runs(dicts, keys)


def render_report(payload: Dict[str, Any]) -> str:
    meta = payload["meta"]
    summary = payload["summary"]
    L = [
        "# Phase 3: Supervised vs. Novelty vs. Combined Fusion",
        "",
        "5 data seeds × 3 model seeds (15 runs per variant). Supervised models (`XGBoost`, "
        "`ADSL_OPT`) were trained on `normal + known` topologies only (never seeing held-out "
        "topologies). `EdgeGAE` was trained strictly on normal-only traffic. All thresholds "
        "were set on normal-only `val` active accounts at 5% FPR (and 1% FPR).",
        "",
        "## Run metadata",
        "",
        "```json",
        json.dumps(meta, indent=2),
        "```",
        "",
        "## Known vs. Held-Out Comparison @ 5% Normal Val-FPR",
        "",
    ]
    hdr = [
        "Variant",
        "Known ROC-AUC", "Known Rec@5%", "Known Prec@5%",
        "Held-Out ROC-AUC", "Held-Out Rec@5%", "Held-Out Prec@5%",
        "Innocent FPR@5%",
    ]
    rows = []
    for v in VARIANT_ORDER:
        tk = summary[v]["test_known"]
        th = summary[v]["test_heldout"]
        rows.append([
            v,
            fmt_ms(tk, "roc_auc"), fmt_ms(tk, "recall@fpr_5"), fmt_ms(tk, "precision@fpr_5"),
            fmt_ms(th, "roc_auc"), fmt_ms(th, "recall@fpr_5"), fmt_ms(th, "precision@fpr_5"),
            fmt_ms(th, "actual_fpr@fpr_5"),
        ])
    L += [md_table(hdr, rows), ""]

    topos = sorted({k for v in VARIANT_ORDER for k in summary[v]["heldout_per_topology_recall@fpr_5"]})
    if topos:
        L += ["## Held-Out Per-Topology Recall @ 5% Val-FPR", ""]
        rows = [[v] + [fmt_ms(summary[v]["heldout_per_topology_recall@fpr_5"], t) for t in topos] for v in VARIANT_ORDER]
        L += [md_table(["Variant"] + topos, rows), ""]

    looks = sorted({k for v in VARIANT_ORDER for k in summary[v]["heldout_lookalike_fpr@fpr_5"]})
    if looks:
        L += ["## False-Positive Impact on Innocent Lookalikes @ 5% Val-FPR", ""]
        rows = [[v] + [fmt_ms(summary[v]["heldout_lookalike_fpr@fpr_5"], k) for k in looks] for v in VARIANT_ORDER]
        L += [md_table(["Variant"] + [k.replace("LOOKALIKE_", "") for k in looks], rows), ""]

    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-seeds", type=int, nargs="+", default=[101, 202, 303, 404, 505])
    ap.add_argument("--model-seeds", type=int, nargs="+", default=[42, 123, 456])
    ap.add_argument("--n-per-bank", type=int, default=600)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=75)
    args = ap.parse_args()

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    payload = run_phase3(
        data_seeds=args.data_seeds,
        model_seeds=args.model_seeds,
        n_per_bank=args.n_per_bank,
        scale=args.scale,
        epochs=args.epochs,
    )
    (ARTIFACT_DIR / "phase3_results.json").write_text(json.dumps(payload, indent=2, default=str))
    md = render_report(payload)
    (ARTIFACT_DIR / "phase3_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
