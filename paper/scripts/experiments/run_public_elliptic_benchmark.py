"""
Phase 7 Public Benchmark Evaluation: EllipticBitcoinDataset (Temporal Split).

Evaluates ADSL OPT (BiDirGatedEdgeGATv2 with unit edge attributes when edges are unattributed),
Original ADSL GATv2, GraphSAGE, and XGBoost on the official PyG EllipticBitcoinDataset:
  - Train: time steps 1..34 (labeled illicit vs licit)
  - Val:   time steps 35..41 (validation-only F_1.5 threshold selection)
  - Test:  time steps 42..49 (untouched held-out future temporal test set)

Runs 3 seeds [42, 123, 456] and saves results to paper/results/phase7_elliptic.json.
"""

import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(BACKEND_DIR)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.datasets import EllipticBitcoinDataset
from xgboost import XGBClassifier

from adsl_opt.model_opt import BiDirGatedEdgeGATv2
from gnn_detection.model import GATv2MuleDetector, GraphSAGEMuleDetector
from gnn_detection.trainer import _set_reproducible_seed

RESULTS_DIR = os.path.join(ROOT_DIR, "paper", "results")
ELLIPTIC_DIR = os.path.join(ROOT_DIR, "paper", "data", "elliptic")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(ELLIPTIC_DIR, exist_ok=True)

SEEDS = [42, 123, 456]


def _select_bin_theta_val(p_illicit: np.ndarray, y_val: np.ndarray, beta: float = 1.5) -> float:
    best_f, best_t = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        pred = (p_illicit >= t).astype(int)
        tp = int(((pred == 1) & (y_val == 1)).sum())
        fp = int(((pred == 1) & (y_val == 0)).sum())
        fn = int(((pred == 0) & (y_val == 1)).sum())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom = (beta ** 2) * p + r
        fb = (1.0 + beta ** 2) * p * r / denom if denom > 0 else 0.0
        if fb > best_f:
            best_f = fb
            best_t = float(t)
    return best_t


def _eval_binary(p_te: np.ndarray, y_te: np.ndarray, theta: float) -> Dict[str, float]:
    pred = (p_te >= theta).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_te, pred, pos_label=1, average="binary", zero_division=0)
    mf1 = f1_score(y_te, pred, average="macro", zero_division=0)
    roc = roc_auc_score(y_te, p_te) if len(np.unique(y_te)) > 1 else 0.5
    pr = average_precision_score(y_te, p_te) if y_te.sum() > 0 else 0.0
    return {
        "theta": round(theta, 3),
        "illicit_precision": round(float(p), 4),
        "illicit_recall": round(float(r), 4),
        "illicit_f1": round(float(f1), 4),
        "macro_f1": round(float(mf1), 4),
        "roc_auc": round(float(roc), 4),
        "pr_auc": round(float(pr), 4),
    }


def main():
    t0 = time.time()
    print("=== Phase 7: EllipticBitcoinDataset Benchmark ===")
    dataset = EllipticBitcoinDataset(root=ELLIPTIC_DIR)
    data = dataset[0]

    # Load exact integer time steps (1..49) from raw elliptic_txs_features.csv (column 1)
    import pandas as pd
    raw_feat_csv = os.path.join(ELLIPTIC_DIR, "raw", "elliptic_txs_features.csv")
    ts = pd.read_csv(raw_feat_csv, header=None, usecols=[1]).iloc[:, 0].to_numpy()
    y_raw = data.y.numpy()  # 0=licit, 1=illicit, 2=unknown
    labeled = (y_raw == 0) | (y_raw == 1)

    train_mask = torch.tensor(labeled & (ts <= 34), dtype=torch.bool)
    val_mask = torch.tensor(labeled & (ts >= 35) & (ts <= 41), dtype=torch.bool)
    test_mask = torch.tensor(labeled & (ts >= 42), dtype=torch.bool)

    # Standardize features using train nodes only
    x_np = data.x.numpy().astype(np.float32)
    mu = x_np[train_mask.numpy()].mean(axis=0, keepdims=True)
    sd = np.maximum(x_np[train_mask.numpy()].std(axis=0, keepdims=True), 1e-6)
    x_norm = torch.tensor((x_np - mu) / sd, dtype=torch.float32)
    y_bin = torch.tensor(np.where(y_raw == 1, 1, 0), dtype=torch.long)

    # Unit 1-D edge attr for BiDirGatedEdgeGATv2
    edge_attr = torch.ones((data.edge_index.shape[1], 1), dtype=torch.float32)
    in_dim = x_norm.shape[1]

    stats_info = {
        "total_nodes": int(data.num_nodes),
        "total_edges": int(data.edge_index.shape[1]),
        "train_labeled": int(train_mask.sum()),
        "train_illicit": int((y_bin[train_mask] == 1).sum()),
        "val_labeled": int(val_mask.sum()),
        "val_illicit": int((y_bin[val_mask] == 1).sum()),
        "test_labeled": int(test_mask.sum()),
        "test_illicit": int((y_bin[test_mask] == 1).sum()),
    }
    print("Dataset stats:", stats_info)

    results: Dict[str, List[Dict[str, float]]] = {
        "XGBoost": [],
        "GraphSAGE": [],
        "Original_ADSL_GATv2": [],
        "ADSL_OPT": [],
    }

    for seed in SEEDS:
        _set_reproducible_seed(seed)
        # 1. XGBoost
        X_tr = x_norm[train_mask].numpy()
        y_tr = y_bin[train_mask].numpy()
        pos_w = float((y_tr == 0).sum()) / max(1.0, float((y_tr == 1).sum()))
        clf = XGBClassifier(
            n_estimators=250, max_depth=6, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, scale_pos_weight=pos_w,
            random_state=seed, n_jobs=2, eval_metric="logloss",
        )
        clf.fit(X_tr, y_tr)
        pv = clf.predict_proba(x_norm[val_mask].numpy())[:, 1]
        pt = clf.predict_proba(x_norm[test_mask].numpy())[:, 1]
        th = _select_bin_theta_val(pv, y_bin[val_mask].numpy(), beta=1.5)
        results["XGBoost"].append(_eval_binary(pt, y_bin[test_mask].numpy(), th))

        # 2. GNNs
        for m_name in ("GraphSAGE", "Original_ADSL_GATv2", "ADSL_OPT"):
            _set_reproducible_seed(seed)
            if m_name == "GraphSAGE":
                model = GraphSAGEMuleDetector(in_dim, 64, 0.30, 2)
                use_edge = False
            elif m_name == "Original_ADSL_GATv2":
                model = GATv2MuleDetector(in_dim, 64, 4, 2, 1, 0.30, 2)
                use_edge = False
            else:
                model = BiDirGatedEdgeGATv2(in_dim, 1, 64, 8, 0.30, 2, True, True)
                use_edge = True

            w_pos = float((y_tr == 0).sum()) / max(1.0, float((y_tr == 1).sum()))
            cw = torch.tensor([1.0, min(10.0, w_pos ** 0.5)], dtype=torch.float32)
            criterion = nn.CrossEntropyLoss(weight=cw)
            opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=3e-4)
            sched = CosineAnnealingLR(opt, T_max=80, eta_min=1e-5)

            best_ap, best_sd = -1.0, None
            for _ep in range(1, 81):
                model.train()
                opt.zero_grad()
                logits = model(x_norm, data.edge_index, edge_attr=edge_attr) if use_edge else model(x_norm, data.edge_index)
                loss = criterion(logits[train_mask], y_bin[train_mask])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()

                model.eval()
                with torch.no_grad():
                    vl = model(x_norm, data.edge_index, edge_attr=edge_attr) if use_edge else model(x_norm, data.edge_index)
                    vp = F.softmax(vl[val_mask], dim=-1)[:, 1].numpy()
                    vap = average_precision_score(y_bin[val_mask].numpy(), vp)
                if vap > best_ap:
                    best_ap = vap
                    best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            if best_sd is not None:
                model.load_state_dict(best_sd)
            model.eval()
            with torch.no_grad():
                fl = model(x_norm, data.edge_index, edge_attr=edge_attr) if use_edge else model(x_norm, data.edge_index)
                probs = F.softmax(fl, dim=-1)[:, 1].numpy()
            th = _select_bin_theta_val(probs[val_mask.numpy()], y_bin[val_mask].numpy(), beta=1.5)
            results[m_name].append(_eval_binary(probs[test_mask.numpy()], y_bin[test_mask].numpy(), th))
        print(f"  Completed seed={seed} ({time.time() - t0:.1f}s)")

    agg = {}
    for m_name, rows in results.items():
        agg[m_name] = {}
        for k in ("illicit_precision", "illicit_recall", "illicit_f1", "macro_f1", "roc_auc", "pr_auc"):
            vals = [r[k] for r in rows]
            agg[m_name][f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[m_name][f"{k}_std"] = round(float(np.std(vals, ddof=1)), 4)

    with open(os.path.join(RESULTS_DIR, "phase7_elliptic.json"), "w") as f:
        json.dump({"generated_at": datetime.now(timezone.utc).isoformat(), "stats": stats_info, "summary": agg, "raw": results}, f, indent=2)
    print(f"Saved phase7_elliptic.json in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
