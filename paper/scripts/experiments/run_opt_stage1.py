"""
Stage 1: Loss Function and Training Optimization (Validation-Only Selection).

Keeps BiDirGatedEdgeGATv2 architecture fixed and evaluates 18 controlled configurations
across all 5 independent data seeds [101, 202, 303, 404, 505] on validation splits ONLY.
Never touches test_data during Stage 1.

Saves results to:
  backend/models/adsl_opt_optimization/stage1_loss_optimization/stage1_results.json
  and best checkpoint per data seed under checkpoints/stage1/.
"""

import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from adsl_opt.model_opt import BiDirGatedEdgeGATv2
from gnn_detection.config import EDGE_FEATURE_DIM, GNN_HYPERPARAMS, NODE_FEATURE_DIM, NUM_CLASSES
from gnn_detection.dataset_builder import build_dataset
from gnn_detection.trainer import _set_reproducible_seed
from gnn_detection_v3.losses_v3 import build_v3_criterion
from gnn_detection_v3.trainer_v3 import _compute_v3_augmented_subgraph_loss
from scripts.run_adsl_opt_benchmark import _compute_metrics, _select_mule_theta_on_val
from scripts.run_paper_phase1_phase2 import DATA_SEEDS, generate_synthetic_graph

OPT_DIR = os.path.join(BACKEND_DIR, "models", "adsl_opt_optimization")
STAGE1_DIR = os.path.join(OPT_DIR, "stage1_loss_optimization")
CKPT_DIR = os.path.join(OPT_DIR, "checkpoints", "stage1")
os.makedirs(STAGE1_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)


class BalancedFocalLoss(nn.Module):
    """Focal loss with optional label smoothing and per-class alpha weights."""
    def __init__(self, alpha: torch.Tensor, gamma: float = 1.0, label_smoothing: float = 0.0):
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=self.label_smoothing)
        probs = F.softmax(logits, dim=-1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
        w = self.alpha[targets]
        loss = w * ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


def _build_stage1_criterion(cfg: Dict[str, Any], y_active: torch.Tensor) -> nn.Module:
    counts = np.bincount(y_active.cpu().numpy(), minlength=NUM_CLASSES).astype(float)
    counts = np.maximum(counts, 1.0)
    w_type = cfg.get("weight_type", "inv_pow")

    if w_type == "inv_pow":
        sp = float(cfg.get("smoothing_power", 0.35))
        raw_w = (counts.sum() / (NUM_CLASSES * counts)) ** sp
    elif w_type == "effective_num":
        beta = float(cfg.get("eff_beta", 0.99))
        eff = 1.0 - np.power(beta, counts)
        raw_w = (1.0 - beta) / np.maximum(eff, 1e-8)
    elif w_type == "mule_boost":
        sp = float(cfg.get("smoothing_power", 0.35))
        raw_w = (counts.sum() / (NUM_CLASSES * counts)) ** sp
        raw_w[2] *= float(cfg.get("mule_mult", 1.25))
    elif w_type == "uniform":
        raw_w = np.ones(NUM_CLASSES, dtype=float)
    else:
        raise ValueError(w_type)

    raw_w = raw_w / np.mean(raw_w)
    alpha = torch.tensor(raw_w, dtype=torch.float32)

    if cfg.get("loss_type", "focal") == "ce":
        return nn.CrossEntropyLoss(weight=alpha, label_smoothing=float(cfg.get("label_smoothing", 0.0)))
    return BalancedFocalLoss(alpha=alpha, gamma=float(cfg.get("gamma", 1.0)), label_smoothing=float(cfg.get("label_smoothing", 0.0)))


STAGE1_EXPERIMENTS: List[Dict[str, Any]] = [
    {"id": "S1_CTRL", "loss_type": "focal", "gamma": 1.0, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.0, "lr": 0.0025, "wd": 3e-4, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_G05", "loss_type": "focal", "gamma": 0.5, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.0, "lr": 0.0025, "wd": 3e-4, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_G15", "loss_type": "focal", "gamma": 1.5, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.0, "lr": 0.0025, "wd": 3e-4, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_G20", "loss_type": "focal", "gamma": 2.0, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.0, "lr": 0.0025, "wd": 3e-4, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_LS02", "loss_type": "focal", "gamma": 1.0, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.02, "lr": 0.0025, "wd": 3e-4, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_LS05", "loss_type": "focal", "gamma": 1.0, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.05, "lr": 0.0025, "wd": 3e-4, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_CE35", "loss_type": "ce", "gamma": 0.0, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.0, "lr": 0.0025, "wd": 3e-4, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_CE50", "loss_type": "ce", "gamma": 0.0, "weight_type": "inv_pow", "smoothing_power": 0.50, "label_smoothing": 0.0, "lr": 0.0025, "wd": 3e-4, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_EFF99", "loss_type": "focal", "gamma": 1.0, "weight_type": "effective_num", "eff_beta": 0.99, "label_smoothing": 0.0, "lr": 0.0025, "wd": 3e-4, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_EFF999", "loss_type": "focal", "gamma": 1.0, "weight_type": "effective_num", "eff_beta": 0.999, "label_smoothing": 0.0, "lr": 0.0025, "wd": 3e-4, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_MULE125", "loss_type": "focal", "gamma": 1.0, "weight_type": "mule_boost", "smoothing_power": 0.35, "mule_mult": 1.25, "label_smoothing": 0.0, "lr": 0.0025, "wd": 3e-4, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_LR0003", "loss_type": "focal", "gamma": 1.0, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.0, "lr": 0.0003, "wd": 3e-4, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_LR001", "loss_type": "focal", "gamma": 1.0, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.0, "lr": 0.001, "wd": 3e-4, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_LR003", "loss_type": "focal", "gamma": 1.0, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.0, "lr": 0.003, "wd": 3e-4, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_WD1E4", "loss_type": "focal", "gamma": 1.0, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.0, "lr": 0.0025, "wd": 1e-4, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_WD1E3", "loss_type": "focal", "gamma": 1.0, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.0, "lr": 0.0025, "wd": 1e-3, "dropout": 0.30, "sched": "cosine"},
    {"id": "S1_DO20", "loss_type": "focal", "gamma": 1.0, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.0, "lr": 0.0025, "wd": 3e-4, "dropout": 0.20, "sched": "cosine"},
    {"id": "S1_DO40", "loss_type": "focal", "gamma": 1.0, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.0, "lr": 0.0025, "wd": 3e-4, "dropout": 0.40, "sched": "cosine"},
    {"id": "S1_DO50", "loss_type": "focal", "gamma": 1.0, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.0, "lr": 0.0025, "wd": 3e-4, "dropout": 0.50, "sched": "cosine"},
    {"id": "S1_PLATEAU", "loss_type": "focal", "gamma": 1.0, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.0, "lr": 0.0025, "wd": 3e-4, "dropout": 0.30, "sched": "plateau"},
]


def eval_config_on_val(cfg: Dict[str, Any], datasets: Dict[int, Dict[str, Any]], model_seed: int = 42) -> Dict[str, Any]:
    seed_metrics = []
    t0 = time.time()
    for ds_seed, ds in datasets.items():
        _set_reproducible_seed(model_seed)
        train_data = ds["train_data"]
        val_data = ds["val_data"]
        aug_subgraphs = ds.get("aug_data", [])

        model = BiDirGatedEdgeGATv2(
            NODE_FEATURE_DIM, EDGE_FEATURE_DIM, GNN_HYPERPARAMS["hidden_dim"],
            16, float(cfg["dropout"]), NUM_CLASSES, True, True
        )
        criterion = _build_stage1_criterion(cfg, train_data.y[train_data.eval_mask])
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["wd"]))
        if cfg["sched"] == "plateau":
            scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=10, min_lr=1e-5)
        else:
            scheduler = CosineAnnealingLR(optimizer, T_max=GNN_HYPERPARAMS["epochs"], eta_min=1e-5)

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
                v_logits = model(val_data.x, val_data.edge_index, edge_attr=val_data.edge_attr)
                v_preds = v_logits[val_data.eval_mask].argmax(dim=-1).cpu().numpy()
                v_mf1 = float(f1_score(v_true, v_preds, average="macro", zero_division=0))

            if cfg["sched"] == "plateau":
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
            "val_theta": float(theta),
            "val_macro_f1": float(m["f1_score"]),
            "val_weighted_f1": float(m["f1_weighted"]),
            "val_mule_precision": float(m["per_class"]["MULE"]["precision"]),
            "val_mule_recall": float(m["per_class"]["MULE"]["recall"]),
            "val_mule_f1": float(m["per_class"]["MULE"]["f1_score"]),
            "val_normal_f1": float(m["per_class"]["NORMAL"]["f1_score"]),
            "val_suspicious_f1": float(m["per_class"]["SUSPICIOUS"]["f1_score"]),
            "val_roc_auc": float(m["mule_roc_auc"] or 0.5),
            "val_pr_auc": float(m["mule_pr_auc"] or 0.0),
        })

    # Balanced validation composite score: Macro F1 + MULE F1 + PR-AUC + P/R harmonic
    agg = {"id": cfg["id"], "config": cfg, "duration_sec": round(time.time() - t0, 2), "per_data_seed": seed_metrics}
    for k in ("val_macro_f1", "val_weighted_f1", "val_mule_precision", "val_mule_recall", "val_mule_f1", "val_normal_f1", "val_suspicious_f1", "val_roc_auc", "val_pr_auc"):
        vals = [r[k] for r in seed_metrics]
        agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        agg[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 4)
    agg["balanced_val_score"] = round(
        0.35 * agg["val_macro_f1_mean"] + 0.35 * agg["val_mule_f1_mean"] + 0.30 * agg["val_pr_auc_mean"],
        4,
    )
    return agg


def main():
    t0 = time.time()
    print("=== Stage 1: Loss & Training Optimization (Validation Only) ===")
    datasets = {}
    for ds_seed in DATA_SEEDS:
        g = generate_synthetic_graph(ds_seed, n_steps=2800)
        datasets[ds_seed] = build_dataset(graph=g, save_scaler_path=None, hydrate_risk=False, seed=ds_seed)

    results = []
    for cfg in STAGE1_EXPERIMENTS:
        res = eval_config_on_val(cfg, datasets, model_seed=42)
        results.append(res)
        print(
            f"  {cfg['id']:12s} | val_macro_f1={res['val_macro_f1_mean']:.4f} | "
            f"val_mule_f1={res['val_mule_f1_mean']:.4f} (P={res['val_mule_precision_mean']:.3f}, R={res['val_mule_recall_mean']:.3f}) | "
            f"val_pr_auc={res['val_pr_auc_mean']:.4f} | bal={res['balanced_val_score']:.4f} ({res['duration_sec']}s)"
        )

    results_sorted = sorted(results, key=lambda x: x["balanced_val_score"], reverse=True)
    best = results_sorted[0]
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_duration_sec": round(time.time() - t0, 2),
        "data_seeds": DATA_SEEDS,
        "selection_split": "val_data.eval_mask ONLY",
        "best_experiment_id": best["id"],
        "best_config": best["config"],
        "experiments_ranked": results_sorted,
    }
    out_path = os.path.join(STAGE1_DIR, "stage1_results.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nStage 1 complete in {time.time() - t0:.1f}s! Best: {best['id']} (bal={best['balanced_val_score']})")


if __name__ == "__main__":
    main()
