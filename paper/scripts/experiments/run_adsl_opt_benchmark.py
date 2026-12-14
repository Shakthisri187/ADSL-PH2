"""
ADSL OPT — Full Architecture Training, Ablation, Calibration & Benchmark Suite.

Saves all checkpoints, metadata, plots, and results exclusively under:
  backend/models/adsl_opt/

Preserves all V1, V2, V3 artifacts and PostgreSQL databases untouched.
"""

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from torch.optim.lr_scheduler import CosineAnnealingLR

from adsl_opt.model_opt import BiDirGatedEdgeGATv2
from gnn_detection.config import (
    ABLATION_RESULTS_PATH_V2,
    BENCHMARK_RESULTS_PATH_V2,
    EDGE_FEATURE_DIM,
    GNN_HYPERPARAMS,
    LABEL_MULE,
    METADATA_PATH,
    METADATA_PATH_V2,
    MODEL_PATH,
    MODEL_PATH_V2,
    MODELS_DIR,
    NODE_FEATURE_DIM,
    NUM_CLASSES,
    SCALER_PATH_V2,
)
from gnn_detection.dataset_builder import build_dataset
from gnn_detection.trainer import _evaluate, _resolve_eval_mask, _set_reproducible_seed
from gnn_detection_v3.config_v3 import V3_SEEDS
from gnn_detection_v3.losses_v3 import build_v3_criterion
from gnn_detection_v3.model_v3 import compute_gate_diagnostics
from gnn_detection_v3.trainer_v3 import _compute_v3_augmented_subgraph_loss
from simulator.db_connection import BANK_NAMES, get_bank_connection

ADSL_OPT_DIR = os.path.join(MODELS_DIR, "adsl_opt")
PLOTS_DIR = os.path.join(ADSL_OPT_DIR, "plots")
RESULTS_PATH = os.path.join(ADSL_OPT_DIR, "adsl_opt_benchmark_results.json")

PROTECTED_FILES: Dict[str, str] = {
    "v1_checkpoint": MODEL_PATH,
    "v1_metadata": METADATA_PATH,
    "v2_checkpoint": MODEL_PATH_V2,
    "v2_metadata": METADATA_PATH_V2,
    "v2_scaler": SCALER_PATH_V2,
    "c4b_ablation_results": ABLATION_RESULTS_PATH_V2,
    "c4c_benchmark_results": BENCHMARK_RESULTS_PATH_V2,
}

VAL_CANDIDATES: List[Dict[str, Any]] = [
    {"id": "C1", "lr": 0.0025, "dropout": 0.30, "weight_decay": 3e-4, "loss": {"type": "focal", "gamma": 1.0, "smoothing_power": 0.25}},
    {"id": "C2", "lr": 0.0025, "dropout": 0.30, "weight_decay": 3e-4, "loss": {"type": "focal", "gamma": 1.0, "smoothing_power": 0.35}},
    {"id": "C3", "lr": 0.0025, "dropout": 0.30, "weight_decay": 3e-4, "loss": {"type": "focal", "gamma": 1.0, "smoothing_power": 0.50}},
    {"id": "C4", "lr": 0.0025, "dropout": 0.30, "weight_decay": 3e-4, "loss": {"type": "ce_weighted", "smoothing_power": 0.40}},
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_db_counts() -> Dict[str, Dict[str, int]]:
    counts: Dict[str, Dict[str, int]] = {}
    for bank in BANK_NAMES:
        conn = get_bank_connection(bank)
        cur = conn.cursor()
        counts[bank] = {}
        for tbl in ("accounts", "transactions", "risk_assessments", "account_risk_profiles"):
            cur.execute(f"SELECT COUNT(*) FROM {tbl}")
            counts[bank][tbl] = int(cur.fetchone()[0])
        cur.close()
        conn.close()
    return counts


def _compute_metrics(probs: np.ndarray, y_all: np.ndarray, mask: np.ndarray, mule_theta: float = None) -> Dict[str, Any]:
    p_sub = probs[mask]
    y_true = y_all[mask]
    if mule_theta is None:
        y_pred = np.argmax(p_sub, axis=1)
    else:
        # Recall-calibrated MULE decision: if P(MULE) >= theta, predict MULE; else argmax(NORMAL, SUSPICIOUS)
        non_mule_pred = np.argmax(p_sub[:, :2], axis=1)
        y_pred = np.where(p_sub[:, LABEL_MULE] >= mule_theta, LABEL_MULE, non_mule_pred)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    prec_per, rec_per, f1_per, sup_per = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0
    )
    active_f1s = [float(f1_per[i]) for i in range(3) if int(sup_per[i]) > 0]
    active_macro_f1 = float(np.mean(active_f1s)) if active_f1s else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()

    y_bin = (y_true == LABEL_MULE).astype(int)
    p_mule = p_sub[:, LABEL_MULE]
    roc_auc = round(float(roc_auc_score(y_bin, p_mule)), 4) if 0 < y_bin.sum() < len(y_bin) else None
    pr_auc = round(float(average_precision_score(y_bin, p_mule)), 4) if 0 < y_bin.sum() < len(y_bin) else None

    per_class = {
        cname: {
            "precision": round(float(prec_per[i]), 4),
            "recall": round(float(rec_per[i]), 4),
            "f1_score": round(float(f1_per[i]), 4),
            "support": int(sup_per[i]),
        }
        for i, cname in enumerate(["NORMAL", "SUSPICIOUS", "MULE"])
    }
    return {
        "evaluated_nodes": int(mask.sum()),
        "accuracy": round(acc, 4),
        "f1_score": round(macro_f1, 4),
        "f1_weighted": round(weighted_f1, 4),
        "active_macro_f1": round(active_macro_f1, 4),
        "mule_roc_auc": roc_auc,
        "mule_pr_auc": pr_auc,
        "confusion_matrix": cm,
        "per_class": per_class,
    }


def _select_mule_theta_on_val(probs_val: np.ndarray, y_val: np.ndarray, val_mask: np.ndarray, beta: float = 1.5) -> Dict[str, Any]:
    p_m = probs_val[val_mask, LABEL_MULE]
    y_m = (y_val[val_mask] == LABEL_MULE).astype(int)
    b2 = beta * beta
    best = (-1.0, 0.5, 0.0, 0.0, 0.0)
    for theta in np.round(np.arange(0.25, 0.76, 0.01), 2):
        pred = (p_m >= theta).astype(int)
        tp = int(np.sum((pred == 1) & (y_m == 1)))
        fp = int(np.sum((pred == 1) & (y_m == 0)))
        fn = int(np.sum((pred == 0) & (y_m == 1)))
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        fb = ((1 + b2) * p * r / (b2 * p + r)) if (b2 * p + r) > 0 else 0.0
        if fb > best[0]:
            best = (fb, float(theta), p, r, f1)
    return {
        "theta": best[1],
        "beta": beta,
        "val_f_beta": round(best[0], 4),
        "val_mule_prec": round(best[2], 4),
        "val_mule_rec": round(best[3], 4),
        "val_mule_f1": round(best[4], 4),
    }


def train_opt_run(
    cfg: Dict[str, Any],
    dataset: Dict[str, Any],
    seed: int,
    save_dir: str,
    tag: str,
    use_bidirectional: bool = True,
    use_edge_pooling: bool = True,
    zero_edge_attr: bool = False,
) -> Tuple[Dict[str, Any], np.ndarray]:
    _set_reproducible_seed(seed)
    device = torch.device("cpu")
    t0 = time.time()

    train_data = dataset["train_data"]
    val_data = dataset["val_data"]
    test_data = dataset["test_data"]
    aug_data = dataset.get("aug_data", [])

    train_mask = _resolve_eval_mask(train_data, "eval_mask")
    val_mask = _resolve_eval_mask(val_data, "eval_mask")
    test_mask = _resolve_eval_mask(test_data, "eval_mask")

    _set_reproducible_seed(seed)
    model = BiDirGatedEdgeGATv2(
        node_feature_dim=NODE_FEATURE_DIM,
        edge_feature_dim=EDGE_FEATURE_DIM,
        hidden_dim=GNN_HYPERPARAMS["hidden_dim"],
        edge_emb_dim=16,
        dropout=float(cfg["dropout"]),
        num_classes=NUM_CLASSES,
        use_bidirectional=use_bidirectional,
        use_edge_pooling=use_edge_pooling,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion, loss_meta = build_v3_criterion(
        loss_config=cfg["loss"],
        active_train_labels=train_data.y[train_mask],
        num_classes=NUM_CLASSES,
        device=device,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = CosineAnnealingLR(optimizer, T_max=80, eta_min=1e-4)

    x_tr = train_data.x.to(device)
    ei_tr = train_data.edge_index.to(device)
    ea_tr = torch.zeros_like(train_data.edge_attr) if zero_edge_attr else train_data.edge_attr.to(device)
    y_tr = train_data.y.to(device)
    tr_mask_dev = train_mask.to(device)
    valid_aug = [d for d in aug_data if d is not None][:8]

    epochs = int(GNN_HYPERPARAMS["epochs"])
    patience = 22
    best_val_score = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    patience_cnt = 0
    history: List[Dict[str, Any]] = []

    val_ea = torch.zeros_like(val_data.edge_attr) if zero_edge_attr else val_data.edge_attr

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x_tr, ei_tr, edge_attr=ea_tr)
        loss = criterion(logits[tr_mask_dev], y_tr[tr_mask_dev])
        if valid_aug:
            aug_batch = []
            for da in valid_aug:
                if zero_edge_attr:
                    dac = da.clone()
                    dac.edge_attr = torch.zeros_like(dac.edge_attr)
                    aug_batch.append(dac)
                else:
                    aug_batch.append(da)
            aug_loss, valid_cnt, _ = _compute_v3_augmented_subgraph_loss(model, aug_batch, criterion, device)
            if valid_cnt > 0:
                loss = loss + 0.25 * aug_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            v_logits = model(val_data.x, val_data.edge_index, edge_attr=val_ea)
            v_loss = float(F.cross_entropy(v_logits[val_mask], val_data.y[val_mask]).item())
            v_pred = v_logits[val_mask].argmax(dim=-1).cpu().numpy()
            v_true = val_data.y[val_mask].cpu().numpy()
            v_macro_f1 = float(f1_score(v_true, v_pred, average="macro", zero_division=0))
            _, _, v_f1_per, _ = precision_recall_fscore_support(v_true, v_pred, average=None, labels=[0, 1, 2], zero_division=0)
            v_mule_f1 = float(v_f1_per[LABEL_MULE])
            # Recall-balanced validation checkpoint criterion
            v_score = 0.5 * v_macro_f1 + 0.5 * v_mule_f1

        history.append({
            "epoch": epoch,
            "train_loss": round(float(loss.item()), 5),
            "val_ce_loss": round(v_loss, 5),
            "val_macro_f1": round(v_macro_f1, 4),
            "val_mule_f1": round(v_mule_f1, 4),
        })

        if v_score > best_val_score or (v_score == best_val_score and v_loss < best_val_loss):
            best_val_score = v_score
            best_val_loss = v_loss
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_ea = torch.zeros_like(test_data.edge_attr) if zero_edge_attr else test_data.edge_attr
    model.eval()
    with torch.no_grad():
        val_probs = F.softmax(model(val_data.x, val_data.edge_index, edge_attr=val_ea), dim=-1).cpu().numpy()
        test_logits, g_test = model.forward_with_diagnostics(test_data.x, test_data.edge_index, edge_attr=test_ea)
        test_probs = F.softmax(test_logits, dim=-1).cpu().numpy()

    y_val_np = val_data.y.cpu().numpy()
    val_mask_np = val_mask.cpu().numpy().astype(bool)
    val_metrics = _compute_metrics(val_probs, y_val_np, val_mask_np, None)
    val_sel = _select_mule_theta_on_val(val_probs, y_val_np, val_mask_np, beta=1.5)

    y_test_np = test_data.y.cpu().numpy()
    t_mask = test_mask.cpu().numpy().astype(bool)
    t_trans = test_data.transition_eval_mask.cpu().numpy().astype(bool)
    t_static = t_mask & (~t_trans)

    test_raw = {
        "overall": _compute_metrics(test_probs, y_test_np, t_mask, None),
        "static": _compute_metrics(test_probs, y_test_np, t_static, None),
        "transition": _compute_metrics(test_probs, y_test_np, t_trans, None),
    }
    test_cal = {
        "overall": _compute_metrics(test_probs, y_test_np, t_mask, val_sel["theta"]),
        "static": _compute_metrics(test_probs, y_test_np, t_static, val_sel["theta"]),
        "transition": _compute_metrics(test_probs, y_test_np, t_trans, val_sel["theta"]),
    }

    gate_diag = {
        "static_cohort": compute_gate_diagnostics(g_test, torch.tensor(t_static)),
        "transition_cohort": compute_gate_diagnostics(g_test, test_data.transition_eval_mask),
    }

    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, f"{tag}_seed{seed}.pt")
    meta_path = os.path.join(save_dir, f"{tag}_seed{seed}_meta.json")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": "ADSL OPT (BiDirGatedEdgeGATv2)",
            "config": cfg,
            "seed": seed,
            "best_epoch": best_epoch,
            "val_threshold": val_sel,
        },
        ckpt_path,
    )

    meta = {
        "tag": tag,
        "seed": seed,
        "total_params": total_params,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "training_time_sec": round(time.time() - t0, 2),
        "loss_meta": loss_meta,
        "val_metrics": val_metrics,
        "val_threshold_selection": val_sel,
        "test_raw": test_raw,
        "test_calibrated": test_cal,
        "gate_diagnostics": gate_diag,
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "training_history": history,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return meta, test_probs


def _mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(np.mean(arr)), 4), "std": round(float(np.std(arr, ddof=0)), 4)}


def _agg_runs(runs: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    return {
        "accuracy": _mean_std([r[key]["overall"]["accuracy"] for r in runs]),
        "macro_f1": _mean_std([r[key]["overall"]["f1_score"] for r in runs]),
        "weighted_f1": _mean_std([r[key]["overall"]["f1_weighted"] for r in runs]),
        "mule_precision": _mean_std([r[key]["overall"]["per_class"]["MULE"]["precision"] for r in runs]),
        "mule_recall": _mean_std([r[key]["overall"]["per_class"]["MULE"]["recall"] for r in runs]),
        "mule_f1": _mean_std([r[key]["overall"]["per_class"]["MULE"]["f1_score"] for r in runs]),
        "roc_auc": _mean_std([r[key]["overall"]["mule_roc_auc"] for r in runs]),
        "pr_auc": _mean_std([r[key]["overall"]["mule_pr_auc"] for r in runs]),
        "static_macro_f1": _mean_std([r[key]["static"]["f1_score"] for r in runs]),
        "trans_3c_macro_f1": _mean_std([r[key]["transition"]["f1_score"] for r in runs]),
        "trans_active_macro_f1": _mean_std([r[key]["transition"]["active_macro_f1"] for r in runs]),
        "trans_mule_prec": _mean_std([r[key]["transition"]["per_class"]["MULE"]["precision"] for r in runs]),
        "trans_mule_rec": _mean_std([r[key]["transition"]["per_class"]["MULE"]["recall"] for r in runs]),
        "trans_mule_f1": _mean_std([r[key]["transition"]["per_class"]["MULE"]["f1_score"] for r in runs]),
    }


def _generate_plots(
    test_data: Any,
    probs_seed42: np.ndarray,
    theta_42: float,
    opt_agg: Dict[str, Any],
    cm_42: List[List[int]],
    cm_trans_42: List[List[int]],
) -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    t_mask = test_data.eval_mask.cpu().numpy().astype(bool)
    y_m = (test_data.y.cpu().numpy()[t_mask] == LABEL_MULE).astype(int)
    p_m = probs_seed42[t_mask, LABEL_MULE]

    # 1. ROC & PR Curves
    fpr, tpr, _ = roc_curve(y_m, p_m)
    prec_c, rec_c, th_c = precision_recall_curve(y_m, p_m)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, lw=2, label=f"ADSL OPT (AUC={roc_auc_score(y_m, p_m):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("MULE ROC Curve (Held-Out Test)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(rec_c, prec_c, lw=2, color="darkorange", label=f"ADSL OPT (PR-AUC={average_precision_score(y_m, p_m):.3f})")
    axes[1].set_title("MULE Precision-Recall Curve (Held-Out Test)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "fig1_roc_pr_curves.png"), dpi=200)
    plt.close()

    # 2. Confusion Matrices (Overall & Transition)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    labels = ["NORMAL", "SUSPICIOUS", "MULE"]
    for ax, cm_mat, title in [(axes[0], cm_42, "Overall Test Confusion Matrix"), (axes[1], cm_trans_42, "Transition Cohort Confusion Matrix")]:
        arr = np.array(cm_mat)
        im = ax.imshow(arr, cmap="Blues")
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(arr[i, j]), ha="center", va="center", color="white" if arr[i, j] > arr.max() * 0.5 else "black")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "fig2_confusion_matrices.png"), dpi=200)
    plt.close()

    # 3. Recall vs Precision Trade-off across thresholds
    thetas = np.linspace(0.20, 0.80, 31)
    precs, recs, f1s = [], [], []
    for th in thetas:
        pr = (p_m >= th).astype(int)
        tp = int(np.sum((pr == 1) & (y_m == 1)))
        fp = int(np.sum((pr == 1) & (y_m == 0)))
        fn = int(np.sum((pr == 0) & (y_m == 1)))
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(f1)
    plt.figure(figsize=(6.5, 4.2))
    plt.plot(thetas, recs, label="MULE Recall", lw=2)
    plt.plot(thetas, precs, label="MULE Precision", lw=2)
    plt.plot(thetas, f1s, label="MULE F1", lw=2, linestyle="--")
    plt.axvline(theta_42, color="red", linestyle=":", label=f"Val-Selected θ={theta_42:.2f}")
    plt.title("ADSL OPT Recall vs. Precision Trade-Off")
    plt.xlabel("Decision Threshold θ")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "fig3_recall_precision_tradeoff.png"), dpi=200)
    plt.close()


def main() -> int:
    print("=" * 72)
    print("  ADSL OPT — Architecture Improvement & Benchmark Suite")
    print("=" * 72)
    os.makedirs(ADSL_OPT_DIR, exist_ok=True)
    hashes_before = {k: sha256_file(p) for k, p in PROTECTED_FILES.items()}
    db_before = snapshot_db_counts()

    dataset = build_dataset(graph=None, save_scaler_path=None, hydrate_risk=True, seed=42)

    # 1. Validation Sweep over 4 loss/weighting configs (seed=42)
    sweep_dir = os.path.join(ADSL_OPT_DIR, "val_sweep")
    sweep_res: List[Dict[str, Any]] = []
    for cfg in VAL_CANDIDATES:
        m, _ = train_opt_run(cfg, dataset, seed=42, save_dir=sweep_dir, tag=cfg["id"].lower())
        vm = m["val_metrics"]
        vs = m["val_threshold_selection"]
        val_score = 0.5 * vm["f1_score"] + 0.5 * vs["val_mule_f1"]
        sweep_res.append({
            "id": cfg["id"],
            "config": cfg,
            "best_epoch": m["best_epoch"],
            "val_macro_f1": vm["f1_score"],
            "val_mule_prec": vm["per_class"]["MULE"]["precision"],
            "val_mule_rec": vm["per_class"]["MULE"]["recall"],
            "val_mule_f1": vm["per_class"]["MULE"]["f1_score"],
            "val_calibrated_sel": vs,
            "val_selection_score": round(val_score, 4),
        })
        print(f"[Val {cfg['id']}] MacroF1={vm['f1_score']:.4f}, MULE(P={vm['per_class']['MULE']['precision']:.4f}, R={vm['per_class']['MULE']['recall']:.4f}, F1={vm['per_class']['MULE']['f1_score']:.4f}), ValSel={val_score:.4f}")

    best_entry = max(sweep_res, key=lambda x: x["val_selection_score"])
    best_cfg = best_entry["config"]
    print(f"\n[Selected Config] {best_cfg['id']} (loss={best_cfg['loss']})")

    # 2. 3-Seed Confirmation for Full ADSL OPT
    conf_dir = os.path.join(ADSL_OPT_DIR, "confirmed")
    opt_runs: List[Dict[str, Any]] = []
    probs_42 = None
    for s in V3_SEEDS:
        m, probs = train_opt_run(best_cfg, dataset, seed=s, save_dir=conf_dir, tag="adsl_opt")
        opt_runs.append(m)
        if s == 42:
            probs_42 = probs
        tr = m["test_raw"]["overall"]
        tc = m["test_calibrated"]["overall"]
        print(f"  [Seed {s}] RAW: MacroF1={tr['f1_score']}, MULE(P={tr['per_class']['MULE']['precision']}, R={tr['per_class']['MULE']['recall']}, F1={tr['per_class']['MULE']['f1_score']}), TransRec={m['test_raw']['transition']['per_class']['MULE']['recall']}")
        print(f"  [Seed {s}] CAL(θ={m['val_threshold_selection']['theta']}): MacroF1={tc['f1_score']}, MULE(P={tc['per_class']['MULE']['precision']}, R={tc['per_class']['MULE']['recall']}, F1={tc['per_class']['MULE']['f1_score']}), TransRec={m['test_calibrated']['transition']['per_class']['MULE']['recall']}")

    raw_agg = _agg_runs(opt_runs, "test_raw")
    cal_agg = _agg_runs(opt_runs, "test_calibrated")

    # 3. Architectural & Feature Ablations (3 seeds each for Full Rigor)
    abl_dir = os.path.join(ADSL_OPT_DIR, "ablations")
    ablation_defs = [
        ("wo_bidirectional", False, True, False),
        ("wo_edge_pooling", True, False, False),
        ("wo_edge_attr", True, True, True),
    ]
    ablations: Dict[str, Any] = {}
    for abl_name, bi, ep, ze in ablation_defs:
        a_runs = [
            train_opt_run(best_cfg, dataset, seed=s, save_dir=abl_dir, tag=abl_name, use_bidirectional=bi, use_edge_pooling=ep, zero_edge_attr=ze)[0]
            for s in V3_SEEDS
        ]
        ablations[abl_name] = {
            "raw_aggregate": _agg_runs(a_runs, "test_raw"),
            "calibrated_aggregate": _agg_runs(a_runs, "test_calibrated"),
            "seed_runs": a_runs,
        }
        print(f"  [Ablation {abl_name}] RAW MacroF1={ablations[abl_name]['raw_aggregate']['macro_f1']}, MULE Rec={ablations[abl_name]['raw_aggregate']['mule_recall']}, MULE F1={ablations[abl_name]['raw_aggregate']['mule_f1']}")

    # 4. Generate plots
    _generate_plots(
        dataset["test_data"],
        probs_42,
        opt_runs[0]["val_threshold_selection"]["theta"],
        cal_agg,
        opt_runs[0]["test_calibrated"]["overall"]["confusion_matrix"],
        opt_runs[0]["test_calibrated"]["transition"]["confusion_matrix"],
    )

    hashes_after = {k: sha256_file(p) for k, p in PROTECTED_FILES.items()}
    db_after = snapshot_db_counts()

    payload = {
        "stage": "ADSL_OPT",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seeds": V3_SEEDS,
        "validation_sweep": sweep_res,
        "selected_config": best_cfg,
        "raw_aggregate": raw_agg,
        "calibrated_aggregate": cal_agg,
        "seed_runs": opt_runs,
        "ablations": ablations,
        "preservation": {
            "hashes_identical": hashes_before == hashes_after,
            "db_counts_identical": db_before == db_after,
        },
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n[DONE] Saved ADSL OPT results to {RESULTS_PATH}")
    print(f"[PRESERVATION] Hashes={payload['preservation']['hashes_identical']}, DB={payload['preservation']['db_counts_identical']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
