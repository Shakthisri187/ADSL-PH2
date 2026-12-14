"""
ADSL — Final Benchmark Optimization Sprint (`backend/scripts/run_final_optimization.py`).

Executes:
  1. Pre-sprint SHA-256 & PostgreSQL row-count snapshot.
  2. Track A (GNN): 6 validation-only candidate configs on GatedEdgeGATv2V3 (seed=42),
     CosineAnnealingLR(T_max=80, eta_min=1e-4), early_stop_patience=22.
  3. Track B (XGBoost): 8 validation-only candidate configs on 22 node features (seed=42).
  4. 3-seed confirmation (42, 123, 456) for the top validation-selected GNN and XGBoost
     configs, evaluating BOTH raw predictions and validation-only calibrated predictions
     on the untouched held-out test set.
  5. Post-sprint SHA-256 & PostgreSQL row-count preservation check.

Saves all intermediate and final artifacts exclusively under:
  backend/models/final_optimization/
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

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.optim.lr_scheduler import CosineAnnealingLR
from xgboost import XGBClassifier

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
from gnn_detection.trainer import (
    _compute_class_weights,
    _evaluate,
    _resolve_eval_mask,
    _set_reproducible_seed,
)
from gnn_detection_v3.config_v3 import (
    GATED_EDGE_GATV2_TYPE,
    V3_E0_REFERENCE_PATH,
    V3_E1_RESULTS_PATH,
    V3_MODELS_DIR,
    V3_SEEDS,
)
from gnn_detection_v3.losses_v3 import build_v3_criterion
from gnn_detection_v3.model_v3 import GatedEdgeGATv2V3, compute_gate_diagnostics
from gnn_detection_v3.trainer_v3 import _compute_v3_augmented_subgraph_loss
from simulator.db_connection import BANK_NAMES, get_bank_connection

FINAL_OPT_DIR = os.path.join(MODELS_DIR, "final_optimization")
GNN_SWEEP_PATH = os.path.join(FINAL_OPT_DIR, "gnn_val_sweep.json")
XGB_SWEEP_PATH = os.path.join(FINAL_OPT_DIR, "xgb_val_sweep.json")
FINAL_RESULTS_PATH = os.path.join(FINAL_OPT_DIR, "final_optimization_results.json")

PROTECTED_FILES: Dict[str, str] = {
    "v1_checkpoint": MODEL_PATH,
    "v1_metadata": METADATA_PATH,
    "v2_checkpoint": MODEL_PATH_V2,
    "v2_metadata": METADATA_PATH_V2,
    "v2_scaler": SCALER_PATH_V2,
    "c4b_ablation_results": ABLATION_RESULTS_PATH_V2,
    "c4c_benchmark_results": BENCHMARK_RESULTS_PATH_V2,
    "v3_e0_reference": V3_E0_REFERENCE_PATH,
    "v3_e1_results": V3_E1_RESULTS_PATH,
    "v3_e2_results": os.path.join(V3_MODELS_DIR, "e2", "v3_e2_results.json"),
    "v3_e3_results": os.path.join(V3_MODELS_DIR, "e3", "v3_e3_results.json"),
}

GNN_CANDIDATES: List[Dict[str, Any]] = [
    {"id": "G1", "lr": 0.003, "dropout": 0.35, "weight_decay": 5e-4, "loss": {"type": "focal", "gamma": 1.0, "smoothing_power": 0.0}},
    {"id": "G2", "lr": 0.003, "dropout": 0.35, "weight_decay": 5e-4, "loss": {"type": "focal", "gamma": 1.0, "smoothing_power": 0.15}},
    {"id": "G3", "lr": 0.003, "dropout": 0.35, "weight_decay": 5e-4, "loss": {"type": "focal", "gamma": 1.0, "smoothing_power": 0.25}},
    {"id": "G4", "lr": 0.002, "dropout": 0.25, "weight_decay": 1e-4, "loss": {"type": "focal", "gamma": 1.0, "smoothing_power": 0.15}},
    {"id": "G5", "lr": 0.002, "dropout": 0.25, "weight_decay": 1e-4, "loss": {"type": "focal", "gamma": 1.0, "smoothing_power": 0.25}},
    {"id": "G6", "lr": 0.002, "dropout": 0.25, "weight_decay": 1e-4, "loss": {"type": "ce_weighted", "smoothing_power": 0.25}},
]

XGB_CANDIDATES: List[Dict[str, Any]] = [
    {"id": "X1", "max_depth": 4, "learning_rate": 0.03, "reg_lambda": 1.0, "smoothing_power": 0.0, "subsample": 0.8, "colsample_bytree": 0.8},
    {"id": "X2", "max_depth": 4, "learning_rate": 0.03, "reg_lambda": 3.0, "smoothing_power": 0.25, "subsample": 0.8, "colsample_bytree": 0.8},
    {"id": "X3", "max_depth": 4, "learning_rate": 0.05, "reg_lambda": 1.0, "smoothing_power": 0.25, "subsample": 0.8, "colsample_bytree": 0.8},
    {"id": "X4", "max_depth": 4, "learning_rate": 0.05, "reg_lambda": 3.0, "smoothing_power": 0.50, "subsample": 0.8, "colsample_bytree": 0.8},
    {"id": "X5", "max_depth": 5, "learning_rate": 0.03, "reg_lambda": 1.0, "smoothing_power": 0.25, "subsample": 0.8, "colsample_bytree": 0.8},
    {"id": "X6", "max_depth": 5, "learning_rate": 0.03, "reg_lambda": 3.0, "smoothing_power": 0.50, "subsample": 0.8, "colsample_bytree": 0.8},
    {"id": "X7", "max_depth": 5, "learning_rate": 0.05, "reg_lambda": 1.0, "smoothing_power": 0.0, "subsample": 0.8, "colsample_bytree": 0.8},
    {"id": "X8", "max_depth": 5, "learning_rate": 0.05, "reg_lambda": 3.0, "smoothing_power": 0.25, "subsample": 0.8, "colsample_bytree": 0.8},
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


def _compute_metrics_from_probs(
    probs: np.ndarray,
    y_true_all: np.ndarray,
    mask: np.ndarray,
    multipliers: np.ndarray = None,
) -> Dict[str, Any]:
    p_sub = probs[mask]
    y_true = y_true_all[mask]
    if multipliers is not None:
        scaled = p_sub * multipliers[None, :]
        y_pred = np.argmax(scaled, axis=1)
        p_mule = (scaled / np.sum(scaled, axis=1, keepdims=True).clip(min=1e-12))[:, LABEL_MULE]
    else:
        y_pred = np.argmax(p_sub, axis=1)
        p_mule = p_sub[:, LABEL_MULE]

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
    roc_auc = round(float(roc_auc_score(y_bin, p_mule)), 4) if 0 < y_bin.sum() < len(y_bin) else None
    pr_auc = round(float(average_precision_score(y_bin, p_mule)), 4) if 0 < y_bin.sum() < len(y_bin) else None

    per_class = {}
    for i, cname in enumerate(["NORMAL", "SUSPICIOUS", "MULE"]):
        per_class[cname] = {
            "precision": round(float(prec_per[i]), 4),
            "recall": round(float(rec_per[i]), 4),
            "f1_score": round(float(f1_per[i]), 4),
            "support": int(sup_per[i]),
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


def calibrate_multipliers_on_val(
    probs_val: np.ndarray,
    y_val_all: np.ndarray,
    val_mask: np.ndarray,
) -> Dict[str, Any]:
    """
    Finds class probability multipliers [1.0, w1, w2] strictly on val_eval_mask
    maximizing Macro F1 (tie-break: MULE F1, then closeness to [1, 1, 1]).
    Zero test labels accessed.
    """
    p_v = probs_val[val_mask]
    y_v = y_val_all[val_mask]
    best_score = (-1.0, -1.0, -999.0)
    best_w = np.array([1.0, 1.0, 1.0], dtype=np.float64)

    grid = np.round(np.arange(0.60, 1.61, 0.05), 2)
    for w1 in grid:
        if w1 > 1.40:
            continue
        for w2 in grid:
            w = np.array([1.0, float(w1), float(w2)], dtype=np.float64)
            pred = np.argmax(p_v * w[None, :], axis=1)
            mf1 = float(f1_score(y_v, pred, average="macro", zero_division=0))
            _, _, f1_per, _ = precision_recall_fscore_support(y_v, pred, average=None, labels=[0, 1, 2], zero_division=0)
            mule_f1 = float(f1_per[LABEL_MULE])
            dist = -((w1 - 1.0) ** 2 + (w2 - 1.0) ** 2)
            score = (round(mf1, 6), round(mule_f1, 6), dist)
            if score > best_score:
                best_score = score
                best_w = w

    return {
        "multipliers": [round(float(x), 4) for x in best_w.tolist()],
        "val_calibrated_macro_f1": round(best_score[0], 4),
        "val_calibrated_mule_f1": round(best_score[1], 4),
    }


def _evaluate_all_test_cohorts(
    probs_test: np.ndarray,
    test_data: Any,
    multipliers: np.ndarray = None,
) -> Dict[str, Any]:
    y_test = test_data.y.detach().cpu().numpy()
    t_mask = test_data.eval_mask.detach().cpu().numpy().astype(bool)
    t_trans = test_data.transition_eval_mask.detach().cpu().numpy().astype(bool)
    t_static = t_mask & (~t_trans)
    return {
        "overall_eval_mask": _compute_metrics_from_probs(probs_test, y_test, t_mask, multipliers),
        "static_cohort": _compute_metrics_from_probs(probs_test, y_test, t_static, multipliers),
        "transition_cohort": _compute_metrics_from_probs(probs_test, y_test, t_trans, multipliers),
    }


def train_gnn_candidate(
    cfg: Dict[str, Any],
    dataset: Dict[str, Any],
    seed: int,
    save_dir: str,
    tag: str,
) -> Dict[str, Any]:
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
    model = GatedEdgeGATv2V3(
        node_feature_dim=NODE_FEATURE_DIM,
        edge_feature_dim=EDGE_FEATURE_DIM,
        hidden_dim=GNN_HYPERPARAMS["hidden_dim"],
        dropout=float(cfg["dropout"]),
        num_classes=NUM_CLASSES,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion, loss_meta = build_v3_criterion(
        loss_config=cfg["loss"],
        active_train_labels=train_data.y[train_mask],
        num_classes=NUM_CLASSES,
        device=device,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=80, eta_min=1e-4)

    x_tr = train_data.x.to(device)
    ei_tr = train_data.edge_index.to(device)
    ea_tr = train_data.edge_attr.to(device)
    y_tr = train_data.y.to(device)
    tr_mask_dev = train_mask.to(device)
    valid_aug = [d for d in aug_data if d is not None][:8]

    epochs = int(GNN_HYPERPARAMS["epochs"])
    patience = 22
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    patience_cnt = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x_tr, ei_tr, edge_attr=ea_tr)
        loss = criterion(logits[tr_mask_dev], y_tr[tr_mask_dev])
        if valid_aug:
            aug_loss, valid_cnt, _ = _compute_v3_augmented_subgraph_loss(model, valid_aug, criterion, device)
            if valid_cnt > 0:
                loss = loss + 0.25 * aug_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        val_loss, _, vyt, vyp = _evaluate(model, val_data, device, mask_attr="eval_mask")
        val_f1 = float(f1_score(vyt, vyp, average="macro", zero_division=0))
        history.append({
            "epoch": epoch,
            "train_loss": round(float(loss.item()), 5),
            "val_ce_loss": round(float(val_loss), 5),
            "val_macro_f1": round(val_f1, 4),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
        })

        if val_f1 > best_val_f1 or (val_f1 == best_val_f1 and val_loss < best_val_loss):
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        val_probs = F.softmax(model(val_data.x, val_data.edge_index, edge_attr=val_data.edge_attr), dim=-1).cpu().numpy()
        test_logits, g_test = model.forward_with_diagnostics(test_data.x, test_data.edge_index, edge_attr=test_data.edge_attr)
        test_probs = F.softmax(test_logits, dim=-1).cpu().numpy()

    y_val_np = val_data.y.cpu().numpy()
    val_mask_np = val_mask.cpu().numpy().astype(bool)
    val_raw = _compute_metrics_from_probs(val_probs, y_val_np, val_mask_np, None)
    cal_info = calibrate_multipliers_on_val(val_probs, y_val_np, val_mask_np)
    mult_np = np.array(cal_info["multipliers"], dtype=np.float64)

    test_raw = _evaluate_all_test_cohorts(test_probs, test_data, None)
    test_cal = _evaluate_all_test_cohorts(test_probs, test_data, mult_np)

    test_static_mask = test_data.eval_mask & (~test_data.transition_eval_mask)
    gate_diag = {
        "static_cohort": compute_gate_diagnostics(g_test, test_static_mask),
        "transition_cohort": compute_gate_diagnostics(g_test, test_data.transition_eval_mask),
    }

    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, f"{tag}_seed{seed}.pt")
    meta_path = os.path.join(save_dir, f"{tag}_seed{seed}_meta.json")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_type": GATED_EDGE_GATV2_TYPE,
            "config": cfg,
            "seed": seed,
            "best_epoch": best_epoch,
            "val_calibration": cal_info,
        },
        ckpt_path,
    )

    meta = {
        "config": cfg,
        "seed": seed,
        "total_params": total_params,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "training_time_sec": round(time.time() - t0, 2),
        "loss_meta": loss_meta,
        "best_val_macro_f1": round(best_val_f1, 6),
        "best_val_ce_loss": round(best_val_loss, 6),
        "val_raw_metrics": val_raw,
        "val_calibration": cal_info,
        "test_raw": test_raw,
        "test_calibrated": test_cal,
        "gate_diagnostics": gate_diag,
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "training_history": history,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def train_xgb_candidate(
    cfg: Dict[str, Any],
    dataset: Dict[str, Any],
    seed: int,
    save_dir: str,
    tag: str,
) -> Dict[str, Any]:
    _set_reproducible_seed(seed)
    t0 = time.time()

    train_data = dataset["train_data"]
    val_data = dataset["val_data"]
    test_data = dataset["test_data"]

    X_tr_all = train_data.x.cpu().numpy().astype(np.float32)
    y_tr_all = train_data.y.cpu().numpy()
    tr_mask = train_data.eval_mask.cpu().numpy().astype(bool)

    X_val_all = val_data.x.cpu().numpy().astype(np.float32)
    y_val_all = val_data.y.cpu().numpy()
    val_mask = val_data.eval_mask.cpu().numpy().astype(bool)

    X_te_all = test_data.x.cpu().numpy().astype(np.float32)

    cw = _compute_class_weights(
        train_data.y[train_data.eval_mask],
        num_classes=NUM_CLASSES,
        smoothing_power=float(cfg["smoothing_power"]),
    ).cpu().numpy()
    sw_tr = cw[y_tr_all[tr_mask]]
    sw_val = cw[y_val_all[val_mask]]

    clf = XGBClassifier(
        n_estimators=400,
        max_depth=int(cfg["max_depth"]),
        learning_rate=float(cfg["learning_rate"]),
        subsample=float(cfg["subsample"]),
        colsample_bytree=float(cfg["colsample_bytree"]),
        reg_lambda=float(cfg["reg_lambda"]),
        objective="multi:softprob",
        num_class=NUM_CLASSES,
        eval_metric="mlogloss",
        early_stopping_rounds=25,
        random_state=seed,
        n_jobs=4,
    )
    clf.fit(
        X_tr_all[tr_mask],
        y_tr_all[tr_mask],
        sample_weight=sw_tr,
        eval_set=[(X_val_all[val_mask], y_val_all[val_mask])],
        sample_weight_eval_set=[sw_val],
        verbose=False,
    )

    val_probs = clf.predict_proba(X_val_all)
    test_probs = clf.predict_proba(X_te_all)

    val_raw = _compute_metrics_from_probs(val_probs, y_val_all, val_mask, None)
    val_ce = float(log_loss(y_val_all[val_mask], val_probs[val_mask], labels=[0, 1, 2]))
    cal_info = calibrate_multipliers_on_val(val_probs, y_val_all, val_mask)
    mult_np = np.array(cal_info["multipliers"], dtype=np.float64)

    test_raw = _evaluate_all_test_cohorts(test_probs, test_data, None)
    test_cal = _evaluate_all_test_cohorts(test_probs, test_data, mult_np)

    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, f"{tag}_seed{seed}.json")
    meta_path = os.path.join(save_dir, f"{tag}_seed{seed}_meta.json")
    clf.save_model(model_path)

    meta = {
        "config": cfg,
        "seed": seed,
        "best_iteration": int(getattr(clf, "best_iteration", 400)),
        "training_time_sec": round(time.time() - t0, 2),
        "class_weights": [round(float(x), 6) for x in cw.tolist()],
        "best_val_macro_f1": val_raw["f1_score"],
        "best_val_ce_loss": round(val_ce, 6),
        "val_raw_metrics": val_raw,
        "val_calibration": cal_info,
        "test_raw": test_raw,
        "test_calibrated": test_cal,
        "model_path": model_path,
        "model_sha256": sha256_file(model_path),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def _mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(np.mean(arr)), 4), "std": round(float(np.std(arr, ddof=0)), 4)}


def _aggregate_runs(runs: List[Dict[str, Any]], mode_key: str) -> Dict[str, Any]:
    return {
        "test_overall": {
            "accuracy": _mean_std([r[mode_key]["overall_eval_mask"]["accuracy"] for r in runs]),
            "macro_f1": _mean_std([r[mode_key]["overall_eval_mask"]["f1_score"] for r in runs]),
            "weighted_f1": _mean_std([r[mode_key]["overall_eval_mask"]["f1_weighted"] for r in runs]),
            "mule_precision": _mean_std([r[mode_key]["overall_eval_mask"]["per_class"]["MULE"]["precision"] for r in runs]),
            "mule_recall": _mean_std([r[mode_key]["overall_eval_mask"]["per_class"]["MULE"]["recall"] for r in runs]),
            "mule_f1": _mean_std([r[mode_key]["overall_eval_mask"]["per_class"]["MULE"]["f1_score"] for r in runs]),
            "mule_roc_auc": _mean_std([r[mode_key]["overall_eval_mask"]["mule_roc_auc"] for r in runs]),
            "mule_pr_auc": _mean_std([r[mode_key]["overall_eval_mask"]["mule_pr_auc"] for r in runs]),
        },
        "test_static_cohort": {
            "macro_f1": _mean_std([r[mode_key]["static_cohort"]["f1_score"] for r in runs]),
        },
        "test_transition_cohort": {
            "three_class_macro_f1": _mean_std([r[mode_key]["transition_cohort"]["f1_score"] for r in runs]),
            "active_class_macro_f1": _mean_std([r[mode_key]["transition_cohort"]["active_macro_f1"] for r in runs]),
            "mule_precision": _mean_std([r[mode_key]["transition_cohort"]["per_class"]["MULE"]["precision"] for r in runs]),
            "mule_recall": _mean_std([r[mode_key]["transition_cohort"]["per_class"]["MULE"]["recall"] for r in runs]),
            "mule_f1": _mean_std([r[mode_key]["transition_cohort"]["per_class"]["MULE"]["f1_score"] for r in runs]),
        },
    }


def main() -> int:
    print("=" * 72)
    print("  ADSL — Final Benchmark Optimization Sprint")
    print("=" * 72)

    os.makedirs(FINAL_OPT_DIR, exist_ok=True)
    hashes_before = {k: sha256_file(p) for k, p in PROTECTED_FILES.items()}
    db_before = snapshot_db_counts()

    dataset = build_dataset(graph=None, save_scaler_path=None, hydrate_risk=True, seed=42)

    # ── 1. GNN Validation Sweep (6 configs, seed=42) ─────────────────────────
    gnn_sweep_dir = os.path.join(FINAL_OPT_DIR, "gnn_sweep")
    gnn_sweep: List[Dict[str, Any]] = []
    for cfg in GNN_CANDIDATES:
        print(f"\n[GNN Sweep] Running {cfg['id']} ...")
        m = train_gnn_candidate(cfg, dataset, seed=42, save_dir=gnn_sweep_dir, tag=cfg["id"].lower())
        gnn_sweep.append({
            "id": cfg["id"],
            "config": cfg,
            "best_epoch": m["best_epoch"],
            "val_raw_macro_f1": m["best_val_macro_f1"],
            "val_ce_loss": m["best_val_ce_loss"],
            "val_calibration": m["val_calibration"],
            "training_time_sec": m["training_time_sec"],
        })
        print(f"  -> {cfg['id']}: val_raw_f1={m['best_val_macro_f1']:.4f}, val_ce={m['best_val_ce_loss']:.4f}, val_cal_f1={m['val_calibration']['val_calibrated_macro_f1']:.4f}")

    with open(GNN_SWEEP_PATH, "w") as f:
        json.dump(gnn_sweep, f, indent=2)

    best_gnn_entry = max(gnn_sweep, key=lambda c: (float(c["val_raw_macro_f1"]), -float(c["val_ce_loss"])))
    best_gnn_cfg = best_gnn_entry["config"]
    print(f"\n[GNN Selected] {best_gnn_cfg['id']} (val_raw_macro_f1={best_gnn_entry['val_raw_macro_f1']:.4f})")

    # ── 2. XGBoost Validation Sweep (8 configs, seed=42) ─────────────────────
    xgb_sweep_dir = os.path.join(FINAL_OPT_DIR, "xgb_sweep")
    xgb_sweep: List[Dict[str, Any]] = []
    for cfg in XGB_CANDIDATES:
        m = train_xgb_candidate(cfg, dataset, seed=42, save_dir=xgb_sweep_dir, tag=cfg["id"].lower())
        xgb_sweep.append({
            "id": cfg["id"],
            "config": cfg,
            "best_iteration": m["best_iteration"],
            "val_raw_macro_f1": m["best_val_macro_f1"],
            "val_ce_loss": m["best_val_ce_loss"],
            "val_calibration": m["val_calibration"],
            "training_time_sec": m["training_time_sec"],
        })
        print(f"[XGB Sweep] {cfg['id']}: val_raw_f1={m['best_val_macro_f1']:.4f}, val_ce={m['best_val_ce_loss']:.4f}, val_cal_f1={m['val_calibration']['val_calibrated_macro_f1']:.4f}")

    with open(XGB_SWEEP_PATH, "w") as f:
        json.dump(xgb_sweep, f, indent=2)

    best_xgb_entry = max(xgb_sweep, key=lambda c: (float(c["val_raw_macro_f1"]), -float(c["val_ce_loss"])))
    best_xgb_cfg = best_xgb_entry["config"]
    print(f"\n[XGB Selected] {best_xgb_cfg['id']} (val_raw_macro_f1={best_xgb_entry['val_raw_macro_f1']:.4f})")

    # ── 3. Three-Seed Confirmation (42, 123, 456) ────────────────────────────
    gnn_final_dir = os.path.join(FINAL_OPT_DIR, "gnn_confirmed")
    gnn_runs = [train_gnn_candidate(best_gnn_cfg, dataset, seed=s, save_dir=gnn_final_dir, tag="opt_gnn") for s in V3_SEEDS]

    xgb_final_dir = os.path.join(FINAL_OPT_DIR, "xgb_confirmed")
    xgb_runs = [train_xgb_candidate(best_xgb_cfg, dataset, seed=s, save_dir=xgb_final_dir, tag="opt_xgb") for s in V3_SEEDS]

    # ── 4. Preservation Check ────────────────────────────────────────────────
    hashes_after = {k: sha256_file(p) for k, p in PROTECTED_FILES.items()}
    db_after = snapshot_db_counts()
    hashes_ok = hashes_before == hashes_after
    db_ok = db_before == db_after

    payload = {
        "stage": "FINAL_OPTIMIZATION",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seeds": V3_SEEDS,
        "gnn_validation_sweep": gnn_sweep,
        "selected_gnn_config": best_gnn_cfg,
        "gnn_confirmed": {
            "raw_aggregate": _aggregate_runs(gnn_runs, "test_raw"),
            "calibrated_aggregate": _aggregate_runs(gnn_runs, "test_calibrated"),
            "seed_runs": gnn_runs,
        },
        "xgb_validation_sweep": xgb_sweep,
        "selected_xgb_config": best_xgb_cfg,
        "xgb_confirmed": {
            "raw_aggregate": _aggregate_runs(xgb_runs, "test_raw"),
            "calibrated_aggregate": _aggregate_runs(xgb_runs, "test_calibrated"),
            "seed_runs": xgb_runs,
        },
        "preservation": {
            "protected_artifacts_identical": hashes_ok,
            "database_counts_identical": db_ok,
            "protected_hashes": hashes_after,
            "db_counts": db_after,
        },
    }

    with open(FINAL_RESULTS_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n[DONE] Saved final results to {FINAL_RESULTS_PATH}")
    print(f"[PRESERVATION] Hashes identical={hashes_ok}, DB identical={db_ok}")
    return 0 if (hashes_ok and db_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
