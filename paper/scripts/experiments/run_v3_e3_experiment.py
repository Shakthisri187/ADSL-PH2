"""
ADSL V3-E3: Pre-Cutoff Temporal Velocity, Recency & Acceleration Experiment Runner.

Configurations:
  - E3-A: V2 (22) + Velocity (9) = 31 node dims, V2-matched CE (p=0.5)
  - E3-B: V2 (22) + Recency & Signed Accel (7) = 29 node dims, V2-matched CE (p=0.5)
  - E3-C: V2 (22) + Full Temporal (20) = 42 node dims, V2-matched CE (p=0.5)
  - E3-D: V2 (22) + Full Temporal (20) = 42 node dims, Best V3-E2 Loss (E2-A Focal gamma=1.0, p=0.0)

NOTE: Requires explicit `--execute-training` authorization flag to run training.
"""

import argparse
import hashlib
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
from sklearn.metrics import f1_score
from torch.optim.lr_scheduler import StepLR

from gnn_detection.trainer import (
    _compute_class_weights,
    _compute_cohort_metrics,
    _evaluate,
    _resolve_eval_mask,
    _set_reproducible_seed,
)
from gnn_detection_v3.config_v3 import (
    EDGE_FEATURE_DIM,
    GATED_EDGE_GATV2_TYPE,
    GNN_HYPERPARAMS,
    NUM_CLASSES,
    V3_E0_REFERENCE_PATH,
    V3_E1_RESULTS_PATH,
    V3_MODELS_DIR,
    V3_SEEDS,
)
from gnn_detection_v3.dataset_v3 import V3_E3_DIR, V3_E3_SCALER_PATH, build_v3_e3_dataset
from gnn_detection_v3.features_v3 import (
    V3_GROUP_A_NAMES,
    V3_GROUP_B1_NAMES,
    V3_GROUP_B2_NAMES,
    V3_TEMPORAL_FEATURE_NAMES,
    select_temporal_subset,
)
from gnn_detection.config import NODE_FEATURE_NAMES
from gnn_detection_v3.losses_v3 import build_v3_criterion
from gnn_detection_v3.model_v3 import GatedEdgeGATv2V3, compute_gate_diagnostics
from gnn_detection_v3.trainer_v3 import _compute_v3_augmented_subgraph_loss, _strip_arrays

V3_E3_RESULTS_PATH = os.path.join(V3_E3_DIR, "v3_e3_results.json")
V3_E2_RESULTS_PATH = os.path.join(V3_MODELS_DIR, "e2", "v3_e2_results.json")
V3_E3_VERSION = "v3.0.0-e3-temporal"

E3_EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "E3-A": {
        "exp_id": "E3-A",
        "name": "Velocity_Only_31D",
        "node_feature_dim": 31,
        "edge_feature_dim": EDGE_FEATURE_DIM,
        "loss_config": {"type": "ce_weighted", "smoothing_power": 0.5},
        "subdir": "e3a",
    },
    "E3-B": {
        "exp_id": "E3-B",
        "name": "Recency_Accel_Only_29D",
        "node_feature_dim": 29,
        "edge_feature_dim": EDGE_FEATURE_DIM,
        "loss_config": {"type": "ce_weighted", "smoothing_power": 0.5},
        "subdir": "e3b",
    },
    "E3-C": {
        "exp_id": "E3-C",
        "name": "Full_Temporal_42D_CE",
        "node_feature_dim": 42,
        "edge_feature_dim": EDGE_FEATURE_DIM,
        "loss_config": {"type": "ce_weighted", "smoothing_power": 0.5},
        "subdir": "e3c",
    },
    "E3-D": {
        "exp_id": "E3-D",
        "name": "Full_Temporal_42D_FocalE2A",
        "node_feature_dim": 42,
        "edge_feature_dim": EDGE_FEATURE_DIM,
        "loss_config": {"type": "focal", "gamma": 1.0, "smoothing_power": 0.0},
        "subdir": "e3d",
    },
}


def _slice_dataset_for_exp(dataset_42: Dict[str, Any], exp_id: str) -> Dict[str, Any]:
    out = dict(dataset_42)
    for k in ("train_data", "val_data", "test_data"):
        d = dataset_42[k].clone()
        d.x = select_temporal_subset(d.x, exp_id)
        out[k] = d
    aug_sliced = []
    for d_aug in dataset_42.get("aug_data", []):
        if d_aug is None:
            continue
        da = d_aug.clone()
        da.x = select_temporal_subset(da.x, exp_id)
        aug_sliced.append(da)
    out["aug_data"] = aug_sliced
    return out


def _mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(np.mean(arr)), 4), "std": round(float(np.std(arr, ddof=0)), 4)}


def train_v3_e3_seed(
    exp_cfg: Dict[str, Any],
    dataset_exp: Dict[str, Any],
    seed: int,
) -> Dict[str, Any]:
    _set_reproducible_seed(seed)
    device = torch.device("cpu")
    exp_id = exp_cfg["exp_id"]
    node_dim = int(exp_cfg["node_feature_dim"])
    save_dir = os.path.join(V3_E3_DIR, exp_cfg["subdir"])

    epochs = int(GNN_HYPERPARAMS["epochs"])
    patience = int(GNN_HYPERPARAMS["early_stop_patience"])
    lr = float(GNN_HYPERPARAMS["learning_rate"])
    weight_decay = float(GNN_HYPERPARAMS["weight_decay"])

    t0 = time.time()
    train_data = dataset_exp["train_data"]
    val_data = dataset_exp["val_data"]
    test_data = dataset_exp["test_data"]
    aug_data = dataset_exp.get("aug_data", [])

    train_eval_mask = _resolve_eval_mask(train_data, "eval_mask")
    val_eval_mask = _resolve_eval_mask(val_data, "eval_mask")
    test_eval_mask = _resolve_eval_mask(test_data, "eval_mask")

    _set_reproducible_seed(seed)
    model = GatedEdgeGATv2V3(
        node_feature_dim=node_dim,
        edge_feature_dim=EDGE_FEATURE_DIM,
        hidden_dim=GNN_HYPERPARAMS["hidden_dim"],
        dropout=GNN_HYPERPARAMS["dropout"],
        num_classes=NUM_CLASSES,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    active_train_labels = train_data.y[train_eval_mask]
    criterion, loss_meta = build_v3_criterion(
        loss_config=exp_cfg["loss_config"],
        active_train_labels=active_train_labels,
        num_classes=NUM_CLASSES,
        device=device,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = StepLR(
        optimizer,
        step_size=GNN_HYPERPARAMS["scheduler_step"],
        gamma=GNN_HYPERPARAMS["scheduler_gamma"],
    )

    x_tr = train_data.x.to(device)
    ei_tr = train_data.edge_index.to(device)
    ea_tr = train_data.edge_attr.to(device)
    y_tr = train_data.y.to(device)
    tr_mask_dev = train_eval_mask.to(device)
    valid_aug = [d for d in aug_data if d is not None][:8]

    best_val_loss = float("inf")
    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    patience_count = 0
    epochs_completed = 0
    training_history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        epochs_completed = epoch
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
        training_history.append({
            "epoch": int(epoch),
            "train_loss": round(float(loss.item()), 5),
            "val_ce_loss": round(float(val_loss), 5),
            "val_macro_f1": round(float(val_f1), 4),
            "lr": float(optimizer.param_groups[0]["lr"]),
        })

        if val_f1 > best_val_f1 or (val_f1 == best_val_f1 and val_loss < best_val_loss):
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    train_all = _compute_cohort_metrics(model, train_data, device, mask_attr="eval_mask", allow_empty=False)
    val_all = _compute_cohort_metrics(model, val_data, device, mask_attr="eval_mask", allow_empty=False)
    test_all = _compute_cohort_metrics(model, test_data, device, mask_attr="eval_mask", allow_empty=False)
    test_trans = _compute_cohort_metrics(model, test_data, device, mask_attr="transition_eval_mask", allow_empty=True)
    test_static_mask = test_data.eval_mask & (~test_data.transition_eval_mask)
    test_static = _compute_cohort_metrics(model, test_data, device, mask_attr="static_eval_mask", custom_mask=test_static_mask)

    # Pre-cutoff high-activity cohort (75th percentile of train_eval_mask 24h in+out velocity; zero test-label leakage)
    tr_act_24h = train_data.x_temporal[:, 2] + train_data.x_temporal[:, 5]
    q75_thresh = float(torch.quantile(tr_act_24h[train_eval_mask], 0.75).item())
    te_act_24h = test_data.x_temporal[:, 2] + test_data.x_temporal[:, 5]
    test_high_act_mask = test_eval_mask & (te_act_24h >= q75_thresh)
    test_high_act = _compute_cohort_metrics(
        model, test_data, device, mask_attr="high_activity_eval_mask", allow_empty=True, custom_mask=test_high_act_mask
    )

    model.eval()
    with torch.no_grad():
        _, g_test = model.forward_with_diagnostics(
            test_data.x.to(device), test_data.edge_index.to(device), edge_attr=test_data.edge_attr.to(device)
        )
        gate_diag = {
            "overall_eval_mask": compute_gate_diagnostics(g_test, test_eval_mask),
            "static_cohort": compute_gate_diagnostics(g_test, test_static_mask),
            "transition_cohort": compute_gate_diagnostics(g_test, test_data.transition_eval_mask),
        }

    elapsed = round(time.time() - t0, 2)
    os.makedirs(save_dir, exist_ok=True)
    prefix = f"v3_{exp_cfg['subdir']}_seed{seed}"
    ckpt_path = os.path.join(save_dir, f"{prefix}.pt")
    meta_path = os.path.join(save_dir, f"{prefix}_meta.json")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_type": GATED_EDGE_GATV2_TYPE,
            "model_version": V3_E3_VERSION,
            "exp_id": exp_id,
            "seed": seed,
            "best_epoch": best_epoch,
            "node_feature_dim": node_dim,
            "edge_feature_dim": EDGE_FEATURE_DIM,
            "num_classes": NUM_CLASSES,
            "loss_config": loss_meta,
        },
        ckpt_path,
    )
    h_ckpt = hashlib.sha256()
    with open(ckpt_path, "rb") as hf:
        for chunk in iter(lambda: hf.read(65536), b""):
            h_ckpt.update(chunk)
    ckpt_sha256 = h_ckpt.hexdigest()

    if exp_id == "E3-A":
        feat_schema = list(NODE_FEATURE_NAMES) + list(V3_GROUP_A_NAMES)
    elif exp_id == "E3-B":
        feat_schema = list(NODE_FEATURE_NAMES) + list(V3_GROUP_B1_NAMES) + list(V3_GROUP_B2_NAMES)
    else:
        feat_schema = list(NODE_FEATURE_NAMES) + list(V3_TEMPORAL_FEATURE_NAMES)

    meta = {
        "stage": exp_id,
        "name": exp_cfg["name"],
        "model_type": GATED_EDGE_GATV2_TYPE,
        "model_version": V3_E3_VERSION,
        "seed": seed,
        "node_feature_dim": node_dim,
        "edge_feature_dim": EDGE_FEATURE_DIM,
        "feature_schema": feat_schema,
        "total_params": total_params,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(float(best_val_f1), 6),
        "best_val_unadjusted_ce_loss": round(float(best_val_loss), 6),
        "epochs_completed": epochs_completed,
        "training_time_sec": elapsed,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": ckpt_sha256,
        "loss_config": loss_meta,
        "high_activity_q75_train_threshold": round(q75_thresh, 6),
        "training_history": training_history,
        "training_metrics": _strip_arrays(train_all),
        "validation_metrics": _strip_arrays(val_all),
        "test_metrics": {
            **_strip_arrays(test_all),
            "static_cohort": _strip_arrays(test_static),
            "transition_cohort": _strip_arrays(test_trans),
            "high_activity_cohort": _strip_arrays(test_high_act),
        },
        "gate_diagnostics": gate_diag,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="ADSL V3-E3 Experiment Runner")
    parser.add_argument(
        "--execute-training",
        action="store_true",
        help="Explicit authorization flag required to execute V3-E3 training.",
    )
    args = parser.parse_args()
    if not args.execute_training:
        print(
            "[SAFEGUARD] Training not authorized. Pass --execute-training only after "
            "explicit user approval of the V3-E3 training phase."
        )
        return 1

    dataset_42 = build_v3_e3_dataset(
        graph=None,
        save_scaler_path=V3_E3_SCALER_PATH,
        hydrate_risk=True,
        seed=42,
    )

    all_exps: Dict[str, Any] = {}
    for exp_id, cfg in E3_EXPERIMENTS.items():
        print(f"\n=== Running {exp_id} ({cfg['name']}) ===")
        ds_exp = _slice_dataset_for_exp(dataset_42, exp_id)
        runs = [train_v3_e3_seed(cfg, ds_exp, s) for s in V3_SEEDS]
        all_exps[exp_id] = {
            "config": cfg,
            "aggregate": {
                "test_overall": {
                    "accuracy": _mean_std([r["test_metrics"]["accuracy"] for r in runs]),
                    "macro_f1": _mean_std([r["test_metrics"]["f1_score"] for r in runs]),
                    "weighted_f1": _mean_std([r["test_metrics"]["f1_weighted"] for r in runs]),
                    "mule_f1": _mean_std([r["test_metrics"]["per_class"]["MULE"]["f1_score"] for r in runs]),
                    "mule_roc_auc": _mean_std([r["test_metrics"]["mule_roc_auc"] for r in runs]),
                    "mule_pr_auc": _mean_std([r["test_metrics"]["mule_pr_auc"] for r in runs]),
                },
                "test_static_cohort": {
                    "macro_f1": _mean_std([r["test_metrics"]["static_cohort"]["f1_score"] for r in runs]),
                },
                "test_transition_cohort": {
                    "three_class_macro_f1": _mean_std([r["test_metrics"]["transition_cohort"]["f1_score"] for r in runs]),
                    "active_class_macro_f1": _mean_std([r["test_metrics"]["transition_cohort"]["active_macro_f1"] for r in runs]),
                    "mule_precision": _mean_std([r["test_metrics"]["transition_cohort"]["per_class"]["MULE"]["precision"] for r in runs]),
                    "mule_recall": _mean_std([r["test_metrics"]["transition_cohort"]["per_class"]["MULE"]["recall"] for r in runs]),
                    "mule_f1": _mean_std([r["test_metrics"]["transition_cohort"]["per_class"]["MULE"]["f1_score"] for r in runs]),
                },
                "test_high_activity_cohort": {
                    "macro_f1": _mean_std([r["test_metrics"]["high_activity_cohort"]["f1_score"] for r in runs]),
                    "mule_f1": _mean_std([r["test_metrics"]["high_activity_cohort"]["per_class"]["MULE"]["f1_score"] for r in runs]),
                },
            },
            "seed_runs": runs,
        }

    with open(V3_E0_REFERENCE_PATH, "r") as f:
        e0_ref = json.load(f)
    with open(V3_E1_RESULTS_PATH, "r") as f:
        e1_ref = json.load(f)
    with open(V3_E2_RESULTS_PATH, "r") as f:
        e2_ref = json.load(f)

    payload = {
        "stage": "V3-E3",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seeds": V3_SEEDS,
        "imputation_stats": dataset_42["imputation_stats"],
        "experiments": all_exps,
        "baselines": {
            "v2_edge_gatv2_full": e0_ref.get("c4c_three_seed_baselines", {}).get("EdgeGATv2_V2_Full"),
            "v3_e1_gated_edge_gatv2": e1_ref.get("aggregate"),
            "v3_e2a_focal": e2_ref.get("e2a", {}).get("aggregate"),
            "v3_e2b_logit_adj": e2_ref.get("e2b", {}).get("aggregate"),
        },
    }
    os.makedirs(V3_E3_DIR, exist_ok=True)
    with open(V3_E3_RESULTS_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
