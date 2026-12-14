"""
ADSL V3 — A3 Direct Node-Feature Ablation Runner.

Evaluates V2 (EdgeGATv2MuleDetectorV2), V3-E1 (GatedEdgeGATv2V3 + CE), and
V3-E2A (GatedEdgeGATv2V3 + Focal gamma=1.0, p=0.0) across three controlled
node-feature ablation variants:
  - A3-A: Cumulative Degree & Count Node-Feature Ablation (drops 8 features)
  - A3-B: Topology-Threshold & Pattern Node-Feature Ablation (drops 5 features)
  - A3-C: Combined Direct Node-Feature Ablation (drops all 13 features)

Requires explicit `--execute-training` authorization flag to run training.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim.lr_scheduler import StepLR

from gnn_detection.config import (
    EDGE_FEATURE_DIM,
    GNN_HYPERPARAMS,
    NODE_FEATURE_DIM,
    NODE_FEATURE_NAMES,
    NUM_CLASSES,
)
from gnn_detection.dataset_builder import build_dataset
from gnn_detection.model import EdgeGATv2MuleDetectorV2
from gnn_detection.trainer import (
    _compute_cohort_metrics,
    _evaluate,
    _forward_model,
    _resolve_eval_mask,
    _set_reproducible_seed,
)
from gnn_detection_v3.config_v3 import (
    V3_E0_REFERENCE_PATH,
    V3_E1_RESULTS_PATH,
    V3_MODELS_DIR,
    V3_SEEDS,
)
from gnn_detection_v3.losses_v3 import build_v3_criterion
from gnn_detection_v3.model_v3 import GatedEdgeGATv2V3, compute_gate_diagnostics
from gnn_detection_v3.trainer_v3 import _compute_v3_augmented_subgraph_loss, _strip_arrays

V3_A3_DIR = os.path.join(V3_MODELS_DIR, "a3")
V3_A3_RESULTS_PATH = os.path.join(V3_A3_DIR, "v3_a3_results.json")
V3_E2_RESULTS_PATH = os.path.join(V3_MODELS_DIR, "e2", "v3_e2_results.json")

A3_CONFIGS: Dict[str, Dict[str, Any]] = {
    "A3-A": {
        "id": "A3-A",
        "name": "Cumulative Degree & Count Node-Feature Ablation",
        "drop_node_indices": [2, 3, 4, 5, 6, 13, 14, 15],
        "drop_node_names": [NODE_FEATURE_NAMES[i] for i in [2, 3, 4, 5, 6, 13, 14, 15]],
    },
    "A3-B": {
        "id": "A3-B",
        "name": "Topology-Threshold & Pattern Node-Feature Ablation",
        "drop_node_indices": [7, 8, 9, 10, 21],
        "drop_node_names": [NODE_FEATURE_NAMES[i] for i in [7, 8, 9, 10, 21]],
    },
    "A3-C": {
        "id": "A3-C",
        "name": "Combined Direct Node-Feature Ablation",
        "drop_node_indices": [2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 21],
        "drop_node_names": [NODE_FEATURE_NAMES[i] for i in [2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 21]],
    },
}

A3_MODELS: Dict[str, Dict[str, Any]] = {
    "v2": {
        "model_key": "v2",
        "arch": "EDGE_GATV2_V2",
        "loss_config": {"type": "ce_weighted", "smoothing_power": 0.5},
        "subdir": "v2",
    },
    "e1": {
        "model_key": "e1",
        "arch": "GATED_EDGE_GATV2_V3",
        "loss_config": {"type": "ce_weighted", "smoothing_power": 0.5},
        "subdir": "e1",
    },
    "e2a": {
        "model_key": "e2a",
        "arch": "GATED_EDGE_GATV2_V3",
        "loss_config": {"type": "focal", "gamma": 1.0, "smoothing_power": 0.0},
        "subdir": "e2a",
    },
}


def apply_a3_mask_to_data(data: Any, drop_node_indices: List[int]) -> Any:
    if data is None:
        return None
    cloned = data.clone()
    if drop_node_indices:
        cloned.x = cloned.x.clone()
        cloned.x[:, drop_node_indices] = 0.0
    return cloned


def apply_a3_mask_to_dataset(dataset: Dict[str, Any], drop_node_indices: List[int]) -> Dict[str, Any]:
    """
    Applies node-feature mask consistently across cloned train_data, val_data,
    test_data, and aug_data without touching edge_attr, labels, or masks.
    """
    out = dict(dataset)
    out["train_data"] = apply_a3_mask_to_data(dataset.get("train_data"), drop_node_indices)
    out["val_data"] = apply_a3_mask_to_data(dataset.get("val_data"), drop_node_indices)
    out["test_data"] = apply_a3_mask_to_data(dataset.get("test_data"), drop_node_indices)
    out["aug_data"] = [
        apply_a3_mask_to_data(d_aug, drop_node_indices)
        for d_aug in dataset.get("aug_data", [])
        if d_aug is not None
    ]
    return out


def install_a3_mask_hooks(model: nn.Module, drop_node_indices: List[int]) -> List[Any]:
    """
    Installs a forward hook on model.input_norm so that:
      1. LayerNorm mean/variance are computed strictly over retained feature indices.
      2. Learned affine weight/bias are applied only to retained indices.
      3. Masked dimensions are forced to exactly 0.0 afterward, ensuring zero
         gradients flow back through masked input columns or masked affine params.
    Works identically for EdgeGATv2MuleDetectorV2 and GatedEdgeGATv2V3.
    """
    drop_sorted = sorted(set(int(i) for i in drop_node_indices))
    if not drop_sorted or not hasattr(model, "input_norm"):
        return []

    keep_node = [i for i in range(NODE_FEATURE_DIM) if i not in drop_sorted]

    def _node_input_norm_hook(mod: nn.LayerNorm, args: Tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
        x_in = args[0]
        if len(keep_node) == 0:
            return torch.zeros_like(output)
        keep_idx = torch.tensor(keep_node, dtype=torch.long, device=x_in.device)
        x_keep = x_in[:, keep_idx]
        mean_k = x_keep.mean(dim=-1, keepdim=True)
        var_k = x_keep.var(dim=-1, unbiased=False, keepdim=True)
        x_k_norm = (x_keep - mean_k) / torch.sqrt(var_k + mod.eps)
        if mod.elementwise_affine:
            x_k_norm = x_k_norm * mod.weight[keep_idx] + mod.bias[keep_idx]
        out_x = torch.zeros_like(x_in)
        out_x[:, keep_idx] = x_k_norm
        return out_x

    handle = model.input_norm.register_forward_hook(_node_input_norm_hook)
    return [handle]


def _build_a3_model(arch: str) -> nn.Module:
    if arch == "EDGE_GATV2_V2":
        return EdgeGATv2MuleDetectorV2(
            node_feature_dim=NODE_FEATURE_DIM,
            edge_feature_dim=EDGE_FEATURE_DIM,
        )
    if arch == "GATED_EDGE_GATV2_V3":
        return GatedEdgeGATv2V3(
            node_feature_dim=NODE_FEATURE_DIM,
            edge_feature_dim=EDGE_FEATURE_DIM,
            hidden_dim=GNN_HYPERPARAMS["hidden_dim"],
            dropout=GNN_HYPERPARAMS["dropout"],
            num_classes=NUM_CLASSES,
        )
    raise ValueError(f"Unsupported A3 arch: {arch!r}")


def _mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(np.mean(arr)), 4), "std": round(float(np.std(arr, ddof=0)), 4)}


def train_a3_seed(
    model_cfg: Dict[str, Any],
    a3_cfg: Dict[str, Any],
    masked_dataset: Dict[str, Any],
    seed: int,
) -> Dict[str, Any]:
    _set_reproducible_seed(seed)
    device = torch.device("cpu")
    arch = model_cfg["arch"]
    drop_idx = a3_cfg["drop_node_indices"]

    epochs = int(GNN_HYPERPARAMS["epochs"])
    patience = int(GNN_HYPERPARAMS["early_stop_patience"])
    lr = float(GNN_HYPERPARAMS["learning_rate"])
    weight_decay = float(GNN_HYPERPARAMS["weight_decay"])

    t0 = time.time()
    train_data = masked_dataset["train_data"]
    val_data = masked_dataset["val_data"]
    test_data = masked_dataset["test_data"]
    aug_data = masked_dataset.get("aug_data", [])

    train_eval_mask = _resolve_eval_mask(train_data, "eval_mask")
    val_eval_mask = _resolve_eval_mask(val_data, "eval_mask")
    test_eval_mask = _resolve_eval_mask(test_data, "eval_mask")

    _set_reproducible_seed(seed)
    model = _build_a3_model(arch).to(device)
    hooks = install_a3_mask_hooks(model, drop_idx)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    try:
        active_train_labels = train_data.y[train_eval_mask]
        criterion, loss_meta = build_v3_criterion(
            loss_config=model_cfg["loss_config"],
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
                if isinstance(model, GatedEdgeGATv2V3):
                    aug_loss, valid_cnt, _ = _compute_v3_augmented_subgraph_loss(model, valid_aug, criterion, device)
                else:
                    aug_total = torch.tensor(0.0, device=device)
                    valid_cnt = 0
                    for d_aug in valid_aug:
                        am = getattr(d_aug, "eval_mask", None)
                        if am is not None and int(am.sum().item()) > 0:
                            al = _forward_model(model, d_aug.x.to(device), d_aug.edge_index.to(device), d_aug.edge_attr.to(device))
                            aug_total = aug_total + criterion(al[am.to(device)], d_aug.y.to(device)[am.to(device)])
                            valid_cnt += 1
                    aug_loss = aug_total / float(valid_cnt) if valid_cnt > 0 else aug_total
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

        gate_diag = None
        if isinstance(model, GatedEdgeGATv2V3):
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
    finally:
        for h in hooks:
            h.remove()

    elapsed = round(time.time() - t0, 2)
    save_dir = os.path.join(V3_A3_DIR, model_cfg["subdir"], a3_cfg["id"].lower().replace("-", ""))
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, f"{model_cfg['model_key']}_{a3_cfg['id'].lower().replace('-', '')}_seed{seed}.pt")
    meta_path = os.path.join(save_dir, f"{model_cfg['model_key']}_{a3_cfg['id'].lower().replace('-', '')}_seed{seed}_meta.json")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_key": model_cfg["model_key"],
            "arch": arch,
            "a3_variant": a3_cfg["id"],
            "drop_node_indices": drop_idx,
            "seed": seed,
            "best_epoch": best_epoch,
            "loss_config": loss_meta,
        },
        ckpt_path,
    )
    h_ckpt = hashlib.sha256()
    with open(ckpt_path, "rb") as hf:
        for chunk in iter(lambda: hf.read(65536), b""):
            h_ckpt.update(chunk)

    meta = {
        "stage": f"A3-{model_cfg['model_key'].upper()}-{a3_cfg['id']}",
        "model_key": model_cfg["model_key"],
        "arch": arch,
        "a3_variant": a3_cfg["id"],
        "a3_name": a3_cfg["name"],
        "drop_node_indices": drop_idx,
        "seed": seed,
        "total_params": total_params,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(float(best_val_f1), 6),
        "best_val_unadjusted_ce_loss": round(float(best_val_loss), 6),
        "epochs_completed": epochs_completed,
        "training_time_sec": elapsed,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": h_ckpt.hexdigest(),
        "loss_config": loss_meta,
        "training_history": training_history,
        "training_metrics": _strip_arrays(train_all),
        "validation_metrics": _strip_arrays(val_all),
        "test_metrics": {
            **_strip_arrays(test_all),
            "static_cohort": _strip_arrays(test_static),
            "transition_cohort": _strip_arrays(test_trans),
        },
        "gate_diagnostics": gate_diag,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="ADSL V3 A3 Direct Node-Feature Ablation Runner")
    parser.add_argument(
        "--execute-training",
        action="store_true",
        help="Explicit authorization flag required to execute the 27 A3 training runs.",
    )
    args = parser.parse_args()
    if not args.execute_training:
        print(
            "[SAFEGUARD] A3 training not authorized. Pass --execute-training only after "
            "explicit Phase 2 approval."
        )
        return 1

    base_dataset = build_dataset(graph=None, save_scaler_path=None, hydrate_risk=True, seed=42)
    results: Dict[str, Any] = {}
    for m_key, m_cfg in A3_MODELS.items():
        results[m_key] = {}
        for a3_id, a3_cfg in A3_CONFIGS.items():
            print(f"\n=== Running {m_key.upper()} / {a3_id} ({a3_cfg['name']}) ===")
            masked_ds = apply_a3_mask_to_dataset(base_dataset, a3_cfg["drop_node_indices"])
            runs = [train_a3_seed(m_cfg, a3_cfg, masked_ds, s) for s in V3_SEEDS]
            results[m_key][a3_id] = {
                "config": a3_cfg,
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
                },
                "seed_runs": runs,
            }

    os.makedirs(V3_A3_DIR, exist_ok=True)
    with open(V3_A3_RESULTS_PATH, "w") as f:
        json.dump(
            {
                "stage": "V3-A3",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "seeds": V3_SEEDS,
                "results": results,
            },
            f,
            indent=2,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
