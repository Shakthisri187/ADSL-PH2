"""
ADSL V3-E1 Isolated Trainer.

Matches the accepted V2 training protocol exactly (splits, masks, dynamic
class weights, 8 augmented subgraphs at 0.25 loss weight, Adam, StepLR(40, 0.5),
grad clip 1.0, early stopping on val_f1 with val_loss tie-break), changing only
the model architecture (GatedEdgeGATv2V3) and isolated V3 output paths.
"""

import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim.lr_scheduler import StepLR

from gnn_detection.dataset_builder import build_dataset
from gnn_detection.trainer import (
    _compute_class_weights,
    _compute_cohort_metrics,
    _evaluate,
    _resolve_eval_mask,
    _set_reproducible_seed,
)

from .config_v3 import (
    EDGE_FEATURE_DIM,
    GATED_EDGE_GATV2_TYPE,
    GATED_EDGE_GATV2_VERSION,
    GNN_HYPERPARAMS,
    NODE_FEATURE_DIM,
    NUM_CLASSES,
    V3_E1_DIR,
)
from .losses_v3 import build_v3_criterion
from .model_v3 import GatedEdgeGATv2V3, compute_gate_diagnostics


def _strip_arrays(cohort: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in cohort.items() if k not in ("y_true", "y_pred")}


def _compute_v3_augmented_subgraph_loss(
    model: nn.Module,
    aug_batch: List[Any],
    criterion: nn.Module,
    device: torch.device,
) -> tuple:
    """
    Computes average supervised loss across augmented subgraphs strictly over each
    subgraph's inherited eval_mask, explicitly passing edge_attr to GatedEdgeGATv2V3.
    """
    aug_loss_total = torch.tensor(0.0, device=device)
    valid_count = 0
    skipped_count = 0
    for d_aug in aug_batch:
        if d_aug is None:
            skipped_count += 1
            continue
        a_mask = getattr(d_aug, "eval_mask", None)
        if a_mask is None or int(a_mask.sum().item()) == 0:
            skipped_count += 1
            continue
        ax = d_aug.x.to(device)
        aei = d_aug.edge_index.to(device)
        aea = d_aug.edge_attr.to(device) if getattr(d_aug, "edge_attr", None) is not None else None
        ay = d_aug.y.to(device)
        al = model(ax, aei, edge_attr=aea)
        aug_loss_total = aug_loss_total + criterion(al[a_mask.to(device)], ay[a_mask.to(device)])
        valid_count += 1
    if valid_count > 0:
        return aug_loss_total / float(valid_count), valid_count, skipped_count
    return aug_loss_total, 0, skipped_count


def train_v3(
    seed: int = 42,
    precomputed_dataset: Optional[Dict[str, Any]] = None,
    save_dir: str = V3_E1_DIR,
    loss_config: Optional[Dict[str, Any]] = None,
    stage: str = "V3-E1",
    ckpt_prefix: str = "v3_e1",
    model_version: str = GATED_EDGE_GATV2_VERSION,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Trains GatedEdgeGATv2V3 for a single seed under the V2-matched protocol
    with configurable loss_config (defaulting to V2-matched CrossEntropyLoss).
    Validation checkpoint selection always uses val_macro_f1 with ordinary
    unweighted CrossEntropyLoss on unadjusted validation logits as tie-breaker.
    Never modifies V1/V2 checkpoints, metadata, scalers, or databases.
    """
    _set_reproducible_seed(seed)
    device = torch.device("cpu")

    epochs = int(GNN_HYPERPARAMS["epochs"])
    patience = int(GNN_HYPERPARAMS["early_stop_patience"])
    lr = float(GNN_HYPERPARAMS["learning_rate"])
    weight_decay = float(GNN_HYPERPARAMS["weight_decay"])

    t0 = time.time()
    dataset = (
        precomputed_dataset
        if precomputed_dataset is not None
        else build_dataset(graph=None, save_scaler_path=None, hydrate_risk=True, seed=seed)
    )

    train_data = dataset["train_data"]
    val_data = dataset["val_data"]
    test_data = dataset["test_data"]
    aug_data = dataset.get("aug_data", [])
    norm_params = dataset.get("norm_params", {})

    for split_name, d_obj in [("train", train_data), ("val", val_data), ("test", test_data)]:
        if getattr(d_obj, "norm_mode", None) != "training_fitted":
            raise RuntimeError(f"Split '{split_name}' did not use training_fitted normalization.")
        if getattr(d_obj, "norm_params_used", None) != norm_params:
            raise RuntimeError(f"Split '{split_name}' norm_params_used mismatch with training norm_params.")

    train_eval_mask = _resolve_eval_mask(train_data, "eval_mask")
    val_eval_mask = _resolve_eval_mask(val_data, "eval_mask")
    test_eval_mask = _resolve_eval_mask(test_data, "eval_mask")

    _set_reproducible_seed(seed)
    model = GatedEdgeGATv2V3(
        node_feature_dim=NODE_FEATURE_DIM,
        edge_feature_dim=EDGE_FEATURE_DIM,
        hidden_dim=GNN_HYPERPARAMS["hidden_dim"],
        dropout=GNN_HYPERPARAMS["dropout"],
        num_classes=NUM_CLASSES,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    active_train_labels = train_data.y[train_eval_mask]
    class_weights = _compute_class_weights(
        active_train_labels,
        num_classes=NUM_CLASSES,
        smoothing_power=0.5,
    )

    criterion, loss_meta = build_v3_criterion(
        loss_config=loss_config,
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

    x_train = train_data.x.to(device)
    ei_train = train_data.edge_index.to(device)
    ea_train = train_data.edge_attr.to(device)
    y_train = train_data.y.to(device)
    train_mask_dev = train_eval_mask.to(device)
    valid_aug_subgraphs = [d for d in aug_data if d is not None]

    best_val_loss = float("inf")
    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    patience_count = 0
    epochs_completed = 0

    for epoch in range(1, epochs + 1):
        epochs_completed = epoch
        model.train()
        optimizer.zero_grad()

        logits = model(x_train, ei_train, edge_attr=ea_train)
        loss = criterion(logits[train_mask_dev], y_train[train_mask_dev])

        if valid_aug_subgraphs:
            aug_sample = valid_aug_subgraphs[:8]
            aug_loss, valid_aug_cnt, _ = _compute_v3_augmented_subgraph_loss(
                model=model,
                aug_batch=aug_sample,
                criterion=criterion,
                device=device,
            )
            if valid_aug_cnt > 0:
                loss = loss + 0.25 * aug_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        val_loss, val_acc, vyt, vyp = _evaluate(model, val_data, device, mask_attr="eval_mask")
        val_f1 = float(f1_score(vyt, vyp, average="macro", zero_division=0))

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(
                f"  [Seed {seed}] Epoch {epoch:>3} | Loss {loss.item():.5f} | "
                f"Val Loss {val_loss:.5f} | Val F1 {val_f1:.4f}"
            )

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

    # ── Final Post-Hoc Evaluation (No Test Labels Used in Selection) ─────────
    train_all = _compute_cohort_metrics(model, train_data, device, mask_attr="eval_mask", allow_empty=False)
    val_all = _compute_cohort_metrics(model, val_data, device, mask_attr="eval_mask", allow_empty=False)
    test_all = _compute_cohort_metrics(model, test_data, device, mask_attr="eval_mask", allow_empty=False)

    test_trans = _compute_cohort_metrics(model, test_data, device, mask_attr="transition_eval_mask", allow_empty=True)
    test_static_mask = test_data.eval_mask & (~test_data.transition_eval_mask)
    test_static = _compute_cohort_metrics(model, test_data, device, mask_attr="static_eval_mask", custom_mask=test_static_mask)

    # Mandatory Gate Diagnostics (post-hoc eval mode, zero label access)
    model.eval()
    with torch.no_grad():
        _, g_test = model.forward_with_diagnostics(
            test_data.x.to(device),
            test_data.edge_index.to(device),
            edge_attr=test_data.edge_attr.to(device),
        )
        gate_diag = {
            "overall_eval_mask": compute_gate_diagnostics(g_test, test_eval_mask),
            "static_cohort": compute_gate_diagnostics(g_test, test_static_mask),
            "transition_cohort": compute_gate_diagnostics(g_test, test_data.transition_eval_mask),
        }

    elapsed = round(time.time() - t0, 2)
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, f"{ckpt_prefix}_seed{seed}.pt")
    meta_path = os.path.join(save_dir, f"{ckpt_prefix}_seed{seed}_meta.json")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_type": GATED_EDGE_GATV2_TYPE,
            "model_version": model_version,
            "seed": seed,
            "best_epoch": best_epoch,
            "node_feature_dim": NODE_FEATURE_DIM,
            "edge_feature_dim": EDGE_FEATURE_DIM,
            "num_classes": NUM_CLASSES,
            "loss_config": loss_meta,
        },
        ckpt_path,
    )

    meta = {
        "stage": stage,
        "model_type": GATED_EDGE_GATV2_TYPE,
        "model_version": model_version,
        "seed": seed,
        "total_params": total_params,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(float(best_val_f1), 6),
        "best_val_unadjusted_ce_loss": round(float(best_val_loss), 6),
        "epochs_completed": epochs_completed,
        "training_time_sec": elapsed,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": ckpt_path,
        "loss_config": loss_meta,
        "class_weights": {
            "NORMAL": round(float(class_weights[0]), 6),
            "SUSPICIOUS": round(float(class_weights[1]), 6),
            "MULE": round(float(class_weights[2]), 6),
        },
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


def train_v3_e1(
    seed: int = 42,
    precomputed_dataset: Optional[Dict[str, Any]] = None,
    save_dir: str = V3_E1_DIR,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Preserves exact V3-E1 behavior with default V2-matched CrossEntropyLoss."""
    return train_v3(
        seed=seed,
        precomputed_dataset=precomputed_dataset,
        save_dir=save_dir,
        loss_config=None,
        stage="V3-E1",
        ckpt_prefix="v3_e1",
        model_version=GATED_EDGE_GATV2_VERSION,
        verbose=verbose,
    )
