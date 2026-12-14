"""
GNN Training Pipeline.
Trains the GATv2 / Edge-Aware GATv2 money mule detector on the live transaction graph.

Usage (from backend/):
    python -m gnn_detection.trainer

Stage B-4 & Stage C-2 Enhancements:
  - Deterministic seeding across Python random, NumPy, and PyTorch.
  - Enforces training-fitted feature normalization across train, val, test, and aug_data.
  - Edge-aware forward dispatch (_forward_model) passing all 10 edge features (edge_attr)
    to EdgeGATv2MuleDetectorV2 while preserving V1 GATv2MuleDetector compatibility.
  - Smoothed inverse-frequency class weights fitted strictly on active training cohort
    (train_data.y[train_data.eval_mask]).
  - Supervised training loss computed strictly on eval_mask nodes (context-only nodes
    participate in message passing only; augmented subgraphs with 0 active eval_mask
    nodes are skipped without fallback).
  - Isolates V2 checkpoints, metadata, and normalization scaler under V2 paths
    (MODEL_PATH_V2, METADATA_PATH_V2, SCALER_PATH_V2) to preserve V1 artifacts unchanged.
"""

import json
import os
import random
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.optim.lr_scheduler import StepLR

from .config import (
    ABLATION_CONFIGS,
    ABLATION_RESULTS_PATH_V2,
    DATASET_SPLITS,
    EDGE_FEATURE_DIM,
    EDGE_FEATURE_NAMES,
    GNN_HYPERPARAMS,
    GNN_MODEL_TYPE,
    GNN_MODEL_VERSION,
    GNN_MODEL_VERSION_V2,
    LABEL_MULE,
    LABEL_NAMES,
    LABEL_NORMAL,
    LABEL_SUSPICIOUS,
    METADATA_PATH,
    METADATA_PATH_V2,
    MODEL_PATH,
    MODEL_PATH_V2,
    NODE_FEATURE_DIM,
    NODE_FEATURE_NAMES,
    NUM_CLASSES,
    SCALER_PATH_V2,
)
from .dataset_builder import build_dataset
from .model import EdgeGATv2MuleDetectorV2, build_model


def _set_reproducible_seed(seed: int = 42) -> None:
    """Seeds Python random, NumPy, and PyTorch RNGs for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_class_weights(
    labels_tensor: torch.Tensor,
    num_classes: int = NUM_CLASSES,
    smoothing_power: float = 0.5,
) -> torch.Tensor:
    """
    Computes smoothed inverse-frequency class weights for imbalanced datasets:
      raw_w = (total / (num_classes * count_c)) ** smoothing_power
    Normalized so mean(weights) == 1.0 when smoothing_power != 1.0.
    When smoothing_power == 1.0, returns unnormalized total / (num_classes * counts).
    """
    counts = torch.bincount(labels_tensor, minlength=num_classes).float()
    counts = torch.clamp(counts, min=1.0)
    total = counts.sum()
    base_weights = total / (num_classes * counts)
    if abs(float(smoothing_power) - 1.0) < 1e-8:
        return base_weights
    smoothed = base_weights ** float(smoothing_power)
    norm_weights = smoothed / smoothed.mean().clamp(min=1e-8)
    return norm_weights


def _forward_model(
    model: nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Dispatches forward pass with edge_attr for EdgeGATv2MuleDetectorV2 and
    without edge_attr for V1 GATv2MuleDetector / GraphSAGEMuleDetector.
    """
    if isinstance(model, EdgeGATv2MuleDetectorV2):
        return model(x, edge_index, edge_attr=edge_attr)
    return model(x, edge_index)


def _apply_ablation_to_data(
    data: Any,
    ablation_config: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    Returns a deep-cloned PyG Data object with the requested feature/edge ablation applied.
    Never mutates the input Data object in place.
    """
    if data is None:
        return None
    cloned = data.clone()
    if not ablation_config:
        return cloned

    drop_node = sorted(set(int(i) for i in ablation_config.get("drop_node_indices", [])))
    drop_edge = sorted(set(int(i) for i in ablation_config.get("drop_edge_indices", [])))
    zero_all_edge = bool(ablation_config.get("zero_all_edge_attr", False))
    self_loop_only = bool(ablation_config.get("self_loop_only", False))

    if drop_node:
        cloned.x = cloned.x.clone()
        cloned.x[:, drop_node] = 0.0

    if self_loop_only:
        n_nodes = int(cloned.num_nodes)
        loop_idx = torch.arange(n_nodes, dtype=torch.long, device=cloned.x.device)
        cloned.edge_index = torch.stack([loop_idx, loop_idx], dim=0)
        cloned.edge_attr = torch.zeros(
            (n_nodes, EDGE_FEATURE_DIM),
            dtype=cloned.x.dtype,
            device=cloned.x.device,
        )
    elif getattr(cloned, "edge_attr", None) is not None:
        cloned.edge_attr = cloned.edge_attr.clone()
        if zero_all_edge or len(drop_edge) >= EDGE_FEATURE_DIM:
            cloned.edge_attr.zero_()
        elif drop_edge:
            cloned.edge_attr[:, drop_edge] = 0.0

    return cloned


def apply_ablation_to_dataset(
    dataset: Dict[str, Any],
    ablation_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Applies a controlled feature/message-passing ablation configuration consistently
    across cloned train_data, val_data, test_data, and aug_data without mutating
    the input dataset dictionary.
    """
    out: Dict[str, Any] = dict(dataset)
    out["train_data"] = _apply_ablation_to_data(dataset.get("train_data"), ablation_config)
    out["val_data"] = _apply_ablation_to_data(dataset.get("val_data"), ablation_config)
    out["test_data"] = _apply_ablation_to_data(dataset.get("test_data"), ablation_config)
    out["aug_data"] = [
        _apply_ablation_to_data(d_aug, ablation_config)
        for d_aug in dataset.get("aug_data", [])
        if d_aug is not None
    ]
    return out


def _install_ablation_hooks(
    model: nn.Module,
    ablation_config: Optional[Dict[str, Any]] = None,
) -> List[Any]:
    """
    Installs forward hooks on model.input_norm (and model.edge_norm / model.edge_proj for V2)
    so that:
      1. LayerNorm statistics (mean/variance) are computed strictly over retained feature dimensions.
      2. Dropped node feature columns remain identically 0.0 after input_norm and at the exact
         input to conv1 and res1.
      3. Dropped edge feature columns remain identically 0.0 after edge_norm/edge_proj and at the
         exact edge_attr input to conv1, conv2, and conv3.
    Returns a list of hook handles.
    """
    if not ablation_config:
        return []

    handles: List[Any] = []
    drop_node = sorted(set(int(i) for i in ablation_config.get("drop_node_indices", [])))
    drop_edge = sorted(set(int(i) for i in ablation_config.get("drop_edge_indices", [])))
    zero_all_edge = bool(ablation_config.get("zero_all_edge_attr", False))

    if drop_node and hasattr(model, "input_norm"):
        keep_node = [i for i in range(NODE_FEATURE_DIM) if i not in drop_node]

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

        handles.append(model.input_norm.register_forward_hook(_node_input_norm_hook))

    if (zero_all_edge or drop_edge) and isinstance(model, EdgeGATv2MuleDetectorV2):
        keep_edge = [] if zero_all_edge else [i for i in range(EDGE_FEATURE_DIM) if i not in drop_edge]

        if len(keep_edge) == 0:
            handles.append(model.edge_norm.register_forward_hook(lambda mod, args, output: torch.zeros_like(output)))
            handles.append(model.edge_proj.register_forward_hook(lambda mod, args, output: torch.zeros_like(output)))
        else:
            def _edge_norm_hook(mod: nn.LayerNorm, args: Tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
                e_in = args[0]
                keep_e_idx = torch.tensor(keep_edge, dtype=torch.long, device=e_in.device)
                e_keep = e_in[:, keep_e_idx]
                mean_e = e_keep.mean(dim=-1, keepdim=True)
                var_e = e_keep.var(dim=-1, unbiased=False, keepdim=True)
                e_k_norm = (e_keep - mean_e) / torch.sqrt(var_e + mod.eps)
                if mod.elementwise_affine:
                    e_k_norm = e_k_norm * mod.weight[keep_e_idx] + mod.bias[keep_e_idx]
                out_e = torch.zeros_like(e_in)
                out_e[:, keep_e_idx] = e_k_norm
                return out_e

            def _edge_proj_hook(mod: nn.Linear, args: Tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
                mask_e = torch.ones((1, EDGE_FEATURE_DIM), dtype=output.dtype, device=output.device)
                mask_e[0, drop_edge] = 0.0
                return output * mask_e

            handles.append(model.edge_norm.register_forward_hook(_edge_norm_hook))
            handles.append(model.edge_proj.register_forward_hook(_edge_proj_hook))

    return handles


def _resolve_eval_mask(
    data: Any,
    mask_attr: Optional[str] = "eval_mask",
) -> Optional[torch.Tensor]:
    """
    Retrieves and validates a boolean evaluation mask from a PyG Data object.
    Raises ValueError if the mask exists but has invalid dtype/shape or zero True entries.
    Never falls back to unmasked full-graph evaluation when a mask is present.
    """
    if not mask_attr:
        return None
    mask = getattr(data, mask_attr, None)
    if mask is None:
        return None
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise ValueError(f"Expected boolean tensor for '{mask_attr}', got {type(mask)}.")
    if mask.dim() != 1 or mask.numel() != int(data.num_nodes):
        raise ValueError(
            f"Mask '{mask_attr}' shape {tuple(mask.shape)} does not match num_nodes={data.num_nodes}."
        )
    selected = int(mask.sum().item())
    if selected == 0:
        raise ValueError(
            f"Empty evaluation cohort for '{mask_attr}': 0/{data.num_nodes} nodes selected. "
            f"Refusing to fall back to unmasked full-graph evaluation."
        )
    return mask


def _compute_augmented_subgraph_loss(
    model: nn.Module,
    aug_batch: List[Any],
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[torch.Tensor, int, int]:
    """
    Computes average supervised loss across augmented subgraphs strictly over each
    subgraph's inherited eval_mask.
    If an augmented subgraph has no eval_mask or 0 True entries in eval_mask,
    its supervised loss is skipped completely (never falling back to all subgraph nodes).

    Returns:
        (mean_aug_loss, valid_subgraph_count, skipped_subgraph_count)
    """
    aug_loss_total = torch.tensor(0.0, device=device)
    valid_count = 0
    skipped_count = 0

    for d_aug in aug_batch:
        if d_aug is None:
            skipped_count += 1
            continue
        a_mask = getattr(d_aug, "eval_mask", None)
        if a_mask is None:
            skipped_count += 1
            continue
        if not isinstance(a_mask, torch.Tensor) or a_mask.dtype != torch.bool or a_mask.numel() != int(d_aug.num_nodes):
            raise ValueError("Invalid eval_mask on augmented subgraph Data object.")

        active_nodes = int(a_mask.sum().item())
        if active_nodes == 0:
            skipped_count += 1
            continue

        ax = d_aug.x.to(device)
        aei = d_aug.edge_index.to(device)
        aea = d_aug.edge_attr.to(device) if getattr(d_aug, "edge_attr", None) is not None else None
        ay = d_aug.y.to(device)
        a_mask_dev = a_mask.to(device)

        al = _forward_model(model, ax, aei, aea)
        sub_loss = criterion(al[a_mask_dev], ay[a_mask_dev])
        aug_loss_total = aug_loss_total + sub_loss
        valid_count += 1

    if valid_count > 0:
        return aug_loss_total / float(valid_count), valid_count, skipped_count
    return aug_loss_total, 0, skipped_count


def _evaluate_with_proba(
    model: nn.Module,
    data: Any,
    device: torch.device,
    mask_attr: Optional[str] = "eval_mask",
    custom_mask: Optional[torch.Tensor] = None,
) -> Tuple[float, float, List[int], List[int], List[float]]:
    """
    Runs model evaluation on a Data object and returns:
        (loss, accuracy, y_true, y_pred, y_proba_mule)
    """
    if custom_mask is not None:
        mask = custom_mask
    else:
        mask = _resolve_eval_mask(data, mask_attr=mask_attr)

    model.eval()
    with torch.no_grad():
        x = data.x.to(device)
        edge_index = data.edge_index.to(device)
        edge_attr = data.edge_attr.to(device) if getattr(data, "edge_attr", None) is not None else None
        y = data.y.to(device)

        logits = _forward_model(model, x, edge_index, edge_attr=edge_attr)
        if mask is not None:
            mask_dev = mask.to(device)
            logits_eval = logits[mask_dev]
            y_eval = y[mask_dev]
        else:
            logits_eval = logits
            y_eval = y

        loss = F.cross_entropy(logits_eval, y_eval)
        probs = F.softmax(logits_eval, dim=-1)
        preds = logits_eval.argmax(dim=-1)

        y_true = y_eval.cpu().tolist()
        y_pred = preds.cpu().tolist()
        y_proba_mule = probs[:, LABEL_MULE].cpu().tolist()
        acc = accuracy_score(y_true, y_pred)

    return float(loss.item()), float(acc), y_true, y_pred, y_proba_mule


def _evaluate(
    model: nn.Module,
    data: Any,
    device: torch.device,
    mask_attr: Optional[str] = "eval_mask",
) -> Tuple[float, float, List[int], List[int]]:
    """
    Runs model evaluation on a Data object.
    When mask_attr (default 'eval_mask') is present on data, evaluates strictly over
    masked nodes and raises ValueError if the mask contains 0 True values.
    Returns (loss, accuracy, y_true, y_pred).
    """
    loss, acc, y_true, y_pred, _ = _evaluate_with_proba(
        model, data, device, mask_attr=mask_attr, custom_mask=None
    )
    return loss, acc, y_true, y_pred


def _compute_cohort_metrics(
    model: nn.Module,
    data: Any,
    device: torch.device,
    mask_attr: str = "eval_mask",
    allow_empty: bool = False,
    custom_mask: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """
    Computes full evaluation metrics for a masked cohort (e.g. eval_mask, transition_eval_mask,
    or custom_mask such as static_eval_mask).
    If the mask contains 0 True values:
      - allow_empty=False: raises ValueError (no silent fallback to all nodes).
      - allow_empty=True:  returns an explicit EMPTY_COHORT diagnostic dict (no fallback to all nodes).
    """
    mask = custom_mask if custom_mask is not None else (getattr(data, mask_attr, None) if mask_attr else None)
    if mask is not None:
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.numel() != int(data.num_nodes):
            raise ValueError(f"Invalid mask '{mask_attr}' on Data object.")
        if int(mask.sum().item()) == 0:
            if not allow_empty:
                raise ValueError(
                    f"Empty evaluation cohort for '{mask_attr}': 0/{data.num_nodes} nodes selected. "
                    f"Refusing to fall back to unmasked full-graph evaluation."
                )
            return {
                "status": "EMPTY_COHORT",
                "mask_attr": mask_attr,
                "evaluated_nodes": 0,
                "total_graph_nodes": int(data.num_nodes),
                "loss": None,
                "accuracy": None,
                "f1_score": None,
                "f1_weighted": None,
                "active_macro_f1": None,
                "precision": None,
                "recall": None,
                "mule_roc_auc": None,
                "mule_pr_auc": None,
                "confusion_matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                "per_class": {},
            }

    loss, acc, y_true, y_pred, y_proba_mule = _evaluate_with_proba(
        model, data, device, mask_attr=mask_attr, custom_mask=custom_mask
    )
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    macro_prec, macro_rec, _, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_per, rec_per, f1_per, sup_per = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()

    active_class_f1s = [float(f1_per[i]) for i in range(len(sup_per)) if int(sup_per[i]) > 0]
    active_macro_f1 = float(np.mean(active_class_f1s)) if active_class_f1s else 0.0

    y_bin_mule = [1 if int(y) == LABEL_MULE else 0 for y in y_true]
    pos_cnt = sum(y_bin_mule)
    mule_roc_auc: Optional[float] = None
    mule_pr_auc: Optional[float] = None
    if 0 < pos_cnt < len(y_bin_mule):
        try:
            mule_roc_auc = round(float(roc_auc_score(y_bin_mule, y_proba_mule)), 4)
            mule_pr_auc = round(float(average_precision_score(y_bin_mule, y_proba_mule)), 4)
        except Exception:
            pass

    per_class: Dict[str, Any] = {}
    for i, class_name in enumerate(["NORMAL", "SUSPICIOUS", "MULE"]):
        per_class[class_name] = {
            "precision": round(float(prec_per[i]), 4) if len(prec_per) > i else 0.0,
            "recall": round(float(rec_per[i]), 4) if len(rec_per) > i else 0.0,
            "f1_score": round(float(f1_per[i]), 4) if len(f1_per) > i else 0.0,
            "support": int(sup_per[i]) if len(sup_per) > i else 0,
        }

    return {
        "status": "OK",
        "mask_attr": mask_attr,
        "evaluated_nodes": len(y_true),
        "total_graph_nodes": int(data.num_nodes),
        "loss": round(float(loss), 5),
        "accuracy": round(float(acc), 4),
        "f1_score": round(float(macro_f1), 4),
        "f1_weighted": round(float(weighted_f1), 4),
        "active_macro_f1": round(float(active_macro_f1), 4),
        "precision": round(float(macro_prec), 4),
        "recall": round(float(macro_rec), 4),
        "mule_roc_auc": mule_roc_auc,
        "mule_pr_auc": mule_pr_auc,
        "confusion_matrix": cm,
        "per_class": per_class,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def train_gnn(
    graph=None,
    model_type: str = "EDGE_GATV2",
    epochs: int = GNN_HYPERPARAMS["epochs"],
    patience: int = GNN_HYPERPARAMS["early_stop_patience"],
    lr: float = GNN_HYPERPARAMS["learning_rate"],
    weight_decay: float = GNN_HYPERPARAMS["weight_decay"],
    verbose: bool = True,
    save_model_path: Optional[str] = MODEL_PATH_V2,
    save_metadata_path: Optional[str] = METADATA_PATH_V2,
    save_scaler_path: Optional[str] = SCALER_PATH_V2,
    model_version: str = GNN_MODEL_VERSION_V2,
    hydrate_risk: bool = True,
    smoothing_power: float = 0.5,
    seed: int = 42,
    ablation_config: Optional[Dict[str, Any]] = None,
    precomputed_dataset: Optional[Dict[str, Any]] = None,
    custom_model: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """
    Full GNN training pipeline (Stage C-2 / Stage C-4B V2).

    1. Seeds all RNGs for deterministic reproducibility.
    2. Builds (or clones precomputed) rolling temporal dataset with training-only
       normalization parameters and feature-preserving subgraph slices, applying
       optional ablation_config consistently across train, val, test, and aug_data.
    3. Fits smoothed class weights dynamically on active training cohort (train_data.eval_mask).
    4. Trains EdgeGATv2MuleDetectorV2 with edge_attr (and post-LayerNorm ablation hooks if
       ablation_config is specified), computing supervised loss strictly on eval_mask nodes.
    5. Evaluates on validation + test eval_mask, static_eval_mask, and transition_eval_mask cohorts.
    6. Saves model checkpoint, scaler, and metadata to specified paths.
    """
    _set_reproducible_seed(seed)
    device = torch.device("cpu")

    if verbose:
        print("=" * 68)
        print("  GNN Mule Detector — Training Pipeline (V2 Edge-Aware)")
        print(f"  Model: {model_type} | Version: {model_version} | Seed: {seed} | Device: {device}")
        if ablation_config:
            print(f"  Ablation: {ablation_config.get('id')} — {ablation_config.get('name')}")
        print("=" * 68)

    # ── Step 1: Build or Clone Dataset ───────────────────────────────────────
    t0 = time.time()
    if precomputed_dataset is not None:
        raw_dataset = precomputed_dataset
    else:
        raw_dataset = build_dataset(
            graph=graph,
            save_scaler_path=save_scaler_path,
            hydrate_risk=hydrate_risk,
            seed=seed,
        )

    if raw_dataset["train_data"] is None:
        print("[ERROR] Training data unavailable — run the simulator first to generate transactions.")
        return {"error": "Insufficient training data. Run simulator first."}

    dataset = apply_ablation_to_dataset(raw_dataset, ablation_config)

    train_data = dataset["train_data"]
    val_data = dataset["val_data"] or train_data
    test_data = dataset["test_data"] or train_data
    aug_data = dataset["aug_data"]
    norm_params = dataset.get("norm_params", {})

    # Verify frozen training-fitted normalization across all splits and subgraphs
    for split_name, d_obj in [("train", train_data), ("val", val_data), ("test", test_data)]:
        if getattr(d_obj, "norm_mode", None) != "training_fitted":
            raise RuntimeError(f"Split '{split_name}' did not use training_fitted normalization.")
        if getattr(d_obj, "norm_params_used", None) != norm_params:
            raise RuntimeError(f"Split '{split_name}' norm_params_used mismatch with training norm_params.")

    for idx_aug, d_aug in enumerate(aug_data):
        if d_aug is not None and getattr(d_aug, "norm_mode", None) != "training_fitted":
            raise RuntimeError(f"Augmented subgraph {idx_aug} did not use training_fitted normalization.")

    # Validate evaluation masks up front (refuse silent fallback on empty masks)
    train_eval_mask = _resolve_eval_mask(train_data, "eval_mask")
    val_eval_mask = _resolve_eval_mask(val_data, "eval_mask")
    test_eval_mask = _resolve_eval_mask(test_data, "eval_mask")

    train_eval_cnt = int(train_eval_mask.sum().item()) if train_eval_mask is not None else int(train_data.num_nodes)
    val_eval_cnt = int(val_eval_mask.sum().item()) if val_eval_mask is not None else int(val_data.num_nodes)
    test_eval_cnt = int(test_eval_mask.sum().item()) if test_eval_mask is not None else int(test_data.num_nodes)

    if verbose:
        print(
            f"[Dataset] Feature Graph Nodes — Train: {train_data.num_nodes} (eval_mask={train_eval_cnt}) | "
            f"Val: {val_data.num_nodes} (eval_mask={val_eval_cnt}) | "
            f"Test: {test_data.num_nodes} (eval_mask={test_eval_cnt})"
        )
        print(f"[Dataset] Augmented subgraphs: {len(aug_data)}")
        print(f"[Dataset] Label distribution: {dataset['label_dist']}")

    # ── Step 2: Build Model & Smoothed Class Weights on Active Training Cohort ─
    _set_reproducible_seed(seed)
    model = (custom_model if custom_model is not None else build_model(model_type)).to(device)
    ablation_hook_handles = _install_ablation_hooks(model, ablation_config)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if verbose:
        print(f"[Model] {model_type} ({model.__class__.__name__}) | Parameters: {total_params:,}")

    active_train_labels = (
        train_data.y[train_eval_mask] if train_eval_mask is not None else train_data.y
    )
    class_weights = _compute_class_weights(
        active_train_labels,
        num_classes=NUM_CLASSES,
        smoothing_power=smoothing_power,
    )
    if verbose:
        print(
            f"[Model] Smoothed class weights (power={smoothing_power}): "
            f"NORMAL={class_weights[0]:.4f}, SUSPICIOUS={class_weights[1]:.4f}, MULE={class_weights[2]:.4f}"
        )

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = StepLR(
        optimizer,
        step_size=GNN_HYPERPARAMS["scheduler_step"],
        gamma=GNN_HYPERPARAMS["scheduler_gamma"],
    )

    # ── Step 3: Training Loop ────────────────────────────────────────────────
    best_val_loss = float("inf")
    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    patience_count = 0

    train_losses: List[float] = []
    val_losses: List[float] = []
    val_f1s: List[float] = []

    x_train = train_data.x.to(device)
    ei_train = train_data.edge_index.to(device)
    ea_train = train_data.edge_attr.to(device) if getattr(train_data, "edge_attr", None) is not None else None
    y_train = train_data.y.to(device)
    train_eval_mask_dev = train_eval_mask.to(device) if train_eval_mask is not None else None

    valid_aug_subgraphs = [d for d in aug_data if d is not None]

    if verbose:
        print(f"\n{'Epoch':>6}  {'Train Loss':>11}  {'Val Loss':>9}  {'Val Acc':>8}  {'Val F1':>8}  {'LR':>10}")
        print("-" * 65)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        # Full-graph message passing; supervised loss strictly on train_eval_mask
        logits = _forward_model(model, x_train, ei_train, edge_attr=ea_train)
        if train_eval_mask_dev is not None:
            loss = criterion(logits[train_eval_mask_dev], y_train[train_eval_mask_dev])
        else:
            loss = criterion(logits, y_train)

        # Feature-preserving subgraph loss strictly on each subgraph's inherited eval_mask
        if valid_aug_subgraphs:
            aug_sample = valid_aug_subgraphs[:8]
            aug_loss, valid_aug_cnt, _ = _compute_augmented_subgraph_loss(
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

        train_losses.append(float(loss.item()))

        # ── Validation (strictly on val_data.eval_mask) ───────────────────
        val_loss, val_acc, vyt, vyp = _evaluate(model, val_data, device, mask_attr="eval_mask")
        val_f1 = float(f1_score(vyt, vyp, average="macro", zero_division=0))
        val_losses.append(val_loss)
        val_f1s.append(val_f1)

        current_lr = optimizer.param_groups[0]["lr"]

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"{epoch:>6}  {loss.item():>11.5f}  {val_loss:>9.5f}  {val_acc:>8.4f}  {val_f1:>8.4f}  {current_lr:>10.6f}")

        if val_f1 > best_val_f1 or (val_f1 == best_val_f1 and val_loss < best_val_loss):
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                if verbose:
                    print(f"\n  [Early Stop] Epoch {epoch}: no improvement for {patience} epochs.")
                break

    if verbose:
        print("-" * 65)
        print(f"  Best Epoch:    {best_epoch}")
        print(f"  Best Val F1:   {best_val_f1:.4f}")
        print(f"  Best Val Loss: {best_val_loss:.5f}")

    # ── Step 4: Restore Best Validation Checkpoint BEFORE Final Evaluation ───
    if best_state is not None:
        model.load_state_dict(best_state)

    train_cohort = _compute_cohort_metrics(model, train_data, device, mask_attr="eval_mask", allow_empty=False)
    val_cohort = _compute_cohort_metrics(model, val_data, device, mask_attr="eval_mask", allow_empty=False)
    test_cohort = _compute_cohort_metrics(model, test_data, device, mask_attr="eval_mask", allow_empty=False)

    if best_state is not None:
        if val_cohort["f1_score"] != round(float(best_val_f1), 4) or val_cohort["loss"] != round(float(best_val_loss), 5):
            raise RuntimeError(
                f"Best-checkpoint restoration mismatch: val_cohort=({val_cohort['f1_score']}, {val_cohort['loss']}) "
                f"vs best_val=({round(float(best_val_f1), 4)}, {round(float(best_val_loss), 5)})."
            )

    train_transition_cohort = _compute_cohort_metrics(
        model, train_data, device, mask_attr="transition_eval_mask", allow_empty=True
    )
    val_transition_cohort = _compute_cohort_metrics(
        model, val_data, device, mask_attr="transition_eval_mask", allow_empty=True
    )
    test_transition_cohort = _compute_cohort_metrics(
        model, test_data, device, mask_attr="transition_eval_mask", allow_empty=True
    )

    train_static_mask = (
        train_data.eval_mask & (~train_data.transition_eval_mask)
        if getattr(train_data, "transition_eval_mask", None) is not None and train_eval_mask is not None
        else train_eval_mask
    )
    val_static_mask = (
        val_data.eval_mask & (~val_data.transition_eval_mask)
        if getattr(val_data, "transition_eval_mask", None) is not None and val_eval_mask is not None
        else val_eval_mask
    )
    test_static_mask = (
        test_data.eval_mask & (~test_data.transition_eval_mask)
        if getattr(test_data, "transition_eval_mask", None) is not None and test_eval_mask is not None
        else test_eval_mask
    )

    train_static_cohort = _compute_cohort_metrics(
        model, train_data, device, mask_attr="static_eval_mask", allow_empty=True, custom_mask=train_static_mask
    )
    val_static_cohort = _compute_cohort_metrics(
        model, val_data, device, mask_attr="static_eval_mask", allow_empty=True, custom_mask=val_static_mask
    )
    test_static_cohort = _compute_cohort_metrics(
        model, test_data, device, mask_attr="static_eval_mask", allow_empty=True, custom_mask=test_static_mask
    )

    for h in ablation_hook_handles:
        h.remove()

    y_true_test = test_cohort["y_true"]
    y_pred_test = test_cohort["y_pred"]

    if verbose:
        report = classification_report(
            y_true_test,
            y_pred_test,
            labels=[0, 1, 2],
            target_names=["NORMAL", "SUSPICIOUS", "MULE"],
            zero_division=0,
        )
        print("\n  [Test Set Classification Report (eval_mask)]")
        print(report)

    elapsed = time.time() - t0

    # ── Step 5: Save Model to V2 Path ────────────────────────────────────────
    if save_model_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_model_path)), exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state or model.state_dict(),
                "model_type": model_type,
                "node_feature_dim": NODE_FEATURE_DIM,
                "edge_feature_dim": EDGE_FEATURE_DIM,
                "num_classes": NUM_CLASSES,
                "hyperparams": GNN_HYPERPARAMS,
                "version": model_version,
                "norm_params": norm_params,
                "scaler_path": save_scaler_path,
                "class_weights": [round(float(w), 6) for w in class_weights.tolist()],
                "smoothing_power": smoothing_power,
                "seed": seed,
                "best_epoch": int(best_epoch),
                "epochs_completed": len(train_losses),
                "ablation_config": ablation_config,
            },
            save_model_path,
        )
        if verbose:
            print(f"\n  [Saved] Model -> {save_model_path}")

    # ── Step 6: Save Metadata to V2 Path ─────────────────────────────────────
    arch_desc = (
        "EdgeGATv2Conv(edge_dim=10) x 3 + LayerNorm + Residual + Linear x 2"
        if isinstance(model, EdgeGATv2MuleDetectorV2)
        else "GATv2Conv x 3 + Linear x 2"
    )
    metadata = {
        "model_version": model_version,
        "model_type": model_type,
        "architecture": arch_desc,
        "ablation_config": ablation_config,
        "feature_names": NODE_FEATURE_NAMES,
        "node_feature_dim": NODE_FEATURE_DIM,
        "edge_feature_dim": EDGE_FEATURE_DIM,
        "num_classes": NUM_CLASSES,
        "class_names": ["NORMAL", "SUSPICIOUS", "MULE"],
        "training_date": datetime.now().isoformat(),
        "training_time_sec": round(elapsed, 2),
        "best_epoch": int(best_epoch),
        "epochs_completed": len(train_losses),
        "seed": seed,
        "smoothing_power": smoothing_power,
        "class_weights": {
            "NORMAL": round(float(class_weights[0]), 6),
            "SUSPICIOUS": round(float(class_weights[1]), 6),
            "MULE": round(float(class_weights[2]), 6),
        },
        "training_samples": int(train_data.num_nodes),
        "train_eval_mask_samples": train_eval_cnt,
        "val_samples": int(val_data.num_nodes),
        "val_eval_mask_samples": val_eval_cnt,
        "test_samples": int(test_data.num_nodes),
        "test_eval_mask_samples": test_eval_cnt,
        "augmented_subgraphs": len(aug_data),
        "hyperparams": GNN_HYPERPARAMS,
        "norm_params": norm_params,
        "scaler_path": save_scaler_path,
        "label_distribution": dataset["label_dist"],
        "split_diagnostics": dataset.get("split_diagnostics", {}),
        "training_metrics": {
            "initial_train_loss": float(train_losses[0]) if train_losses else 0.0,
            "final_train_loss": float(train_losses[-1]) if train_losses else 0.0,
            "best_epoch": int(best_epoch),
            "best_val_f1": round(float(best_val_f1), 4),
            "best_val_loss": round(float(best_val_loss), 5),
            "eval_mask_accuracy": train_cohort["accuracy"],
            "eval_mask_f1_score": train_cohort["f1_score"],
            "eval_mask_f1_weighted": train_cohort["f1_weighted"],
            "eval_mask_mule_roc_auc": train_cohort["mule_roc_auc"],
            "eval_mask_mule_pr_auc": train_cohort["mule_pr_auc"],
            "eval_mask_confusion_matrix": train_cohort["confusion_matrix"],
            "eval_mask_per_class": train_cohort["per_class"],
            "static_cohort": {
                k: v for k, v in train_static_cohort.items() if k not in {"y_true", "y_pred"}
            },
            "transition_cohort": {
                k: v for k, v in train_transition_cohort.items() if k not in {"y_true", "y_pred"}
            },
        },
        "validation_metrics": {
            "accuracy": val_cohort["accuracy"],
            "f1_score": val_cohort["f1_score"],
            "f1_weighted": val_cohort["f1_weighted"],
            "active_macro_f1": val_cohort["active_macro_f1"],
            "precision": val_cohort["precision"],
            "recall": val_cohort["recall"],
            "mule_roc_auc": val_cohort["mule_roc_auc"],
            "mule_pr_auc": val_cohort["mule_pr_auc"],
            "evaluated_nodes": val_cohort["evaluated_nodes"],
            "confusion_matrix": val_cohort["confusion_matrix"],
            "per_class": val_cohort["per_class"],
            "static_cohort": {
                k: v for k, v in val_static_cohort.items() if k not in {"y_true", "y_pred"}
            },
            "transition_cohort": {
                k: v for k, v in val_transition_cohort.items() if k not in {"y_true", "y_pred"}
            },
        },
        "test_metrics": {
            "accuracy": test_cohort["accuracy"],
            "f1_score": test_cohort["f1_score"],
            "f1_weighted": test_cohort["f1_weighted"],
            "active_macro_f1": test_cohort["active_macro_f1"],
            "precision": test_cohort["precision"],
            "recall": test_cohort["recall"],
            "mule_roc_auc": test_cohort["mule_roc_auc"],
            "mule_pr_auc": test_cohort["mule_pr_auc"],
            "evaluated_nodes": test_cohort["evaluated_nodes"],
            "confusion_matrix": test_cohort["confusion_matrix"],
            "per_class": test_cohort["per_class"],
            "static_cohort": {
                k: v for k, v in test_static_cohort.items() if k not in {"y_true", "y_pred"}
            },
            "transition_cohort": {
                k: v for k, v in test_transition_cohort.items() if k not in {"y_true", "y_pred"}
            },
        },
        "status": "TRAINED",
    }

    if save_metadata_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_metadata_path)), exist_ok=True)
        with open(save_metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        if verbose:
            print(f"  [Saved] Metadata -> {save_metadata_path}")
            print("=" * 68)

    return metadata


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    result = train_gnn(verbose=True)
    if "error" not in result:
        print("\nTraining complete!")
        print(f"  Test Accuracy:  {result['test_metrics']['accuracy']:.1%}")
        print(f"  Test F1 (macro): {result['test_metrics']['f1_score']:.4f}")
        print(f"  MULE F1:        {result['test_metrics']['per_class']['MULE']['f1_score']:.4f}")
