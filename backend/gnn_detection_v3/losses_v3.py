"""
ADSL V3-E2 Loss Functions & Training-Prior Calibration.

Implements:
  - FocalLossV3 (E2-A, and E2-C when combined with tau > 0)
  - LogitAdjustedLossV3 (E2-B)
  - compute_train_class_priors (strictly from active training eval_mask labels)
  - build_v3_criterion (factory with full audit metadata)
"""

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gnn_detection.trainer import _compute_class_weights


def compute_train_class_priors(
    active_train_labels: torch.Tensor,
    num_classes: int = 3,
) -> torch.Tensor:
    """
    Computes empirical class priors strictly from active training labels
    (train_data.y[train_eval_mask]). Never accesses validation or test labels.
    """
    if active_train_labels.numel() == 0:
        raise ValueError("active_train_labels must be non-empty.")
    counts = torch.bincount(active_train_labels.detach().cpu().long(), minlength=num_classes).float()
    priors = counts / counts.sum().clamp_min(1.0)
    return priors


class FocalLossV3(nn.Module):
    """
    Multi-class Focal Loss with optional training-prior logit adjustment.
    When gamma=0.0, alpha=None, and tau=0.0, reduces identically to F.cross_entropy.
    """

    def __init__(
        self,
        gamma: float = 0.0,
        alpha: Optional[torch.Tensor] = None,
        tau: float = 0.0,
        class_priors: Optional[torch.Tensor] = None,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.eps = float(eps)

        if alpha is not None:
            self.register_buffer("alpha", alpha.detach().clone().float())
        else:
            self.alpha = None

        if class_priors is not None:
            self.register_buffer("class_priors", class_priors.detach().clone().float())
        else:
            self.class_priors = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.tau != 0.0:
            if self.class_priors is None:
                raise ValueError("class_priors must be provided when tau != 0.0.")
            priors = self.class_priors.to(device=logits.device, dtype=logits.dtype).clamp_min(self.eps)
            adj_logits = logits + self.tau * torch.log(priors).unsqueeze(0)
        else:
            adj_logits = logits

        log_probs = F.log_softmax(adj_logits, dim=-1)
        log_p_t = log_probs.gather(1, targets.long().unsqueeze(1)).squeeze(1)

        if self.gamma == 0.0:
            loss = -log_p_t
        else:
            p_t = log_p_t.exp().clamp(min=0.0, max=1.0)
            focal_weight = (1.0 - p_t).clamp_min(0.0) ** self.gamma
            loss = -focal_weight * log_p_t

        if self.alpha is not None:
            alpha_t = self.alpha.to(device=logits.device, dtype=logits.dtype)[targets.long()]
            loss = alpha_t * loss

        return loss.mean()


class LogitAdjustedLossV3(FocalLossV3):
    """
    Training-time Logit-Adjusted Cross-Entropy Loss (Menon et al., ICLR 2021).
    Applies z_tilde = z + tau * log(pi_train) during training loss computation;
    validation and test inference use unadjusted logits z directly.
    """

    def __init__(
        self,
        tau: float = 0.5,
        class_priors: Optional[torch.Tensor] = None,
        eps: float = 1e-8,
    ):
        super().__init__(gamma=0.0, alpha=None, tau=tau, class_priors=class_priors, eps=eps)


def build_v3_criterion(
    loss_config: Optional[Dict[str, Any]],
    active_train_labels: torch.Tensor,
    num_classes: int = 3,
    device: torch.device = torch.device("cpu"),
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Constructs the training criterion strictly from active_train_labels.
    Default (loss_config=None or type='ce_weighted'): exact V2/V3-E1 CrossEntropyLoss(smoothing_power=0.5).
    """
    cfg = dict(loss_config or {"type": "ce_weighted", "smoothing_power": 0.5})
    loss_type = str(cfg.get("type", "ce_weighted")).lower()

    priors = compute_train_class_priors(active_train_labels, num_classes=num_classes)
    priors_list = [round(float(x), 6) for x in priors.tolist()]

    if loss_type == "ce_weighted":
        sp = float(cfg.get("smoothing_power", 0.5))
        cw = _compute_class_weights(active_train_labels, num_classes=num_classes, smoothing_power=sp)
        criterion = nn.CrossEntropyLoss(weight=cw.to(device))
        meta = {
            "type": "ce_weighted",
            "smoothing_power": sp,
            "class_weights": [round(float(x), 6) for x in cw.tolist()],
            "train_priors": priors_list,
        }
        return criterion, meta

    if loss_type == "focal":
        gamma = float(cfg.get("gamma", 1.5))
        sp = cfg.get("smoothing_power", 0.25)
        alpha = None
        alpha_list = None
        if sp is not None and float(sp) > 0.0:
            alpha = _compute_class_weights(active_train_labels, num_classes=num_classes, smoothing_power=float(sp))
            alpha_list = [round(float(x), 6) for x in alpha.tolist()]
        criterion = FocalLossV3(gamma=gamma, alpha=alpha, tau=0.0, class_priors=None).to(device)
        meta = {
            "type": "focal",
            "gamma": gamma,
            "smoothing_power": float(sp) if sp is not None else 0.0,
            "alpha": alpha_list,
            "train_priors": priors_list,
        }
        return criterion, meta

    if loss_type == "logit_adjusted":
        tau = float(cfg.get("tau", 0.5))
        criterion = LogitAdjustedLossV3(tau=tau, class_priors=priors).to(device)
        meta = {
            "type": "logit_adjusted",
            "tau": tau,
            "train_priors": priors_list,
        }
        return criterion, meta

    if loss_type == "focal_logit_adjusted":
        gamma = float(cfg.get("gamma", 1.5))
        tau = float(cfg.get("tau", 0.5))
        sp = cfg.get("smoothing_power", 0.0)
        alpha = None
        alpha_list = None
        if sp is not None and float(sp) > 0.0:
            alpha = _compute_class_weights(active_train_labels, num_classes=num_classes, smoothing_power=float(sp))
            alpha_list = [round(float(x), 6) for x in alpha.tolist()]
        criterion = FocalLossV3(gamma=gamma, alpha=alpha, tau=tau, class_priors=priors).to(device)
        meta = {
            "type": "focal_logit_adjusted",
            "gamma": gamma,
            "tau": tau,
            "smoothing_power": float(sp) if sp is not None else 0.0,
            "alpha": alpha_list,
            "train_priors": priors_list,
        }
        return criterion, meta

    raise ValueError(f"Unsupported V3 loss_config type: {loss_type!r}")
