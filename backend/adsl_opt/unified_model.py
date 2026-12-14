"""
ADSLUnifiedModel: Combines ADSL OPT (BiDirGatedEdgeGATv2) and EdgeGAE (Normal-Only
Unsupervised Novelty Detector) into a single PyTorch nn.Module and checkpoint.

Design
------
  - Branch 1 (`supervised_head`): BiDirGatedEdgeGATv2 (ADSL OPT) trained on known
    mule topologies -> sharp known-fraud probability & ego/relational gate diagnostics.
  - Branch 2 (`novelty_head`): _EdgeGAENet (2-layer edge-aware GATv2Conv autoencoder)
    trained STRICTLY on normal-only traffic and frozen -> catches unseen topologies
    via node + incident-edge + link reconstruction error.
  - Single forward pass takes `(x, edge_index, edge_attr)` once and outputs both
    supervised logits/gate and novelty reconstruction errors for calibrated fusion.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gnn_detection.config import EDGE_FEATURE_DIM, NODE_FEATURE_DIM
from novelty.models import _EdgeGAENet

from .model_opt import BiDirGatedEdgeGATv2


class ADSLUnifiedModel(nn.Module):
    """Single-checkpoint dual-branch model: ADSL OPT (Supervised) + EdgeGAE (Novelty)."""

    def __init__(
        self,
        node_feature_dim: int = NODE_FEATURE_DIM,
        edge_feature_dim: int = EDGE_FEATURE_DIM,
        sup_hidden_dim: int = 64,
        sup_edge_emb_dim: int = 16,
        sup_num_classes: int = 2,
        nov_hidden_dim: int = 32,
        nov_latent_dim: int = 16,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.node_feature_dim = int(node_feature_dim)
        self.edge_feature_dim = int(edge_feature_dim)
        self.sup_num_classes = int(sup_num_classes)

        self.supervised_head = BiDirGatedEdgeGATv2(
            node_feature_dim=self.node_feature_dim,
            edge_feature_dim=self.edge_feature_dim,
            hidden_dim=sup_hidden_dim,
            edge_emb_dim=sup_edge_emb_dim,
            dropout=dropout,
            num_classes=sup_num_classes,
        )
        self.novelty_head = _EdgeGAENet(
            in_dim=self.node_feature_dim,
            edge_dim=self.edge_feature_dim,
            hidden_dim=nov_hidden_dim,
            latent_dim=nov_latent_dim,
            dropout=0.20,
        )

    def freeze_novelty_branch(self) -> None:
        """Freezes the normal-only novelty branch so supervised training never corrupts it."""
        for p in self.novelty_head.parameters():
            p.requires_grad = False
        self.novelty_head.eval()

    def forward_unified(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Single-pass inference returning both branches' outputs:
          - sup_logits:        [N, C]
          - sup_probs:         [N, C]
          - sup_mule_prob:     [N]
          - sup_gate_mean:     [N] (mean sigmoid ego-vs-relational gate)
          - nov_feat_sq_err:   [N, F_node] (per-feature squared reconstruction error)
          - nov_node_err:      [N]
          - nov_inc_edge_err:  [N]
          - nov_embeddings:    [N, latent_dim]
        """
        num_nodes = int(x.size(0))
        if edge_attr is None:
            ea = torch.zeros((int(edge_index.size(1)), self.edge_feature_dim), dtype=x.dtype, device=x.device)
        else:
            ea = edge_attr

        # Branch 1: Supervised ADSL OPT (BiDirGatedEdgeGATv2)
        sup_logits, gate = self.supervised_head.forward_with_diagnostics(x, edge_index, edge_attr=ea)
        sup_probs = F.softmax(sup_logits, dim=-1)
        sup_mule_prob = sup_probs[:, -1]
        sup_gate_mean = gate.mean(dim=-1)

        # Branch 2: Unsupervised EdgeGAE (Normal-only reconstruction)
        z = self.novelty_head.encode(x, edge_index, ea)
        x_hat = self.novelty_head.decode_nodes(z)
        feat_sq_err = (x_hat - x) ** 2
        node_err = feat_sq_err.mean(dim=-1)

        inc_edge_err = torch.zeros(num_nodes, dtype=x.dtype, device=x.device)
        if edge_index.size(1) > 0:
            e_hat, pos_logits = self.novelty_head.decode_edges(z, edge_index)
            edge_attr_err = ((e_hat - ea) ** 2).mean(dim=-1)
            link_err = 1.0 - torch.sigmoid(pos_logits)
            edge_total = edge_attr_err + link_err

            inc_sum = torch.zeros(num_nodes, dtype=x.dtype, device=x.device)
            inc_cnt = torch.zeros(num_nodes, dtype=x.dtype, device=x.device)
            ones = torch.ones_like(edge_total)
            src, dst = edge_index[0], edge_index[1]
            inc_sum.index_add_(0, src, edge_total)
            inc_cnt.index_add_(0, src, ones)
            inc_sum.index_add_(0, dst, edge_total)
            inc_cnt.index_add_(0, dst, ones)
            inc_edge_err = torch.where(inc_cnt > 0, inc_sum / inc_cnt.clamp_min(1.0), inc_edge_err)

        return {
            "sup_logits": sup_logits,
            "sup_probs": sup_probs,
            "sup_mule_prob": sup_mule_prob,
            "sup_gate_mean": sup_gate_mean,
            "nov_feat_sq_err": feat_sq_err,
            "nov_node_err": node_err,
            "nov_inc_edge_err": inc_edge_err,
            "nov_embeddings": z,
        }

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.forward_unified(x, edge_index, edge_attr=edge_attr)
        return out["sup_logits"], out["nov_node_err"] + out["nov_inc_edge_err"]
