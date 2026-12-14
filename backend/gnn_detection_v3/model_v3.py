"""
ADSL V3-E1 Architecture: GatedEdgeGATv2V3.

Combines:
  - Stream A: Ego-Feature Preservation MLP (preserves un-diluted node features).
  - Stream B: 3-Layer Edge-Aware GATv2 + Jumping-Knowledge (JK) projection
    with explicit single self-loop per node and a learnable 10D self-loop token.
  - Adaptive Sigmoid Gate: h_fused = g * h_ego + (1 - g) * h_rel.
  - 3-Class Classifier Head: NORMAL (0), SUSPICIOUS (1), MULE (2).
"""

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric.utils import remove_self_loops

from .config_v3 import EDGE_FEATURE_DIM, GNN_HYPERPARAMS, NODE_FEATURE_DIM, NUM_CLASSES


class GatedEdgeGATv2V3(nn.Module):
    """
    Dual-stream Gated Edge-Aware GATv2 for node-level money mule classification.
    Exact parameter count with default dimensions (22 node, 10 edge, 64 hidden): 82,875.
    """

    def __init__(
        self,
        node_feature_dim: int = NODE_FEATURE_DIM,
        edge_feature_dim: int = EDGE_FEATURE_DIM,
        hidden_dim: int = GNN_HYPERPARAMS["hidden_dim"],
        dropout: float = GNN_HYPERPARAMS["dropout"],
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self.node_feature_dim = int(node_feature_dim)
        self.edge_feature_dim = int(edge_feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout_rate = float(dropout)
        self.num_classes = int(num_classes)

        # ── Input & Edge Encoders ────────────────────────────────────────────
        self.input_norm = nn.LayerNorm(self.node_feature_dim)
        self.edge_norm = nn.LayerNorm(self.edge_feature_dim)
        self.edge_proj = nn.Linear(self.edge_feature_dim, self.edge_feature_dim)
        self.self_loop_emb = nn.Parameter(torch.zeros(1, self.edge_feature_dim))

        # ── Stream A: Ego-Feature Preservation MLP ───────────────────────────
        self.ego_fc1 = nn.Linear(self.node_feature_dim, self.hidden_dim)
        self.ego_norm1 = nn.LayerNorm(self.hidden_dim)
        self.ego_fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.ego_norm2 = nn.LayerNorm(self.hidden_dim)

        # ── Stream B: 3-Layer Edge-Aware GATv2 (add_self_loops=False) ────────
        # Layer 1: 22 -> 32 * 4 = 128
        dim_l1 = 32 * 4
        self.conv1 = GATv2Conv(
            in_channels=self.node_feature_dim,
            out_channels=32,
            heads=4,
            concat=True,
            dropout=self.dropout_rate,
            add_self_loops=False,
            edge_dim=self.edge_feature_dim,
        )
        self.res1 = nn.Linear(self.node_feature_dim, dim_l1)
        self.norm1 = nn.LayerNorm(dim_l1)

        # Layer 2: 128 -> 32 * 2 = 64
        dim_l2 = 32 * 2
        self.conv2 = GATv2Conv(
            in_channels=dim_l1,
            out_channels=32,
            heads=2,
            concat=True,
            dropout=self.dropout_rate,
            add_self_loops=False,
            edge_dim=self.edge_feature_dim,
        )
        self.res2 = nn.Linear(dim_l1, dim_l2)
        self.norm2 = nn.LayerNorm(dim_l2)

        # Layer 3: 64 -> 64 (1 head)
        dim_l3 = self.hidden_dim
        self.conv3 = GATv2Conv(
            in_channels=dim_l2,
            out_channels=dim_l3,
            heads=1,
            concat=False,
            dropout=self.dropout_rate,
            add_self_loops=False,
            edge_dim=self.edge_feature_dim,
        )
        self.res3 = nn.Linear(dim_l2, dim_l3)
        self.norm3 = nn.LayerNorm(dim_l3)

        # ── Jumping-Knowledge Relational Projection ──────────────────────────
        jk_in_dim = dim_l1 + dim_l2 + dim_l3  # 128 + 64 + 64 = 256
        self.jk_proj = nn.Linear(jk_in_dim, self.hidden_dim)
        self.jk_norm = nn.LayerNorm(self.hidden_dim)

        # ── Adaptive Sigmoid Gate ────────────────────────────────────────────
        self.gate_proj = nn.Linear(self.hidden_dim * 2, self.hidden_dim)

        # ── 3-Class Classifier Head ──────────────────────────────────────────
        self.head_norm = nn.LayerNorm(self.hidden_dim)
        self.fc1 = nn.Linear(self.hidden_dim, 32)
        self.fc2 = nn.Linear(32, self.num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear) and "conv" not in name:
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def _prepare_graph_with_self_loops(
        self,
        num_nodes: int,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Strips any existing self-loops, encodes real edges, and appends exactly one
        self-loop (i, i) per node paired with self.self_loop_emb, keeping
        edge_index and edge_attr strictly aligned.
        """
        num_edges = int(edge_index.size(1))
        if edge_attr is None:
            raw_edge = torch.zeros(
                (num_edges, self.edge_feature_dim),
                dtype=dtype,
                device=device,
            )
        else:
            if (
                edge_attr.dim() != 2
                or edge_attr.size(0) != num_edges
                or edge_attr.size(1) != self.edge_feature_dim
            ):
                raise ValueError(
                    f"GatedEdgeGATv2V3 expected edge_attr shape ({num_edges}, {self.edge_feature_dim}), "
                    f"got {tuple(edge_attr.shape)}."
                )
            raw_edge = edge_attr.to(device=device, dtype=dtype)

        ei_real, ea_real = remove_self_loops(edge_index.to(device=device), raw_edge)
        if ei_real.size(1) > 0:
            e_n = self.edge_norm(ea_real)
            e_real = F.elu(self.edge_proj(e_n)) + e_n
        else:
            e_real = ea_real

        loop_idx = torch.arange(num_nodes, dtype=torch.long, device=device)
        self_loop_index = torch.stack([loop_idx, loop_idx], dim=0)
        e_loop = self.self_loop_emb.to(device=device, dtype=dtype).expand(num_nodes, self.edge_feature_dim)

        ei_sl = torch.cat([ei_real, self_loop_index], dim=1)
        ea_sl = torch.cat([e_real, e_loop], dim=0)
        return ei_sl, ea_sl

    def forward_with_diagnostics(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning (logits [N, 3], gate [N, 64]).
        """
        if x.dim() != 2 or x.size(1) != self.node_feature_dim:
            raise ValueError(
                f"GatedEdgeGATv2V3 expected x shape (N, {self.node_feature_dim}), got {tuple(x.shape)}."
            )
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError(
                f"GatedEdgeGATv2V3 expected edge_index shape (2, E), got {tuple(edge_index.shape)}."
            )

        num_nodes = int(x.size(0))
        x_norm = self.input_norm(x)
        ei_sl, ea_sl = self._prepare_graph_with_self_loops(
            num_nodes=num_nodes,
            edge_index=edge_index,
            edge_attr=edge_attr,
            dtype=x.dtype,
            device=x.device,
        )

        # ── Stream A: Ego-Feature Preservation MLP ───────────────────────────
        h_e1 = self.ego_norm1(self.ego_fc1(x_norm))
        h_e1_act = F.dropout(F.elu(h_e1), p=self.dropout_rate, training=self.training)
        h_ego = F.elu(self.ego_norm2(self.ego_fc2(h_e1_act) + h_e1))

        # ── Stream B: 3-Layer Edge-Aware GATv2 + JK ──────────────────────────
        h1 = self.norm1(self.conv1(x_norm, ei_sl, edge_attr=ea_sl) + self.res1(x_norm))
        h1 = F.dropout(F.elu(h1), p=self.dropout_rate, training=self.training)

        h2 = self.norm2(self.conv2(h1, ei_sl, edge_attr=ea_sl) + self.res2(h1))
        h2 = F.dropout(F.elu(h2), p=self.dropout_rate, training=self.training)

        h3 = self.norm3(self.conv3(h2, ei_sl, edge_attr=ea_sl) + self.res3(h2))
        h3 = F.elu(h3)

        h_rel = F.elu(self.jk_norm(self.jk_proj(torch.cat([h1, h2, h3], dim=-1))))

        # ── Adaptive Sigmoid Gate Fusion ─────────────────────────────────────
        g = torch.sigmoid(self.gate_proj(torch.cat([h_ego, h_rel], dim=-1)))
        h_fused = g * h_ego + (1.0 - g) * h_rel

        # ── Classifier Head ──────────────────────────────────────────────────
        out = self.fc1(self.head_norm(h_fused))
        out = F.elu(out)
        out = F.dropout(out, p=self.dropout_rate * 0.5, training=self.training)
        logits = self.fc2(out)

        return logits, g

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits, _ = self.forward_with_diagnostics(x, edge_index, edge_attr=edge_attr)
        return logits


def compute_gate_diagnostics(
    gate_tensor: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """
    Computes post-hoc gate statistics without touching labels:
      - Per-node mean gate (averaged across 64 dims): mean, std, pct < 0.25, pct > 0.75
      - Individual gate elements (all N_cohort * 64 elements): mean, std, pct < 0.25, pct > 0.75
    """
    g_sub = gate_tensor[mask] if mask is not None else gate_tensor
    n_nodes = int(g_sub.size(0))
    if n_nodes == 0:
        return {
            "num_nodes": 0,
            "per_node_mean": {"mean": None, "std": None, "pct_below_0_25": None, "pct_above_0_75": None},
            "element_wise": {"mean": None, "std": None, "pct_below_0_25": None, "pct_above_0_75": None},
        }

    node_means = g_sub.mean(dim=-1)
    elems = g_sub.reshape(-1)
    return {
        "num_nodes": n_nodes,
        "per_node_mean": {
            "mean": round(float(node_means.mean().item()), 6),
            "std": round(float(node_means.std(unbiased=False).item()), 6),
            "pct_below_0_25": round(float((node_means < 0.25).float().mean().item() * 100.0), 4),
            "pct_above_0_75": round(float((node_means > 0.75).float().mean().item() * 100.0), 4),
        },
        "element_wise": {
            "mean": round(float(elems.mean().item()), 6),
            "std": round(float(elems.std(unbiased=False).item()), 6),
            "pct_below_0_25": round(float((elems < 0.25).float().mean().item() * 100.0), 4),
            "pct_above_0_75": round(float((elems > 0.75).float().mean().item() * 100.0), 4),
        },
    }
