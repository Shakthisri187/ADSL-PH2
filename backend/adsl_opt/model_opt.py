"""
ADSL OPT Architecture: BiDirGatedEdgeGATv2 (Bidirectional Edge-Aware Gated GATv2).

Addresses the core limitations identified in Original ADSL and V2/V3:
  1. Bidirectional Edge-Aware Message Passing: Every layer runs both incoming
     (src -> dst) and outgoing (dst -> src) GATv2Conv with 16D encoded edge
     attributes, allowing intermediary mule accounts to jointly see incoming
     fan-in/smurfing flows AND outgoing rapid-forwarding/splitting flows.
  2. Directional Edge-Pooling Ego Stream: Pools incoming and outgoing encoded
     edge representations directly onto each node alongside its 22 node features,
     preserving sharp ego + incident-edge signatures without neighbor smoothing.
  3. Learnable Self-Loop Tokens & Multi-Scale Jumping Knowledge: Prevents
     fixed-zero self-loop mismatches and aggregates 1-, 2-, and 3-hop motifs.
  4. Adaptive Sigmoid Gate: Dynamically balances ego+incident-edge features
     against multi-hop bidirectional relational context.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric.utils import remove_self_loops

from gnn_detection.config import EDGE_FEATURE_DIM, GNN_HYPERPARAMS, NODE_FEATURE_DIM, NUM_CLASSES


class BiDirGatedEdgeGATv2(nn.Module):
    """Bidirectional Gated Edge-Aware GATv2 for recall-oriented money mule detection."""

    def __init__(
        self,
        node_feature_dim: int = NODE_FEATURE_DIM,
        edge_feature_dim: int = EDGE_FEATURE_DIM,
        hidden_dim: int = GNN_HYPERPARAMS["hidden_dim"],
        edge_emb_dim: int = 16,
        dropout: float = 0.30,
        num_classes: int = NUM_CLASSES,
        use_bidirectional: bool = True,
        use_edge_pooling: bool = True,
    ):
        super().__init__()
        self.node_feature_dim = int(node_feature_dim)
        self.edge_feature_dim = int(edge_feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.edge_emb_dim = int(edge_emb_dim)
        self.dropout_rate = float(dropout)
        self.num_classes = int(num_classes)
        self.use_bidirectional = bool(use_bidirectional)
        self.use_edge_pooling = bool(use_edge_pooling)

        # ── Input & Edge Encoders ────────────────────────────────────────────
        self.input_norm = nn.LayerNorm(self.node_feature_dim)
        self.edge_norm = nn.LayerNorm(self.edge_feature_dim)
        self.edge_proj = nn.Linear(self.edge_feature_dim, self.edge_emb_dim)
        self.self_loop_in = nn.Parameter(torch.zeros(1, self.edge_emb_dim))
        self.self_loop_out = nn.Parameter(torch.zeros(1, self.edge_emb_dim))

        # ── Stream A: Ego + Directional Edge-Pooling MLP ─────────────────────
        ego_in_dim = self.node_feature_dim + (2 * self.edge_emb_dim if self.use_edge_pooling else 0)
        self.ego_fc1 = nn.Linear(ego_in_dim, self.hidden_dim)
        self.ego_norm1 = nn.LayerNorm(self.hidden_dim)
        self.ego_fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.ego_norm2 = nn.LayerNorm(self.hidden_dim)

        # ── Stream B: Bidirectional 3-Layer Edge-Aware GATv2 + JK ────────────
        # Layer 1: 22 -> 32 * 2 = 64 per direction
        dim_l1 = 64
        self.conv_in1 = GATv2Conv(
            self.node_feature_dim, 32, heads=2, concat=True,
            dropout=self.dropout_rate, add_self_loops=False, edge_dim=self.edge_emb_dim,
        )
        if self.use_bidirectional:
            self.conv_out1 = GATv2Conv(
                self.node_feature_dim, 32, heads=2, concat=True,
                dropout=self.dropout_rate, add_self_loops=False, edge_dim=self.edge_emb_dim,
            )
            self.dir_proj1 = nn.Linear(dim_l1 * 2, dim_l1)
        self.res1 = nn.Linear(self.node_feature_dim, dim_l1)
        self.norm1 = nn.LayerNorm(dim_l1)

        # Layer 2: 64 -> 32 * 2 = 64 per direction
        dim_l2 = 64
        self.conv_in2 = GATv2Conv(
            dim_l1, 32, heads=2, concat=True,
            dropout=self.dropout_rate, add_self_loops=False, edge_dim=self.edge_emb_dim,
        )
        if self.use_bidirectional:
            self.conv_out2 = GATv2Conv(
                dim_l1, 32, heads=2, concat=True,
                dropout=self.dropout_rate, add_self_loops=False, edge_dim=self.edge_emb_dim,
            )
            self.dir_proj2 = nn.Linear(dim_l2 * 2, dim_l2)
        self.res2 = nn.Linear(dim_l1, dim_l2)
        self.norm2 = nn.LayerNorm(dim_l2)

        # Layer 3: 64 -> 64 (1 head)
        dim_l3 = self.hidden_dim
        self.conv_in3 = GATv2Conv(
            dim_l2, dim_l3, heads=1, concat=False,
            dropout=self.dropout_rate, add_self_loops=False, edge_dim=self.edge_emb_dim,
        )
        if self.use_bidirectional:
            self.conv_out3 = GATv2Conv(
                dim_l2, dim_l3, heads=1, concat=False,
                dropout=self.dropout_rate, add_self_loops=False, edge_dim=self.edge_emb_dim,
            )
            self.dir_proj3 = nn.Linear(dim_l3 * 2, dim_l3)
        self.res3 = nn.Linear(dim_l2, dim_l3)
        self.norm3 = nn.LayerNorm(dim_l3)

        # Jumping Knowledge
        self.jk_proj = nn.Linear(dim_l1 + dim_l2 + dim_l3, self.hidden_dim)
        self.jk_norm = nn.LayerNorm(self.hidden_dim)

        # ── Adaptive Sigmoid Gate & Classifier Head ──────────────────────────
        self.gate_proj = nn.Linear(self.hidden_dim * 2, self.hidden_dim)
        self.head_norm = nn.LayerNorm(self.hidden_dim)
        self.fc1 = nn.Linear(self.hidden_dim, 32)
        self.fc2 = nn.Linear(32, self.num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear) and "conv_" not in name:
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def _directional_edge_pool(
        self,
        num_nodes: int,
        ei_real: torch.Tensor,
        e_real: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        in_pool = torch.zeros((num_nodes, self.edge_emb_dim), dtype=dtype, device=device)
        out_pool = torch.zeros((num_nodes, self.edge_emb_dim), dtype=dtype, device=device)
        if ei_real.size(1) == 0:
            return in_pool, out_pool

        src, dst = ei_real[0], ei_real[1]
        in_cnt = torch.zeros((num_nodes, 1), dtype=dtype, device=device)
        out_cnt = torch.zeros((num_nodes, 1), dtype=dtype, device=device)
        ones = torch.ones((ei_real.size(1), 1), dtype=dtype, device=device)

        in_pool.index_add_(0, dst, e_real)
        in_cnt.index_add_(0, dst, ones)
        in_pool = in_pool / in_cnt.clamp_min(1.0)

        out_pool.index_add_(0, src, e_real)
        out_cnt.index_add_(0, src, ones)
        out_pool = out_pool / out_cnt.clamp_min(1.0)
        return in_pool, out_pool

    def _prepare_directional_edges(
        self,
        num_nodes: int,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        num_edges = int(edge_index.size(1))
        if edge_attr is None:
            raw_edge = torch.zeros((num_edges, self.edge_feature_dim), dtype=dtype, device=device)
        else:
            raw_edge = edge_attr.to(device=device, dtype=dtype)

        ei_real, ea_real = remove_self_loops(edge_index.to(device=device), raw_edge)
        if ei_real.size(1) > 0:
            e_real = F.elu(self.edge_proj(self.edge_norm(ea_real)))
        else:
            e_real = torch.zeros((0, self.edge_emb_dim), dtype=dtype, device=device)

        loop_idx = torch.arange(num_nodes, dtype=torch.long, device=device)
        sl_idx = torch.stack([loop_idx, loop_idx], dim=0)

        ei_in = torch.cat([ei_real, sl_idx], dim=1)
        ea_in = torch.cat([e_real, self.self_loop_in.to(device=device, dtype=dtype).expand(num_nodes, -1)], dim=0)

        ei_rev_real = ei_real.flip(0)
        ei_out = torch.cat([ei_rev_real, sl_idx], dim=1)
        ea_out = torch.cat([e_real, self.self_loop_out.to(device=device, dtype=dtype).expand(num_nodes, -1)], dim=0)

        return ei_real, e_real, ei_in, ea_in, ei_out, ea_out

    def forward_with_diagnostics(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_nodes = int(x.size(0))
        x_norm = self.input_norm(x)
        ei_real, e_real, ei_in, ea_in, ei_out, ea_out = self._prepare_directional_edges(
            num_nodes, edge_index, edge_attr, x.dtype, x.device
        )

        # Stream A: Ego + Directional Edge Pooling
        if self.use_edge_pooling:
            in_pool, out_pool = self._directional_edge_pool(num_nodes, ei_real, e_real, x.dtype, x.device)
            ego_in = torch.cat([x_norm, in_pool, out_pool], dim=-1)
        else:
            ego_in = x_norm
        h_e1 = self.ego_norm1(self.ego_fc1(ego_in))
        h_e1_act = F.dropout(F.elu(h_e1), p=self.dropout_rate, training=self.training)
        h_ego = F.elu(self.ego_norm2(self.ego_fc2(h_e1_act) + h_e1))

        # Stream B: Bidirectional 3-Layer Edge-Aware GATv2
        m1_in = self.conv_in1(x_norm, ei_in, edge_attr=ea_in)
        if self.use_bidirectional:
            m1_out = self.conv_out1(x_norm, ei_out, edge_attr=ea_out)
            m1 = self.dir_proj1(torch.cat([m1_in, m1_out], dim=-1))
        else:
            m1 = m1_in
        h1 = F.dropout(F.elu(self.norm1(m1 + self.res1(x_norm))), p=self.dropout_rate, training=self.training)

        m2_in = self.conv_in2(h1, ei_in, edge_attr=ea_in)
        if self.use_bidirectional:
            m2_out = self.conv_out2(h1, ei_out, edge_attr=ea_out)
            m2 = self.dir_proj2(torch.cat([m2_in, m2_out], dim=-1))
        else:
            m2 = m2_in
        h2 = F.dropout(F.elu(self.norm2(m2 + self.res2(h1))), p=self.dropout_rate, training=self.training)

        m3_in = self.conv_in3(h2, ei_in, edge_attr=ea_in)
        if self.use_bidirectional:
            m3_out = self.conv_out3(h2, ei_out, edge_attr=ea_out)
            m3 = self.dir_proj3(torch.cat([m3_in, m3_out], dim=-1))
        else:
            m3 = m3_in
        h3 = F.elu(self.norm3(m3 + self.res3(h2)))

        h_rel = F.elu(self.jk_norm(self.jk_proj(torch.cat([h1, h2, h3], dim=-1))))

        # Gated Fusion & Classifier
        g = torch.sigmoid(self.gate_proj(torch.cat([h_ego, h_rel], dim=-1)))
        h_fused = g * h_ego + (1.0 - g) * h_rel

        out = F.dropout(F.elu(self.fc1(self.head_norm(h_fused))), p=self.dropout_rate * 0.5, training=self.training)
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
