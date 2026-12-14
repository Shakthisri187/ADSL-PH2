"""
Temporal Graph Model with Per-Account Memory:
- Primary backend: PyTorch Geometric TGNMemory (IdentityMessage + LastAggregator)
  paired with 2-layer edge-aware GATv2Conv layers (reusing EdgeGATv2MuleDetectorV2 style).
- Lightweight fallback backend: GRU per-account memory cell + 2-layer GATv2Conv,
  exposing the exact same prediction interface and outputs.
Outputs:
  - graph_risk in [0.0, 1.0]
  - role classification per node: 'mule' | 'victim' | 'unwitting' | 'normal'
  - anomaly_signal in [0.0, 1.0]
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric.nn.models.tgn import IdentityMessage, LastAggregator, TGNMemory

ROLE_LABELS = ("mule", "victim", "unwitting", "normal")
CHANNEL_IDX = {"UPI": 0, "IMPS": 1, "NEFT": 2, "BANK_TRANSFER": 3, "ATM": 4, "CASH_AGENT": 5}

# Fixed compact slot table for TGNMemory so online runtime never reallocates memory tensors
MAX_MEMORY_SLOTS = 8192
RAW_MSG_DIM = 8
MEMORY_DIM = 32
TIME_DIM = 16
EDGE_FEAT_DIM = 6
NODE_STATIC_DIM = 6


def _slot_for_token(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % MAX_MEMORY_SLOTS


def build_raw_message(amount: int, channel: str, is_cross_bank: bool, is_shadow: bool, ts: datetime) -> torch.Tensor:
    log_amt = math.log1p(max(0, int(amount))) / 15.0
    ch_id = CHANNEL_IDX.get((channel or "UPI").upper(), 0) / 5.0
    hour_sin = math.sin(2.0 * math.pi * (ts.hour + ts.minute / 60.0) / 24.0)
    hour_cos = math.cos(2.0 * math.pi * (ts.hour + ts.minute / 60.0) / 24.0)
    night_flag = 1.0 if (ts.hour >= 22 or ts.hour < 6) else 0.0
    return torch.tensor(
        [
            log_amt,
            ch_id,
            1.0 if is_cross_bank else 0.0,
            1.0 if is_shadow else 0.0,
            hour_sin,
            hour_cos,
            night_flag,
            1.0,
        ],
        dtype=torch.float32,
    )


class TemporalTGNRoleNet(nn.Module):
    """PyG TGNMemory + Edge-Aware 2-layer GATv2Conv producing graph risk and 4-class account role."""

    def __init__(self):
        super().__init__()
        self.model_family = "TGN_MEMORY_GATV2"
        self.memory = TGNMemory(
            num_nodes=MAX_MEMORY_SLOTS,
            raw_msg_dim=RAW_MSG_DIM,
            memory_dim=MEMORY_DIM,
            time_dim=TIME_DIM,
            message_module=IdentityMessage(RAW_MSG_DIM, MEMORY_DIM, TIME_DIM),
            aggregator_module=LastAggregator(),
        )
        in_dim = MEMORY_DIM + NODE_STATIC_DIM
        self.in_norm = nn.LayerNorm(in_dim)
        self.gat1 = GATv2Conv(
            in_channels=in_dim,
            out_channels=32,
            heads=2,
            concat=True,
            edge_dim=EDGE_FEAT_DIM,
            add_self_loops=True,
            fill_value=0.0,
        )
        self.norm1 = nn.LayerNorm(64)
        self.res1 = nn.Linear(in_dim, 64)
        self.gat2 = GATv2Conv(
            in_channels=64,
            out_channels=32,
            heads=1,
            concat=False,
            edge_dim=EDGE_FEAT_DIM,
            add_self_loops=True,
            fill_value=0.0,
        )
        self.norm2 = nn.LayerNorm(32)
        self.edge_risk_head = nn.Sequential(
            nn.Linear(64 + EDGE_FEAT_DIM, 32),
            nn.ELU(),
            nn.Linear(32, 1),
        )
        self.role_head = nn.Sequential(
            nn.Linear(32, 24),
            nn.ELU(),
            nn.Linear(24, len(ROLE_LABELS)),
        )
        self.ssl_link_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward_subgraph(
        self,
        slot_ids: torch.Tensor,
        static_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        src_local_idx: int,
        dst_local_idx: int,
        cand_edge_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mem, _ = self.memory(slot_ids)
        h0 = self.in_norm(torch.cat([mem, static_x], dim=-1))
        h1 = F.elu(self.norm1(self.gat1(h0, edge_index, edge_attr) + self.res1(h0)))
        h2 = F.elu(self.norm2(self.gat2(h1, edge_index, edge_attr)))
        role_logits = self.role_head(h2)
        pair = torch.cat([h2[src_local_idx], h2[dst_local_idx], cand_edge_feat], dim=-1)
        risk_logit = self.edge_risk_head(pair).squeeze(-1)
        return risk_logit, role_logits, h2


class FallbackGRUGATv2RoleNet(nn.Module):
    """Lightweight GRU per-account memory + 2-layer GATv2Conv fallback with identical outputs."""

    def __init__(self):
        super().__init__()
        self.model_family = "GRU_GATV2_FALLBACK"
        self.register_buffer("node_memory", torch.zeros(MAX_MEMORY_SLOTS, MEMORY_DIM))
        self.gru = nn.GRUCell(RAW_MSG_DIM, MEMORY_DIM)
        in_dim = MEMORY_DIM + NODE_STATIC_DIM
        self.in_norm = nn.LayerNorm(in_dim)
        self.gat1 = GATv2Conv(in_dim, 32, heads=2, concat=True, edge_dim=EDGE_FEAT_DIM, add_self_loops=True, fill_value=0.0)
        self.norm1 = nn.LayerNorm(64)
        self.gat2 = GATv2Conv(64, 32, heads=1, concat=False, edge_dim=EDGE_FEAT_DIM, add_self_loops=True, fill_value=0.0)
        self.norm2 = nn.LayerNorm(32)
        self.edge_risk_head = nn.Sequential(nn.Linear(64 + EDGE_FEAT_DIM, 32), nn.ELU(), nn.Linear(32, 1))
        self.role_head = nn.Sequential(nn.Linear(32, 24), nn.ELU(), nn.Linear(24, len(ROLE_LABELS)))

    def update_state(self, src: torch.Tensor, dst: torch.Tensor, raw_msg: torch.Tensor) -> None:
        with torch.no_grad():
            for idx in torch.cat([src, dst]).tolist():
                prev = self.node_memory[idx].unsqueeze(0)
                nxt = self.gru(raw_msg, prev).squeeze(0)
                self.node_memory[idx] = nxt

    def forward_subgraph(
        self,
        slot_ids: torch.Tensor,
        static_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        src_local_idx: int,
        dst_local_idx: int,
        cand_edge_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mem = self.node_memory[slot_ids]
        h0 = self.in_norm(torch.cat([mem, static_x], dim=-1))
        h1 = F.elu(self.norm1(self.gat1(h0, edge_index, edge_attr)))
        h2 = F.elu(self.norm2(self.gat2(h1, edge_index, edge_attr)))
        role_logits = self.role_head(h2)
        pair = torch.cat([h2[src_local_idx], h2[dst_local_idx], cand_edge_feat], dim=-1)
        risk_logit = self.edge_risk_head(pair).squeeze(-1)
        return risk_logit, role_logits, h2


def compute_fast_anomaly_signal(
    *,
    amount: int,
    ego_data: Dict[str, Any],
    sender_degree_out: int,
    sender_degree_in: int,
    receiver_degree_in: int,
    is_cross_bank: bool,
) -> float:
    """
    Fast structural & behavioral anomaly signal in [0.0, 1.0] computed directly on the
    ego-subgraph topology (shadow proximity, cross-bank ratio, fan-in/fan-out concentration, amount log-scale).
    """
    shadow_cnt = int(ego_data.get("shadow_edge_count", 0))
    edge_cnt = max(1, int(ego_data.get("edge_count", 0)))
    xbank_ratio = float(ego_data.get("cross_bank_ratio", 0.0))
    log_amt = min(1.0, math.log1p(max(0, int(amount))) / 14.5)
    shadow_term = 1.0 - math.exp(-0.75 * shadow_cnt)
    fan_ratio = min(1.0, (sender_degree_out + receiver_degree_in) / (sender_degree_in + 6.0))
    density_term = min(1.0, edge_cnt / 40.0)
    raw = (
        0.35 * shadow_term
        + 0.22 * xbank_ratio
        + 0.18 * fan_ratio
        + 0.15 * density_term
        + 0.10 * log_amt
        + (0.05 if is_cross_bank else 0.0)
    )
    return round(float(max(0.0, min(1.0, raw))), 6)


class TemporalGraphEngine:
    """Thread-safe runtime engine serving PyG TGNMemory+GATv2 with GRU+GATv2 fallback."""

    def __init__(self, use_fallback: Optional[bool] = None):
        self._lock = threading.RLock()
        flag_env = os.environ.get("ADSL_TGN_FALLBACK_GRU", "false").strip().lower() in ("1", "true", "yes")
        self.use_fallback = flag_env if use_fallback is None else bool(use_fallback)
        self.tgn_net = TemporalTGNRoleNet()
        self.gru_net = FallbackGRUGATv2RoleNet()
        self.tgn_net.eval()
        self.gru_net.eval()
        self.loaded_checkpoint: Optional[str] = None
        self._try_load()

    def _try_load(self) -> None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "coordinator_v2"))
        tgn_path = os.path.join(base_dir, "tgn_role_model.pt")
        gru_path = os.path.join(base_dir, "gru_gat_fallback.pt")
        if os.path.exists(tgn_path):
            try:
                ckpt = torch.load(tgn_path, map_location="cpu", weights_only=False)
                self.tgn_net.load_state_dict(ckpt["state_dict"], strict=False)
                self.tgn_net.eval()
                self.loaded_checkpoint = tgn_path
            except Exception:
                pass
        if os.path.exists(gru_path):
            try:
                ckpt_g = torch.load(gru_path, map_location="cpu", weights_only=False)
                self.gru_net.load_state_dict(ckpt_g["state_dict"], strict=False)
                self.gru_net.eval()
            except Exception:
                pass

    def reload(self) -> None:
        with self._lock:
            self._try_load()

    def _prepare_subgraph_tensors(
        self,
        *,
        sender_token: str,
        receiver_token: str,
        amount: int,
        channel: str,
        is_cross_bank: bool,
        tx_ts: datetime,
        ego_data: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, torch.Tensor, Dict[str, int]]:
        nodes: List[str] = list(ego_data.get("nodes") or [sender_token, receiver_token])
        if sender_token not in nodes:
            nodes.append(sender_token)
        if receiver_token not in nodes:
            nodes.append(receiver_token)
        node_to_local = {n: i for i, n in enumerate(nodes)}
        src_l = node_to_local[sender_token]
        dst_l = node_to_local[receiver_token]

        in_deg = [0] * len(nodes)
        out_deg = [0] * len(nodes)
        shad_deg = [0] * len(nodes)
        tot_amt = [0.0] * len(nodes)
        xb_deg = [0] * len(nodes)

        src_edges: List[int] = [src_l]
        dst_edges: List[int] = [dst_l]

        def _efeat(a: int, ch: str, xb: bool, sh: bool, ts: datetime) -> List[float]:
            dt_h = max(0.0, (tx_ts - ts).total_seconds() / 3600.0)
            return [
                math.log1p(max(0, a)) / 15.0,
                CHANNEL_IDX.get((ch or "UPI").upper(), 0) / 5.0,
                1.0 if xb else 0.0,
                1.0 if sh else 0.0,
                math.exp(-0.05 * dt_h),
                1.0 if (ts.hour >= 22 or ts.hour < 6) else 0.0,
            ]

        edge_feats: List[List[float]] = [_efeat(amount, channel, is_cross_bank, False, tx_ts)]
        for e in ego_data.get("edges", []):
            u = node_to_local.get(e["sender_token"])
            v = node_to_local.get(e["receiver_token"])
            if u is None or v is None:
                continue
            out_deg[u] += 1
            in_deg[v] += 1
            tot_amt[u] += math.log1p(max(0, int(e["amount"]))) / 15.0
            tot_amt[v] += math.log1p(max(0, int(e["amount"]))) / 15.0
            if e.get("is_shadow"):
                shad_deg[u] += 1
                shad_deg[v] += 1
            if e.get("source_bank") != e.get("destination_bank"):
                xb_deg[u] += 1
                xb_deg[v] += 1
            src_edges.append(u)
            dst_edges.append(v)
            edge_feats.append(
                _efeat(
                    int(e["amount"]),
                    str(e["channel"]),
                    e.get("source_bank") != e.get("destination_bank"),
                    bool(e.get("is_shadow", False)),
                    e.get("tx_timestamp") or tx_ts,
                )
            )

        static_rows = [
            [
                min(1.0, in_deg[i] / 20.0),
                min(1.0, out_deg[i] / 20.0),
                min(1.0, shad_deg[i] / 5.0),
                min(1.0, xb_deg[i] / 10.0),
                min(1.0, tot_amt[i] / 10.0),
                1.0 if i in (src_l, dst_l) else 0.0,
            ]
            for i in range(len(nodes))
        ]

        slot_ids = torch.tensor([_slot_for_token(n) for n in nodes], dtype=torch.long)
        static_x = torch.tensor(static_rows, dtype=torch.float32)
        edge_index = torch.tensor([src_edges, dst_edges], dtype=torch.long)
        edge_attr = torch.tensor(edge_feats, dtype=torch.float32)
        cand_feat = torch.tensor(edge_feats[0], dtype=torch.float32)
        deg_info = {
            "sender_in": in_deg[src_l],
            "sender_out": out_deg[src_l],
            "receiver_in": in_deg[dst_l],
            "receiver_out": out_deg[dst_l],
        }
        return slot_ids, static_x, edge_index, edge_attr, src_l, dst_l, cand_feat, deg_info

    @torch.no_grad()
    def update_and_predict(
        self,
        *,
        sender_token: str,
        receiver_token: str,
        amount: int,
        channel: str,
        is_cross_bank: bool,
        tx_ts: datetime,
        ego_data: Dict[str, Any],
        is_shadow: bool = False,
    ) -> Dict[str, Any]:
        slot_ids, static_x, edge_index, edge_attr, src_l, dst_l, cand_feat, deg_info = self._prepare_subgraph_tensors(
            sender_token=sender_token,
            receiver_token=receiver_token,
            amount=amount,
            channel=channel,
            is_cross_bank=is_cross_bank,
            tx_ts=tx_ts,
            ego_data=ego_data,
        )
        src_slot = torch.tensor([int(slot_ids[src_l].item())], dtype=torch.long)
        dst_slot = torch.tensor([int(slot_ids[dst_l].item())], dtype=torch.long)
        raw_msg = build_raw_message(amount, channel, is_cross_bank, is_shadow, tx_ts).unsqueeze(0)
        ts_tensor = torch.tensor([max(0, int(tx_ts.timestamp()))], dtype=torch.long)

        with self._lock:
            backend_used = "GRU_GATV2_FALLBACK" if self.use_fallback else "TGN_MEMORY_GATV2"
            try:
                if self.use_fallback:
                    self.gru_net.update_state(src_slot, dst_slot, raw_msg)
                    risk_logit, role_logits, _ = self.gru_net.forward_subgraph(
                        slot_ids, static_x, edge_index, edge_attr, src_l, dst_l, cand_feat
                    )
                else:
                    self.tgn_net.memory.update_state(src_slot, dst_slot, ts_tensor, raw_msg)
                    self.tgn_net.memory.detach()
                    risk_logit, role_logits, _ = self.tgn_net.forward_subgraph(
                        slot_ids, static_x, edge_index, edge_attr, src_l, dst_l, cand_feat
                    )
            except Exception:
                backend_used = "GRU_GATV2_FALLBACK"
                self.gru_net.update_state(src_slot, dst_slot, raw_msg)
                risk_logit, role_logits, _ = self.gru_net.forward_subgraph(
                    slot_ids, static_x, edge_index, edge_attr, src_l, dst_l, cand_feat
                )

            graph_risk = float(torch.sigmoid(risk_logit).item())
            role_probs = F.softmax(role_logits, dim=-1)
            s_probs = role_probs[src_l].tolist()
            r_probs = role_probs[dst_l].tolist()
            s_role = ROLE_LABELS[int(torch.argmax(role_probs[src_l]).item())]
            r_role = ROLE_LABELS[int(torch.argmax(role_probs[dst_l]).item())]

        anomaly_sig = compute_fast_anomaly_signal(
            amount=amount,
            ego_data=ego_data,
            sender_degree_out=deg_info["sender_out"],
            sender_degree_in=deg_info["sender_in"],
            receiver_degree_in=deg_info["receiver_in"],
            is_cross_bank=is_cross_bank,
        )

        return {
            "graph_risk": round(max(0.0, min(1.0, graph_risk)), 6),
            "anomaly_signal": anomaly_sig,
            "sender_role": s_role,
            "receiver_role": r_role,
            "sender_role_probs": {ROLE_LABELS[i]: round(float(s_probs[i]), 4) for i in range(len(ROLE_LABELS))},
            "receiver_role_probs": {ROLE_LABELS[i]: round(float(r_probs[i]), 4) for i in range(len(ROLE_LABELS))},
            "backend": backend_used,
        }


GLOBAL_TEMPORAL_GRAPH_MODEL = TemporalGraphEngine()
