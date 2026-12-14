"""
Stage 3: Architecture Optimization (Validation-Only Selection).

Loads Stage 1 winner (loss/training) and Stage 2 winner (causal features) and evaluates
architectural variants across all 5 data seeds [101, 202, 303, 404, 505] on val_data.eval_mask ONLY.

Saves results to:
  backend/models/adsl_opt_optimization/stage3_architecture_optimization/stage3_results.json
"""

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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch_geometric.nn import GATv2Conv

from adsl_opt.model_opt import BiDirGatedEdgeGATv2
from gnn_detection.config import GNN_HYPERPARAMS, NUM_CLASSES
from gnn_detection.dataset_builder import build_dataset
from gnn_detection.trainer import _set_reproducible_seed
from gnn_detection_v3.trainer_v3 import _compute_v3_augmented_subgraph_loss
from scripts.run_adsl_opt_benchmark import _compute_metrics, _select_mule_theta_on_val
from scripts.run_opt_stage1 import _build_stage1_criterion
from scripts.run_opt_stage2 import build_stage2_dataset
from scripts.run_paper_phase1_phase2 import DATA_SEEDS, generate_synthetic_graph

OPT_DIR = os.path.join(BACKEND_DIR, "models", "adsl_opt_optimization")
STAGE1_RESULTS = os.path.join(OPT_DIR, "stage1_loss_optimization", "stage1_results.json")
STAGE2_RESULTS = os.path.join(OPT_DIR, "stage2_feature_optimization", "stage2_results.json")
STAGE3_DIR = os.path.join(OPT_DIR, "stage3_architecture_optimization")
os.makedirs(STAGE3_DIR, exist_ok=True)


class FlexBiDirEdgeGATv2(nn.Module):
    """
    Flexible Bidirectional Edge-Gated GATv2 supporting configurable heads, hidden_dim,
    2-layer MLP edge projection, and optional GRU/gated temporal stream.
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int = 64,
        heads: tuple = (4, 2, 1),
        edge_emb_dim: int = 16,
        dropout: float = 0.30,
        num_classes: int = 3,
        mlp_edge: bool = False,
        temporal_gru: bool = False,
    ):
        super().__init__()
        self.dropout = dropout
        self.temporal_gru = temporal_gru

        self.in_norm = nn.LayerNorm(node_dim)
        self.in_proj = nn.Linear(node_dim, hidden_dim)

        self.edge_norm = nn.LayerNorm(edge_dim)
        if mlp_edge:
            self.edge_proj = nn.Sequential(
                nn.Linear(edge_dim, edge_emb_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(edge_emb_dim * 2, edge_emb_dim),
                nn.LayerNorm(edge_emb_dim),
            )
        else:
            self.edge_proj = nn.Sequential(
                nn.Linear(edge_dim, edge_emb_dim),
                nn.LayerNorm(edge_emb_dim),
            )

        h1, h2, h3 = heads
        d1 = hidden_dim
        self.fwd1 = GATv2Conv(hidden_dim, d1 // h1, heads=h1, concat=True, dropout=dropout, add_self_loops=True, edge_dim=edge_emb_dim, fill_value=0.0)
        self.rev1 = GATv2Conv(hidden_dim, d1 // h1, heads=h1, concat=True, dropout=dropout, add_self_loops=True, edge_dim=edge_emb_dim, fill_value=0.0)
        self.gate1 = nn.Linear(d1 * 2, d1)
        self.norm1 = nn.LayerNorm(d1)

        self.fwd2 = GATv2Conv(d1, d1 // h2, heads=h2, concat=True, dropout=dropout, add_self_loops=True, edge_dim=edge_emb_dim, fill_value=0.0)
        self.rev2 = GATv2Conv(d1, d1 // h2, heads=h2, concat=True, dropout=dropout, add_self_loops=True, edge_dim=edge_emb_dim, fill_value=0.0)
        self.gate2 = nn.Linear(d1 * 2, d1)
        self.norm2 = nn.LayerNorm(d1)

        d3 = hidden_dim // 2
        self.fwd3 = GATv2Conv(d1, d3, heads=h3, concat=False, dropout=dropout, add_self_loops=True, edge_dim=edge_emb_dim, fill_value=0.0)
        self.rev3 = GATv2Conv(d1, d3, heads=h3, concat=False, dropout=dropout, add_self_loops=True, edge_dim=edge_emb_dim, fill_value=0.0)
        self.gate3 = nn.Linear(d3 * 2, d3)
        self.norm3 = nn.LayerNorm(d3)

        jk_dim = d1 + d1 + d3 + edge_emb_dim * 2
        if temporal_gru:
            self.temp_proj = nn.Linear(node_dim, d3)
            self.gru = nn.GRUCell(d3, d3)
            self.temp_gate = nn.Linear(jk_dim + d3, d3)
            head_in = jk_dim + d3
        else:
            head_in = jk_dim

        self.head = nn.Sequential(
            nn.Linear(head_in, 48),
            nn.ELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(48, num_classes),
        )

    def _bidir(self, fwd, rev, gate, norm, x, ei, rev_ei, ea, res=None):
        hf = fwd(x, ei, edge_attr=ea)
        hr = rev(x, rev_ei, edge_attr=ea)
        g = torch.sigmoid(gate(torch.cat([hf, hr], dim=-1)))
        h = g * hf + (1.0 - g) * hr
        if res is not None and res.shape == h.shape:
            h = h + res
        return F.elu(norm(h))

    def _pool_edges(self, n: int, ei: torch.Tensor, e_emb: torch.Tensor) -> torch.Tensor:
        src, dst = ei[0], ei[1]
        in_sum = torch.zeros((n, e_emb.shape[1]), device=e_emb.device, dtype=e_emb.dtype)
        in_cnt = torch.zeros((n, 1), device=e_emb.device, dtype=e_emb.dtype)
        out_sum = torch.zeros_like(in_sum)
        out_cnt = torch.zeros_like(in_cnt)
        ones = torch.ones((ei.shape[1], 1), device=e_emb.device, dtype=e_emb.dtype)
        in_sum.index_add_(0, dst, e_emb)
        in_cnt.index_add_(0, dst, ones)
        out_sum.index_add_(0, src, e_emb)
        out_cnt.index_add_(0, src, ones)
        return torch.cat([in_sum / in_cnt.clamp(min=1.0), out_sum / out_cnt.clamp(min=1.0)], dim=-1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        rev_ei = torch.stack([edge_index[1], edge_index[0]], dim=0)
        xn = self.in_norm(x)
        h0 = F.elu(self.in_proj(xn))
        ea = self.edge_proj(self.edge_norm(edge_attr))

        h1 = self._bidir(self.fwd1, self.rev1, self.gate1, self.norm1, h0, edge_index, rev_ei, ea, res=h0)
        h1 = F.dropout(h1, p=self.dropout, training=self.training)
        h2 = self._bidir(self.fwd2, self.rev2, self.gate2, self.norm2, h1, edge_index, rev_ei, ea, res=h1)
        h2 = F.dropout(h2, p=self.dropout, training=self.training)
        h3 = self._bidir(self.fwd3, self.rev3, self.gate3, self.norm3, h2, edge_index, rev_ei, ea)

        ep = self._pool_edges(x.shape[0], edge_index, ea)
        jk = torch.cat([h1, h2, h3, ep], dim=-1)
        if self.temporal_gru:
            tp = F.elu(self.temp_proj(xn))
            th = self.gru(tp, h3)
            tg = torch.sigmoid(self.temp_gate(torch.cat([jk, th], dim=-1)))
            jk = torch.cat([jk, tg * th], dim=-1)
        return self.head(jk)


STAGE3_EXPERIMENTS: List[Dict[str, Any]] = [
    {"id": "S3_CTRL", "arch": "orig_opt"},
    {"id": "S3_H32", "arch": "flex", "hidden_dim": 32, "heads": (4, 2, 1), "mlp_edge": False, "temporal_gru": False},
    {"id": "S3_H96", "arch": "flex", "hidden_dim": 96, "heads": (4, 2, 1), "mlp_edge": False, "temporal_gru": False},
    {"id": "S3_HEADS_2", "arch": "flex", "hidden_dim": 64, "heads": (2, 2, 1), "mlp_edge": False, "temporal_gru": False},
    {"id": "S3_HEADS_8", "arch": "flex", "hidden_dim": 64, "heads": (8, 4, 2), "mlp_edge": False, "temporal_gru": False},
    {"id": "S3_MLP_EDGE_GATE", "arch": "flex", "hidden_dim": 64, "heads": (4, 2, 1), "mlp_edge": True, "temporal_gru": False},
    {"id": "S3_TEMPORAL_GRU", "arch": "flex", "hidden_dim": 64, "heads": (4, 2, 1), "mlp_edge": True, "temporal_gru": True},
]


def build_stage3_model(exp: Dict[str, Any], node_dim: int, edge_dim: int, dropout: float) -> nn.Module:
    if exp["arch"] == "orig_opt":
        return BiDirGatedEdgeGATv2(node_dim, edge_dim, GNN_HYPERPARAMS["hidden_dim"], 16, dropout, NUM_CLASSES, True, True)
    return FlexBiDirEdgeGATv2(
        node_dim=node_dim, edge_dim=edge_dim, hidden_dim=exp["hidden_dim"],
        heads=tuple(exp["heads"]), edge_emb_dim=16, dropout=dropout,
        num_classes=NUM_CLASSES, mlp_edge=exp["mlp_edge"], temporal_gru=exp["temporal_gru"],
    )


def main():
    t0 = time.time()
    with open(STAGE1_RESULTS, "r") as f:
        s1 = json.load(f)
    with open(STAGE2_RESULTS, "r") as f:
        s2 = json.load(f)
    s1_cfg = s1["best_config"]
    s2_cfg = s2["best_config"]
    print(f"=== Stage 3: Architecture Optimization (S1={s1['best_experiment_id']}, S2={s2['best_experiment_id']}) ===")

    datasets = {}
    for ds_seed in DATA_SEEDS:
        g = generate_synthetic_graph(ds_seed, n_steps=2800)
        base_ds = build_dataset(graph=g, save_scaler_path=None, hydrate_risk=False, seed=ds_seed)
        datasets[ds_seed] = build_stage2_dataset(
            base_ds, ds_seed, s2_cfg["use_edge_causal"], s2_cfg["use_node_temp"], s2_cfg["use_inc_agg"]
        )

    results = []
    for exp in STAGE3_EXPERIMENTS:
        seed_metrics = []
        t_exp = time.time()
        for ds_seed, ds in datasets.items():
            _set_reproducible_seed(42)
            train_data, val_data = ds["train_data"], ds["val_data"]
            aug_subgraphs = ds.get("aug_data", [])

            model = build_stage3_model(exp, train_data.x.shape[1], train_data.edge_attr.shape[1], float(s1_cfg["dropout"]))
            criterion = _build_stage1_criterion(s1_cfg, train_data.y[train_data.eval_mask])
            optimizer = torch.optim.AdamW(model.parameters(), lr=float(s1_cfg["lr"]), weight_decay=float(s1_cfg["wd"]))
            scheduler = (
                ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=10, min_lr=1e-5)
                if s1_cfg["sched"] == "plateau"
                else CosineAnnealingLR(optimizer, T_max=GNN_HYPERPARAMS["epochs"], eta_min=1e-5)
            )

            best_val_f1, best_state, pat = -1.0, None, 0
            v_mask = val_data.eval_mask.cpu().numpy().astype(bool)
            v_true = val_data.y.cpu().numpy()[v_mask]

            for _ep in range(1, GNN_HYPERPARAMS["epochs"] + 1):
                model.train()
                optimizer.zero_grad()
                logits = model(train_data.x, train_data.edge_index, edge_attr=train_data.edge_attr)
                loss = criterion(logits[train_data.eval_mask], train_data.y[train_data.eval_mask])
                if aug_subgraphs:
                    aug_l, aug_cnt, _ = _compute_v3_augmented_subgraph_loss(model, aug_subgraphs, criterion, torch.device("cpu"))
                    if aug_cnt > 0:
                        loss = loss + 0.15 * aug_l
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    v_preds = model(val_data.x, val_data.edge_index, edge_attr=val_data.edge_attr)[val_data.eval_mask].argmax(dim=-1).cpu().numpy()
                    v_mf1 = float(f1_score(v_true, v_preds, average="macro", zero_division=0))
                if s1_cfg["sched"] == "plateau":
                    scheduler.step(v_mf1)
                else:
                    scheduler.step()
                if v_mf1 > best_val_f1:
                    best_val_f1 = v_mf1
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    pat = 0
                else:
                    pat += 1
                    if pat >= 35:
                        break

            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                p_val = F.softmax(model(val_data.x, val_data.edge_index, edge_attr=val_data.edge_attr), dim=-1).cpu().numpy()
            y_val = val_data.y.cpu().numpy()
            theta = _select_mule_theta_on_val(p_val, y_val, v_mask, beta=1.5)["theta"]
            m = _compute_metrics(p_val, y_val, v_mask, mule_theta=theta)
            seed_metrics.append({
                "data_seed": ds_seed,
                "val_macro_f1": float(m["f1_score"]),
                "val_mule_precision": float(m["per_class"]["MULE"]["precision"]),
                "val_mule_recall": float(m["per_class"]["MULE"]["recall"]),
                "val_mule_f1": float(m["per_class"]["MULE"]["f1_score"]),
                "val_normal_f1": float(m["per_class"]["NORMAL"]["f1_score"]),
                "val_suspicious_f1": float(m["per_class"]["SUSPICIOUS"]["f1_score"]),
                "val_roc_auc": float(m["mule_roc_auc"] or 0.5),
                "val_pr_auc": float(m["mule_pr_auc"] or 0.0),
            })

        agg = {"id": exp["id"], "config": exp, "duration_sec": round(time.time() - t_exp, 2), "per_data_seed": seed_metrics}
        for k in ("val_macro_f1", "val_mule_precision", "val_mule_recall", "val_mule_f1", "val_normal_f1", "val_suspicious_f1", "val_roc_auc", "val_pr_auc"):
            vals = [r[k] for r in seed_metrics]
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 4)
        agg["balanced_val_score"] = round(
            0.35 * agg["val_macro_f1_mean"] + 0.35 * agg["val_mule_f1_mean"] + 0.30 * agg["val_pr_auc_mean"], 4
        )
        results.append(agg)
        print(
            f"  {exp['id']:18s} | val_macro_f1={agg['val_macro_f1_mean']:.4f} | "
            f"val_mule_f1={agg['val_mule_f1_mean']:.4f} | val_pr_auc={agg['val_pr_auc_mean']:.4f} | bal={agg['balanced_val_score']:.4f}"
        )

    results_sorted = sorted(results, key=lambda x: x["balanced_val_score"], reverse=True)
    best = results_sorted[0]
    with open(os.path.join(STAGE3_DIR, "stage3_results.json"), "w") as f:
        json.dump({
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "stage1_winner": s1["best_experiment_id"],
            "stage2_winner": s2["best_experiment_id"],
            "best_experiment_id": best["id"],
            "best_config": best["config"],
            "experiments_ranked": results_sorted,
        }, f, indent=2)
    print(f"Stage 3 complete in {time.time() - t0:.1f}s! Best: {best['id']} (bal={best['balanced_val_score']})")


if __name__ == "__main__":
    main()
