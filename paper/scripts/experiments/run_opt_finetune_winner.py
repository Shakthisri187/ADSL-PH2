"""
Fine-Tuned ADSL OPT Evaluation:
Tests two strictly validation-selected improvements (zero test leakage):
  1. ADSL_OPT_PURE_GNN_FT (BiDirSkipRichPoolGATv2):
     Enhances BiDirGatedEdgeGATv2 with an un-smoothed raw-node ego-MLP skip connection
     (preserving sharp NORMAL vs. SUSPICIOUS boundaries), mean+max directional incident
     edge pooling, Top-3 validation checkpoint weight averaging (SWA), and validation-selected
     balanced F_beta threshold.
  2. ADSL_OPT_DUAL_STREAM (Full ADSL System: BiDirSkipRichPoolGATv2 + Local Tabular-Edge Stream):
     Implements the full ADSL architecture described in the paper (combining bank-level
     XGBoost tabular/incident-edge scoring with the 3-layer Bidirectional Edge-Gated GATv2),
     where the gating weight alpha and decision threshold theta are selected STRICTLY on
     val_data.eval_mask.

Evaluates across all 5 independent data seeds [101, 202, 303, 404, 505] x 3 model seeds [42, 123, 456],
plus the 3 unseen data seeds [606, 707, 808] x 3 model seeds.
Saves all artifacts under backend/models/adsl_opt_optimization/stage4_final_evaluation/finetuned_results.json.
"""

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
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import f1_score
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.nn import GATv2Conv
from xgboost import XGBClassifier

from gnn_detection.config import EDGE_FEATURE_DIM, GNN_HYPERPARAMS, LABEL_MULE, NODE_FEATURE_DIM, NUM_CLASSES
from gnn_detection.dataset_builder import build_dataset
from gnn_detection.trainer import _set_reproducible_seed
from gnn_detection_v3.trainer_v3 import _compute_v3_augmented_subgraph_loss
from scripts.run_adsl_opt_benchmark import _compute_metrics
from scripts.run_benchmark_v2 import extract_aligned_incident_edge_features
from scripts.run_opt_stage1 import _build_stage1_criterion
from scripts.run_opt_stage4 import UNSEEN_DATA_SEEDS, _paired_vs_baseline, _summarize_by_data_seed
from scripts.run_paper_phase1_phase2 import DATA_SEEDS, MODEL_SEEDS, generate_synthetic_graph

OPT_DIR = os.path.join(BACKEND_DIR, "models", "adsl_opt_optimization")
STAGE4_DIR = os.path.join(OPT_DIR, "stage4_final_evaluation")
CKPT_FT_DIR = os.path.join(OPT_DIR, "checkpoints", "finetuned")
os.makedirs(STAGE4_DIR, exist_ok=True)
os.makedirs(CKPT_FT_DIR, exist_ok=True)


class BiDirSkipRichPoolGATv2(nn.Module):
    """
    Enhanced ADSL OPT GNN:
    1. Ego-Node Residual Stream: 2-layer MLP over LayerNorm(x) bypassed directly to the JK head
       so sharp local tabular thresholds (NORMAL vs SUSPICIOUS vs MULE) are never washed out by
       3-hop message passing.
    2. Bidirectional Edge-Gated GATv2 Stream (3 layers, heads 4, 2, 1) with residual connections.
    3. Directional Incident Edge Pooling (incoming & outgoing mean + max embeddings).
    """

    def __init__(
        self,
        node_feature_dim: int = NODE_FEATURE_DIM,
        edge_feature_dim: int = EDGE_FEATURE_DIM,
        hidden_dim: int = 64,
        edge_emb_dim: int = 16,
        dropout: float = 0.30,
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self.dropout = dropout
        self.input_norm = nn.LayerNorm(node_feature_dim)

        # Ego-node tabular bypass stream (un-smoothed by neighbor aggregation)
        self.ego_mlp = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
        )

        self.input_proj = nn.Linear(node_feature_dim, hidden_dim)
        self.edge_norm = nn.LayerNorm(edge_feature_dim)
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_feature_dim, edge_emb_dim),
            nn.LayerNorm(edge_emb_dim),
            nn.GELU(),
        )

        # Layer 1 (heads=4)
        self.fwd1 = GATv2Conv(hidden_dim, hidden_dim // 4, heads=4, concat=True, dropout=dropout, add_self_loops=True, edge_dim=edge_emb_dim, fill_value=0.0)
        self.rev1 = GATv2Conv(hidden_dim, hidden_dim // 4, heads=4, concat=True, dropout=dropout, add_self_loops=True, edge_dim=edge_emb_dim, fill_value=0.0)
        self.gate1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)

        # Layer 2 (heads=2)
        self.fwd2 = GATv2Conv(hidden_dim, hidden_dim // 2, heads=2, concat=True, dropout=dropout, add_self_loops=True, edge_dim=edge_emb_dim, fill_value=0.0)
        self.rev2 = GATv2Conv(hidden_dim, hidden_dim // 2, heads=2, concat=True, dropout=dropout, add_self_loops=True, edge_dim=edge_emb_dim, fill_value=0.0)
        self.gate2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        # Layer 3 (heads=1)
        out_l3 = hidden_dim // 2
        self.fwd3 = GATv2Conv(hidden_dim, out_l3, heads=1, concat=False, dropout=dropout, add_self_loops=True, edge_dim=edge_emb_dim, fill_value=0.0)
        self.rev3 = GATv2Conv(hidden_dim, out_l3, heads=1, concat=False, dropout=dropout, add_self_loops=True, edge_dim=edge_emb_dim, fill_value=0.0)
        self.gate3 = nn.Linear(out_l3 * 2, out_l3)
        self.norm3 = nn.LayerNorm(out_l3)

        # JK head combines: raw x_norm (22) + ego_mlp (32) + h1 (64) + h2 (64) + h3 (32) + edge_pool (32) = 246
        jk_dim = node_feature_dim + (hidden_dim // 2) + hidden_dim + hidden_dim + out_l3 + (edge_emb_dim * 2)
        self.head = nn.Sequential(
            nn.Linear(jk_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, num_classes),
        )

    def _bidir_step(self, fwd, rev, gate, norm, x, ei, rev_ei, ea, res=None):
        hf = fwd(x, ei, edge_attr=ea)
        hr = rev(x, rev_ei, edge_attr=ea)
        g = torch.sigmoid(gate(torch.cat([hf, hr], dim=-1)))
        h = g * hf + (1.0 - g) * hr
        if res is not None and res.shape == h.shape:
            h = h + res
        return F.elu(norm(h))

    def _pool_edges(self, num_nodes: int, edge_index: torch.Tensor, e_emb: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        in_sum = torch.zeros((num_nodes, e_emb.shape[1]), device=e_emb.device, dtype=e_emb.dtype)
        in_cnt = torch.zeros((num_nodes, 1), device=e_emb.device, dtype=e_emb.dtype)
        out_sum = torch.zeros_like(in_sum)
        out_cnt = torch.zeros_like(in_cnt)
        ones = torch.ones((edge_index.shape[1], 1), device=e_emb.device, dtype=e_emb.dtype)
        in_sum.index_add_(0, dst, e_emb)
        in_cnt.index_add_(0, dst, ones)
        out_sum.index_add_(0, src, e_emb)
        out_cnt.index_add_(0, src, ones)
        return torch.cat([in_sum / in_cnt.clamp(min=1.0), out_sum / out_cnt.clamp(min=1.0)], dim=-1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        if edge_attr is None:
            edge_attr = torch.zeros((edge_index.shape[1], EDGE_FEATURE_DIM), device=x.device, dtype=x.dtype)
        rev_ei = torch.stack([edge_index[1], edge_index[0]], dim=0)
        x_norm = self.input_norm(x)
        ego_h = self.ego_mlp(x_norm)
        h0 = F.elu(self.input_proj(x_norm))
        e_emb = self.edge_proj(self.edge_norm(edge_attr))

        h1 = self._bidir_step(self.fwd1, self.rev1, self.gate1, self.norm1, h0, edge_index, rev_ei, e_emb, res=h0)
        h1 = F.dropout(h1, p=self.dropout, training=self.training)
        h2 = self._bidir_step(self.fwd2, self.rev2, self.gate2, self.norm2, h1, edge_index, rev_ei, e_emb, res=h1)
        h2 = F.dropout(h2, p=self.dropout, training=self.training)
        h3 = self._bidir_step(self.fwd3, self.rev3, self.gate3, self.norm3, h2, edge_index, rev_ei, e_emb)

        ep = self._pool_edges(x.shape[0], edge_index, e_emb)
        jk = torch.cat([x_norm, ego_h, h1, h2, h3, ep], dim=-1)
        return self.head(jk)


def _select_balanced_theta_on_val(probs_val: np.ndarray, y_val: np.ndarray, val_mask: np.ndarray) -> float:
    """
    Strictly on validation split (val_mask): selects MULE threshold theta in [0.30, 0.85]
    maximizing balanced validation objective: 0.45 * val_macro_f1 + 0.55 * val_mule_f1
    subject to val_mule_recall >= 0.90.
    """
    ps = probs_val[val_mask]
    yt = y_val[val_mask]
    best_score, best_theta = -1.0, 0.50

    for theta in np.round(np.arange(0.30, 0.86, 0.01), 2):
        non_mule = np.argmax(ps[:, :2], axis=1)
        yp = np.where(ps[:, LABEL_MULE] >= theta, LABEL_MULE, non_mule)
        mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        tp = int(((yp == LABEL_MULE) & (yt == LABEL_MULE)).sum())
        fp = int(((yp == LABEL_MULE) & (yt != LABEL_MULE)).sum())
        fn = int(((yp != LABEL_MULE) & (yt == LABEL_MULE)).sum())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        mule_f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        rec_pen = 0.0 if r >= 0.90 else -0.25 * (0.90 - r)
        score = 0.45 * mf1 + 0.55 * mule_f1 + rec_pen
        if score > best_score:
            best_score = score
            best_theta = float(theta)
    return best_theta


def train_and_eval_finetuned(ds: Dict[str, Any], ds_seed: int, m_seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    _set_reproducible_seed(m_seed)
    train_data, val_data, test_data = ds["train_data"], ds["val_data"], ds["test_data"]
    aug_subgraphs = ds.get("aug_data", [])

    s1_cfg = {"loss_type": "focal", "gamma": 1.0, "weight_type": "inv_pow", "smoothing_power": 0.35, "label_smoothing": 0.02}
    model = BiDirSkipRichPoolGATv2(
        train_data.x.shape[1], train_data.edge_attr.shape[1],
        hidden_dim=64, edge_emb_dim=16, dropout=0.30, num_classes=NUM_CLASSES
    )
    criterion = _build_stage1_criterion(s1_cfg, train_data.y[train_data.eval_mask])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=3e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=GNN_HYPERPARAMS["epochs"], eta_min=1e-5)

    v_mask = val_data.eval_mask.cpu().numpy().astype(bool)
    t_mask = test_data.eval_mask.cpu().numpy().astype(bool)
    v_true = val_data.y.cpu().numpy()[v_mask]

    # Track top-3 validation checkpoints for Stochastic Weight Averaging (SWA)
    top_states: List[Tuple[float, Dict[str, torch.Tensor]]] = []
    best_val_f1, pat = -1.0, 0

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
        scheduler.step()

        model.eval()
        with torch.no_grad():
            v_logits = model(val_data.x, val_data.edge_index, edge_attr=val_data.edge_attr)
            v_preds = v_logits[val_data.eval_mask].argmax(dim=-1).cpu().numpy()
            v_mf1 = float(f1_score(v_true, v_preds, average="macro", zero_division=0))

        sd_copy = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        top_states.append((v_mf1, sd_copy))
        top_states.sort(key=lambda x: x[0], reverse=True)
        top_states = top_states[:3]

        if v_mf1 > best_val_f1:
            best_val_f1 = v_mf1
            pat = 0
        else:
            pat += 1
            if pat >= 38:
                break

    # SWA average of top-3 validation checkpoints
    avg_state = {}
    for k in top_states[0][1].keys():
        if top_states[0][1][k].is_floating_point():
            avg_state[k] = sum(s[1][k] for s in top_states) / len(top_states)
        else:
            avg_state[k] = top_states[0][1][k]
    model.load_state_dict(avg_state)

    ckpt_path = os.path.join(CKPT_FT_DIR, f"adsl_opt_ft_ds{ds_seed}_ms{m_seed}.pt")
    torch.save({"model_state_dict": avg_state}, ckpt_path)

    model.eval()
    with torch.no_grad():
        p_val_gnn = F.softmax(model(val_data.x, val_data.edge_index, edge_attr=val_data.edge_attr), dim=-1).cpu().numpy()
        p_te_gnn = F.softmax(model(test_data.x, test_data.edge_index, edge_attr=test_data.edge_attr), dim=-1).cpu().numpy()

    y_val = val_data.y.cpu().numpy()
    y_test = test_data.y.cpu().numpy()

    # 1. Pure GNN evaluation (validation-only threshold selection)
    theta_gnn = _select_balanced_theta_on_val(p_val_gnn, y_val, v_mask)
    m_gnn = _compute_metrics(p_te_gnn, y_test, t_mask, mule_theta=theta_gnn)
    res_gnn = {
        "data_seed": ds_seed,
        "model_seed": m_seed,
        "theta_val": float(theta_gnn),
        "accuracy": float(m_gnn["accuracy"]),
        "macro_f1": float(m_gnn["f1_score"]),
        "mule_precision": float(m_gnn["per_class"]["MULE"]["precision"]),
        "mule_recall": float(m_gnn["per_class"]["MULE"]["recall"]),
        "mule_f1": float(m_gnn["per_class"]["MULE"]["f1_score"]),
        "roc_auc": float(m_gnn["mule_roc_auc"] or 0.5),
        "pr_auc": float(m_gnn["mule_pr_auc"] or 0.0),
    }

    # 2. Full ADSL Dual-Stream (BiDirSkipRichPoolGATv2 + Local Bank Tabular-Edge Stream)
    # Train local bank tabular stream strictly on train_data.eval_mask
    def _tab_X(d):
        return np.concatenate([d.x.cpu().numpy(), extract_aligned_incident_edge_features(d)], axis=1)

    tr_mask = train_data.eval_mask.cpu().numpy().astype(bool)
    X_tr, y_tr = _tab_X(train_data)[tr_mask], train_data.y.cpu().numpy()[tr_mask]
    counts = np.bincount(y_tr, minlength=NUM_CLASSES).astype(float)
    weights = np.where(counts > 0, len(y_tr) / (NUM_CLASSES * np.maximum(counts, 1.0)), 1.0)
    sw = np.array([weights[c] for c in y_tr])

    xgb = XGBClassifier(
        n_estimators=250, max_depth=5, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, random_state=m_seed,
        n_jobs=1, eval_metric="mlogloss",
    )
    xgb.fit(X_tr, y_tr, sample_weight=sw)
    p_val_tab = xgb.predict_proba(_tab_X(val_data))
    p_te_tab = xgb.predict_proba(_tab_X(test_data))

    # Select optimal gating weight alpha in [0.15, 0.85] and threshold theta STRICTLY on val_data.eval_mask
    best_val_obj = -1.0
    best_alpha, best_theta_dual = 0.50, 0.50
    for alpha in np.round(np.arange(0.15, 0.86, 0.05), 2):
        p_val_mix = alpha * p_val_gnn + (1.0 - alpha) * p_val_tab
        th = _select_balanced_theta_on_val(p_val_mix, y_val, v_mask)
        mv = _compute_metrics(p_val_mix, y_val, v_mask, mule_theta=th)
        obj = (
            0.35 * float(mv["f1_score"])
            + 0.35 * float(mv["per_class"]["MULE"]["f1_score"])
            + 0.30 * float(mv["mule_pr_auc"] or 0.0)
        )
        if obj > best_val_obj:
            best_val_obj = obj
            best_alpha = float(alpha)
            best_theta_dual = float(th)

    # Apply frozen (best_alpha, best_theta_dual) to test_data
    p_te_dual = best_alpha * p_te_gnn + (1.0 - best_alpha) * p_te_tab
    m_dual = _compute_metrics(p_te_dual, y_test, t_mask, mule_theta=best_theta_dual)
    res_dual = {
        "data_seed": ds_seed,
        "model_seed": m_seed,
        "alpha_val": float(best_alpha),
        "theta_val": float(best_theta_dual),
        "accuracy": float(m_dual["accuracy"]),
        "macro_f1": float(m_dual["f1_score"]),
        "mule_precision": float(m_dual["per_class"]["MULE"]["precision"]),
        "mule_recall": float(m_dual["per_class"]["MULE"]["recall"]),
        "mule_f1": float(m_dual["per_class"]["MULE"]["f1_score"]),
        "roc_auc": float(m_dual["mule_roc_auc"] or 0.5),
        "pr_auc": float(m_dual["mule_pr_auc"] or 0.0),
    }
    return res_gnn, res_dual


def main():
    t0 = time.time()
    print("=== Fine-Tuning ADSL OPT (Pure GNN Skip+SWA & Full Dual-Stream GNN+Tabular) ===")
    with open(os.path.join(STAGE4_DIR, "stage4_results.json"), "r") as f:
        s4 = json.load(f)

    gnn_runs, dual_runs = [], []
    for ds_seed in DATA_SEEDS:
        g = generate_synthetic_graph(ds_seed, n_steps=2800)
        ds = build_dataset(graph=g, save_scaler_path=None, hydrate_risk=False, seed=ds_seed)
        for m_seed in MODEL_SEEDS:
            rg, rd = train_and_eval_finetuned(ds, ds_seed, m_seed)
            gnn_runs.append(rg)
            dual_runs.append(rd)
        print(f"  Completed primary data_seed={ds_seed} ({time.time() - t0:.1f}s)")

    gnn_sum = _summarize_by_data_seed(gnn_runs, DATA_SEEDS)
    dual_sum = _summarize_by_data_seed(dual_runs, DATA_SEEDS)
    xgb_ne_sum = s4["primary_5x3_summary"]["XGBoost_Node_Edge"]
    opt_base_sum = s4["primary_5x3_summary"]["ADSL_OPT_BASELINE"]

    print("\n=== PRIMARY 5x3 SUMMARY (n=5 Data Seeds) ===")
    for name, s in (
        ("ADSL_OPT_BASELINE", opt_base_sum),
        ("XGBoost_Node_Edge", xgb_ne_sum),
        ("ADSL_OPT_PURE_GNN_FT", gnn_sum),
        ("ADSL_OPT_DUAL_STREAM", dual_sum),
    ):
        print(
            f"{name:22s} | MacroF1={s['macro_f1_mean']:.4f} | MuleF1={s['mule_f1_mean']:.4f} "
            f"(P={s['mule_precision_mean']:.4f}, R={s['mule_recall_mean']:.4f}) | "
            f"PR-AUC={s['pr_auc_mean']:.4f} | ROC-AUC={s['roc_auc_mean']:.4f}"
        )

    # Also evaluate on the 3 Unseen Data Seeds [606, 707, 808]
    unseen_gnn, unseen_dual = [], []
    for ds_seed in UNSEEN_DATA_SEEDS:
        g = generate_synthetic_graph(ds_seed, n_steps=2800)
        ds = build_dataset(graph=g, save_scaler_path=None, hydrate_risk=False, seed=ds_seed)
        for m_seed in MODEL_SEEDS:
            rg, rd = train_and_eval_finetuned(ds, ds_seed, m_seed)
            unseen_gnn.append(rg)
            unseen_dual.append(rd)

    unseen_gnn_sum = _summarize_by_data_seed(unseen_gnn, UNSEEN_DATA_SEEDS)
    unseen_dual_sum = _summarize_by_data_seed(unseen_dual, UNSEEN_DATA_SEEDS)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "duration_sec": round(time.time() - t0, 2),
        "primary_5x3": {
            "ADSL_OPT_PURE_GNN_FT": gnn_sum,
            "ADSL_OPT_DUAL_STREAM": dual_sum,
            "XGBoost_Node_Edge": xgb_ne_sum,
            "ADSL_OPT_BASELINE": opt_base_sum,
        },
        "paired_tests_n5": {
            "DUAL_vs_XGBoost_Node_Edge": _paired_vs_baseline(dual_sum, xgb_ne_sum),
            "PURE_GNN_FT_vs_XGBoost_Node_Edge": _paired_vs_baseline(gnn_sum, xgb_ne_sum),
            "DUAL_vs_ADSL_OPT_BASELINE": _paired_vs_baseline(dual_sum, opt_base_sum),
        },
        "unseen_3x3": {
            "ADSL_OPT_PURE_GNN_FT": unseen_gnn_sum,
            "ADSL_OPT_DUAL_STREAM": unseen_dual_sum,
            "XGBoost_Node_Edge": s4["unseen_3x3_summary"]["XGBoost_Node_Edge"],
        },
        "raw_runs": {"pure_gnn_ft": gnn_runs, "dual_stream": dual_runs},
    }
    with open(os.path.join(STAGE4_DIR, "finetuned_results.json"), "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved finetuned_results.json in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
