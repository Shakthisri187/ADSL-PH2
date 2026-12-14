"""
Stage C-4C: Fair Multi-Model Baseline Benchmark Suite (V2 Protocol).

Evaluates all models under identical temporal splits, evaluation masks, label definitions,
dynamic training-only class weights, and validation-only model selection across seeds [42, 123, 456].

Explicitly separates models by Input Information Category:
  1. NODE_TABULAR_22 (22 Node Features Only; No Graph Connectivity, No Edge Attributes):
     - XGBoost_Node
  2. NODE_PLUS_EDGE_TABULAR_62 (22 Node Features + 40 Split-Local Incident Edge Aggregations; No Message Passing):
     - XGBoost_Node_Edge
  3. NODE_PLUS_TOPOLOGY_GNN_22 (22 Node Features + Directed Graph Connectivity; No Edge Attributes):
     - GCN_3L
     - GraphSAGE_3L
     - GAT_Static_3L
     - GATv2_V1_NodeOnly
     - EdgeGATv2_V2_NodeOnly (Zero Edge_Attr — pure architectural comparison with Category 3)
  4. NODE_PLUS_TOPOLOGY_PLUS_EDGE_GNN_22_10 (22 Node Features + Directed Graph Connectivity + 10 Edge Attributes):
     - EdgeGATv2_V2_Full (Proposed V2 architecture with all 22 node + 10 edge features)

Saves all C-4C checkpoints/models and metadata under backend/models/c4c_benchmarks/
and writes the complete benchmark report to backend/models/benchmark_results_v2.json.
Never modifies V1, Stage C-2, or Stage C-4B artifacts.
"""

import json
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch_geometric.nn import GATConv, GCNConv
from xgboost import XGBClassifier

from gnn_detection.config import (
    ABLATION_CONFIGS,
    BENCHMARK_RESULTS_PATH_V2,
    EDGE_FEATURE_DIM,
    GNN_HYPERPARAMS,
    LABEL_MULE,
    MODELS_DIR,
    NODE_FEATURE_DIM,
    NUM_CLASSES,
)
from gnn_detection.dataset_builder import build_dataset
from gnn_detection.trainer import (
    _compute_class_weights,
    _set_reproducible_seed,
    train_gnn,
)
from network_monitoring.graph_engine import TransactionNetworkGraph
from simulator.db_connection import BANK_NAMES, get_bank_connection

SEEDS: List[int] = [42, 123, 456]
C4C_ARTIFACTS_DIR = os.path.join(MODELS_DIR, "c4c_benchmarks")


def load_full_transaction_graph():
    tg = TransactionNetworkGraph()
    for b_name in BANK_NAMES:
        conn = get_bank_connection(b_name)
        cur = conn.cursor()
        cur.execute(
            "SELECT transaction_id, sender_account_id, receiver_account_id, "
            "sender_bank, receiver_bank, amount, transaction_type, "
            "transaction_timestamp, recipient_is_new, transaction_status "
            "FROM transactions ORDER BY transaction_timestamp DESC LIMIT 10000"
        )
        for r in cur.fetchall():
            tg.add_account_node(r[1], r[3] or b_name)
            tg.add_account_node(r[2], r[4] or b_name)
            tg.add_transaction_edge({
                "transaction_id": str(r[0]),
                "sender_account_id": str(r[1]),
                "receiver_account_id": str(r[2]),
                "sender_bank": str(r[3] or b_name),
                "receiver_bank": str(r[4] or b_name),
                "amount": float(r[5] or 1000),
                "transaction_type": str(r[6] or "TRANSFER"),
                "transaction_timestamp": r[7].isoformat() if hasattr(r[7], "isoformat") else str(r[7]),
                "recipient_is_new": bool(r[8]),
                "transaction_status": str(r[9] or "COMPLETED"),
            })
        cur.close()
        conn.close()
    return tg.graph


# ══════════════════════════════════════════════════════════════════════════════
# Fair GNN Baseline Architectures (Category 3: 22 Node Features + edge_index)
# ══════════════════════════════════════════════════════════════════════════════

class GCNMuleDetectorV2Baseline(nn.Module):
    """
    3-layer GCN baseline matching the V2 hidden dimensions, LayerNorm, dropout,
    and 2-layer classification head for fair architectural comparison.
    """

    def __init__(
        self,
        node_feature_dim: int = NODE_FEATURE_DIM,
        hidden_dim: int = GNN_HYPERPARAMS["hidden_dim"],
        dropout: float = GNN_HYPERPARAMS["dropout"],
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self.dropout_rate = dropout
        self.input_norm = nn.LayerNorm(node_feature_dim)

        self.conv1 = GCNConv(node_feature_dim, hidden_dim * 2, add_self_loops=True)
        self.norm1 = nn.LayerNorm(hidden_dim * 2)

        self.conv2 = GCNConv(hidden_dim * 2, hidden_dim, add_self_loops=True)
        self.norm2 = nn.LayerNorm(hidden_dim)

        out_l3 = hidden_dim // 2
        self.conv3 = GCNConv(hidden_dim, out_l3, add_self_loops=True)
        self.norm3 = nn.LayerNorm(out_l3)

        self.fc1 = nn.Linear(out_l3, 16)
        self.fc2 = nn.Linear(16, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        x = F.relu(self.norm1(self.conv1(x, edge_index)))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = F.relu(self.norm2(self.conv2(x, edge_index)))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = F.relu(self.norm3(self.conv3(x, edge_index)))
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout_rate * 0.5, training=self.training)
        return self.fc2(x)


class GATStaticMuleDetectorV2Baseline(nn.Module):
    """
    3-layer Static Attention GAT (Velickovic et al.) matching the exact head counts
    (4, 2, 1), hidden dimensions (64, 64, 32), LayerNorm, dropout, and classification head.
    """

    def __init__(
        self,
        node_feature_dim: int = NODE_FEATURE_DIM,
        hidden_dim: int = GNN_HYPERPARAMS["hidden_dim"],
        heads_l1: int = GNN_HYPERPARAMS["heads_layer1"],
        heads_l2: int = GNN_HYPERPARAMS["heads_layer2"],
        heads_l3: int = GNN_HYPERPARAMS["heads_layer3"],
        dropout: float = GNN_HYPERPARAMS["dropout"],
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self.dropout_rate = dropout
        self.input_norm = nn.LayerNorm(node_feature_dim)

        self.conv1 = GATConv(
            in_channels=node_feature_dim,
            out_channels=hidden_dim,
            heads=heads_l1,
            concat=True,
            dropout=dropout,
            add_self_loops=True,
        )
        self.norm1 = nn.LayerNorm(hidden_dim * heads_l1)

        self.conv2 = GATConv(
            in_channels=hidden_dim * heads_l1,
            out_channels=hidden_dim,
            heads=heads_l2,
            concat=True,
            dropout=dropout,
            add_self_loops=True,
        )
        self.norm2 = nn.LayerNorm(hidden_dim * heads_l2)

        out_l3 = hidden_dim // 2
        self.conv3 = GATConv(
            in_channels=hidden_dim * heads_l2,
            out_channels=out_l3,
            heads=heads_l3,
            concat=False,
            dropout=dropout,
            add_self_loops=True,
        )
        self.norm3 = nn.LayerNorm(out_l3)

        self.fc1 = nn.Linear(out_l3, 16)
        self.fc2 = nn.Linear(16, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        x = F.elu(self.norm1(self.conv1(x, edge_index)))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = F.elu(self.norm2(self.conv2(x, edge_index)))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = F.elu(self.norm3(self.conv3(x, edge_index)))
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout_rate * 0.5, training=self.training)
        return self.fc2(x)


# ══════════════════════════════════════════════════════════════════════════════
# Split-Local Aligned Incident Edge Feature Aggregation for Tabular XGBoost
# ══════════════════════════════════════════════════════════════════════════════

def extract_aligned_incident_edge_features(data: Any) -> np.ndarray:
    """
    Computes a [N, 62] feature matrix aligned 1-to-1 with data.x (rows 0..N-1) and
    data.node_mapping strictly from this split's data.edge_index and data.edge_attr:
      - Columns  [0..21]: 22 canonical node features (data.x)
      - Columns [22..31]: Mean of incoming edge_attr [10] per node (0.0 if in_deg == 0)
      - Columns [32..41]: Max  of incoming edge_attr [10] per node (0.0 if in_deg == 0)
      - Columns [42..51]: Mean of outgoing edge_attr [10] per node (0.0 if out_deg == 0)
      - Columns [52..61]: Max  of outgoing edge_attr [10] per node (0.0 if out_deg == 0)
    Eliminates the legacy benchmark_baselines.py node-order mismatch and unsplit graph leakage.
    """
    num_nodes = int(data.num_nodes)
    x_np = data.x.detach().cpu().numpy().astype(np.float32)

    in_sum = np.zeros((num_nodes, EDGE_FEATURE_DIM), dtype=np.float32)
    in_max = np.zeros((num_nodes, EDGE_FEATURE_DIM), dtype=np.float32)
    in_cnt = np.zeros((num_nodes, 1), dtype=np.float32)

    out_sum = np.zeros((num_nodes, EDGE_FEATURE_DIM), dtype=np.float32)
    out_max = np.zeros((num_nodes, EDGE_FEATURE_DIM), dtype=np.float32)
    out_cnt = np.zeros((num_nodes, 1), dtype=np.float32)

    if getattr(data, "edge_attr", None) is not None and data.edge_index.size(1) > 0:
        ei_np = data.edge_index.detach().cpu().numpy()
        ea_np = data.edge_attr.detach().cpu().numpy().astype(np.float32)
        num_edges = ei_np.shape[1]
        for e_idx in range(num_edges):
            u = int(ei_np[0, e_idx])
            v = int(ei_np[1, e_idx])
            e_vec = ea_np[e_idx]

            # Outgoing from u
            out_sum[u] += e_vec
            if out_cnt[u, 0] == 0.0:
                out_max[u] = e_vec
            else:
                out_max[u] = np.maximum(out_max[u], e_vec)
            out_cnt[u, 0] += 1.0

            # Incoming to v
            in_sum[v] += e_vec
            if in_cnt[v, 0] == 0.0:
                in_max[v] = e_vec
            else:
                in_max[v] = np.maximum(in_max[v], e_vec)
            in_cnt[v, 0] += 1.0

    in_mean = np.divide(in_sum, np.maximum(in_cnt, 1.0))
    out_mean = np.divide(out_sum, np.maximum(out_cnt, 1.0))

    combined = np.hstack([x_np, in_mean, in_max, out_mean, out_max]).astype(np.float32)
    return combined


def _compute_tabular_cohort_metrics(
    proba_full: np.ndarray,
    y_full: np.ndarray,
    mask_bool: np.ndarray,
    mask_name: str,
) -> Dict[str, Any]:
    """
    Computes the exact same metric schema as trainer._compute_cohort_metrics()
    for a masked cohort of a tabular model.
    """
    total_nodes = int(len(y_full))
    selected_idx = np.where(mask_bool)[0]
    if len(selected_idx) == 0:
        return {
            "status": "EMPTY_COHORT",
            "mask_attr": mask_name,
            "evaluated_nodes": 0,
            "total_graph_nodes": total_nodes,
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

    p_eval = proba_full[selected_idx]
    y_true = y_full[selected_idx].astype(int).tolist()
    y_pred = np.argmax(p_eval, axis=1).astype(int).tolist()
    y_proba_mule = p_eval[:, LABEL_MULE].astype(float).tolist()

    # Cross-entropy loss (log loss) on cohort
    eps = 1e-12
    p_clipped = np.clip(p_eval, eps, 1.0)
    ce_loss = float(-np.mean([np.log(p_clipped[i, y_true[i]]) for i in range(len(y_true))]))

    acc = accuracy_score(y_true, y_pred)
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
        "mask_attr": mask_name,
        "evaluated_nodes": len(y_true),
        "total_graph_nodes": total_nodes,
        "loss": round(float(ce_loss), 5),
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
    }


def train_and_evaluate_xgboost(
    dataset: Dict[str, Any],
    use_edge_features: bool,
    seed: int,
    smoothing_power: float = 0.5,
    save_model_path: Optional[str] = None,
    save_metadata_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Trains and evaluates XGBoost under the exact V2 evaluation protocol:
      - Fitted strictly on train_data.eval_mask (1,974 nodes).
      - Dynamic smoothed class weights computed strictly on train_data.y[train_data.eval_mask].
      - Validation early stopping and hyperparameter selection strictly on val_data.eval_mask (2,299 nodes).
      - Zero test-set leakage or threshold calibration.
    """
    t0 = time.time()
    _set_reproducible_seed(seed)

    train_data = dataset["train_data"]
    val_data = dataset["val_data"]
    test_data = dataset["test_data"]

    if use_edge_features:
        X_train_all = extract_aligned_incident_edge_features(train_data)
        X_val_all = extract_aligned_incident_edge_features(val_data)
        X_test_all = extract_aligned_incident_edge_features(test_data)
        model_id = "XGBoost_Node_Edge"
        input_category = "NODE_PLUS_EDGE_TABULAR_62"
        feature_dim = 62
    else:
        X_train_all = train_data.x.detach().cpu().numpy().astype(np.float32)
        X_val_all = val_data.x.detach().cpu().numpy().astype(np.float32)
        X_test_all = test_data.x.detach().cpu().numpy().astype(np.float32)
        model_id = "XGBoost_Node"
        input_category = "NODE_TABULAR_22"
        feature_dim = 22

    y_train_all = train_data.y.detach().cpu().numpy()
    y_val_all = val_data.y.detach().cpu().numpy()
    y_test_all = test_data.y.detach().cpu().numpy()

    tr_mask = train_data.eval_mask.detach().cpu().numpy().astype(bool)
    tr_trans_mask = train_data.transition_eval_mask.detach().cpu().numpy().astype(bool)
    tr_static_mask = tr_mask & (~tr_trans_mask)

    val_mask = val_data.eval_mask.detach().cpu().numpy().astype(bool)
    val_trans_mask = val_data.transition_eval_mask.detach().cpu().numpy().astype(bool)
    val_static_mask = val_mask & (~val_trans_mask)

    test_mask = test_data.eval_mask.detach().cpu().numpy().astype(bool)
    test_trans_mask = test_data.transition_eval_mask.detach().cpu().numpy().astype(bool)
    test_static_mask = test_mask & (~test_trans_mask)

    # Dynamic class weights strictly from active training labels
    active_train_y_tensor = train_data.y[train_data.eval_mask]
    cw_tensor = _compute_class_weights(active_train_y_tensor, num_classes=NUM_CLASSES, smoothing_power=smoothing_power)
    cw_np = cw_tensor.detach().cpu().numpy()

    X_tr_eval = X_train_all[tr_mask]
    y_tr_eval = y_train_all[tr_mask]
    sw_tr_eval = cw_np[y_tr_eval]

    X_val_eval = X_val_all[val_mask]
    y_val_eval = y_val_all[val_mask]
    sw_val_eval = cw_np[y_val_eval]

    # Validation-only model selection across candidate tree depth / learning rate
    candidate_configs = [
        {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 250},
        {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 250},
        {"max_depth": 5, "learning_rate": 0.03, "n_estimators": 300},
    ]

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_clf = None
    best_cfg = None
    best_iteration = 0

    for cfg in candidate_configs:
        clf = XGBClassifier(
            objective="multi:softprob",
            num_class=NUM_CLASSES,
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            eval_metric="mlogloss",
            early_stopping_rounds=25,
            random_state=seed,
            n_jobs=4,
            verbosity=0,
        )
        clf.fit(
            X_tr_eval,
            y_tr_eval,
            sample_weight=sw_tr_eval,
            eval_set=[(X_val_eval, y_val_eval)],
            sample_weight_eval_set=[sw_val_eval],
            verbose=False,
        )
        val_proba = clf.predict_proba(X_val_all)
        val_m = _compute_tabular_cohort_metrics(val_proba, y_val_all, val_mask, "eval_mask")
        vf1 = val_m["f1_score"]
        vloss = val_m["loss"]
        if vf1 > best_val_f1 or (vf1 == best_val_f1 and vloss < best_val_loss):
            best_val_f1 = vf1
            best_val_loss = vloss
            best_clf = clf
            best_cfg = cfg
            best_iteration = int(getattr(clf, "best_iteration", cfg["n_estimators"] - 1)) + 1

    proba_train = best_clf.predict_proba(X_train_all)
    proba_val = best_clf.predict_proba(X_val_all)
    proba_test = best_clf.predict_proba(X_test_all)

    train_cohort = _compute_tabular_cohort_metrics(proba_train, y_train_all, tr_mask, "eval_mask")
    train_static = _compute_tabular_cohort_metrics(proba_train, y_train_all, tr_static_mask, "static_eval_mask")
    train_trans = _compute_tabular_cohort_metrics(proba_train, y_train_all, tr_trans_mask, "transition_eval_mask")

    val_cohort = _compute_tabular_cohort_metrics(proba_val, y_val_all, val_mask, "eval_mask")
    val_static = _compute_tabular_cohort_metrics(proba_val, y_val_all, val_static_mask, "static_eval_mask")
    val_trans = _compute_tabular_cohort_metrics(proba_val, y_val_all, val_trans_mask, "transition_eval_mask")

    test_cohort = _compute_tabular_cohort_metrics(proba_test, y_test_all, test_mask, "eval_mask")
    test_static = _compute_tabular_cohort_metrics(proba_test, y_test_all, test_static_mask, "static_eval_mask")
    test_trans = _compute_tabular_cohort_metrics(proba_test, y_test_all, test_trans_mask, "transition_eval_mask")

    elapsed = round(time.time() - t0, 2)

    if save_model_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_model_path)), exist_ok=True)
        best_clf.save_model(save_model_path)

    meta = {
        "model_id": model_id,
        "input_category": input_category,
        "feature_dim": feature_dim,
        "seed": seed,
        "best_epoch": best_iteration,
        "epochs_completed": best_cfg["n_estimators"],
        "selected_hyperparams": best_cfg,
        "training_time_sec": elapsed,
        "class_weights": {
            "NORMAL": round(float(cw_np[0]), 6),
            "SUSPICIOUS": round(float(cw_np[1]), 6),
            "MULE": round(float(cw_np[2]), 6),
        },
        "training_metrics": {
            "best_epoch": best_iteration,
            "best_val_f1": round(float(best_val_f1), 4),
            "best_val_loss": round(float(best_val_loss), 5),
            "eval_mask_accuracy": train_cohort["accuracy"],
            "eval_mask_f1_score": train_cohort["f1_score"],
            "eval_mask_f1_weighted": train_cohort["f1_weighted"],
            "eval_mask_mule_roc_auc": train_cohort["mule_roc_auc"],
            "eval_mask_mule_pr_auc": train_cohort["mule_pr_auc"],
            "eval_mask_confusion_matrix": train_cohort["confusion_matrix"],
            "eval_mask_per_class": train_cohort["per_class"],
            "static_cohort": train_static,
            "transition_cohort": train_trans,
        },
        "validation_metrics": {
            **val_cohort,
            "static_cohort": val_static,
            "transition_cohort": val_trans,
        },
        "test_metrics": {
            **test_cohort,
            "static_cohort": test_static,
            "transition_cohort": test_trans,
        },
    }

    if save_metadata_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_metadata_path)), exist_ok=True)
        with open(save_metadata_path, "w") as f:
            json.dump(meta, f, indent=2)

    return meta


def _aggregate_seed_metrics(seed_runs: List[Dict[str, Any]], section_key: str, cohort_key: str = None) -> Dict[str, Any]:
    blocks = []
    for run in seed_runs:
        sec = run[section_key]
        blk = sec[cohort_key] if cohort_key else sec
        blocks.append(blk)

    scalar_keys = [
        "loss",
        "accuracy",
        "f1_score",
        "f1_weighted",
        "active_macro_f1",
        "precision",
        "recall",
        "mule_roc_auc",
        "mule_pr_auc",
    ]
    agg: Dict[str, Any] = {}
    for k in scalar_keys:
        vals = [float(b[k]) for b in blocks if b.get(k) is not None]
        if vals:
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{k}_std"] = round(float(np.std(vals, ddof=0)), 4)
        else:
            agg[f"{k}_mean"] = None
            agg[f"{k}_std"] = None

    per_class_agg: Dict[str, Any] = {}
    for cls_name in ("NORMAL", "SUSPICIOUS", "MULE"):
        cls_blocks = [b.get("per_class", {}).get(cls_name, {}) for b in blocks]
        per_class_agg[cls_name] = {}
        for m_key in ("precision", "recall", "f1_score"):
            m_vals = [float(cb[m_key]) for cb in cls_blocks if cb.get(m_key) is not None]
            per_class_agg[cls_name][f"{m_key}_mean"] = round(float(np.mean(m_vals)), 4) if m_vals else 0.0
            per_class_agg[cls_name][f"{m_key}_std"] = round(float(np.std(m_vals, ddof=0)), 4) if m_vals else 0.0
        per_class_agg[cls_name]["support"] = int(cls_blocks[0].get("support", 0)) if cls_blocks else 0

    agg["evaluated_nodes"] = int(blocks[0].get("evaluated_nodes", 0)) if blocks else 0
    agg["per_class"] = per_class_agg
    return agg


BENCHMARK_MODEL_SPECS: List[Dict[str, Any]] = [
    {
        "id": "XGBoost_Node",
        "name": "XGBoost (22 Node Features Only)",
        "family": "TABULAR_BOOSTING",
        "input_category": "NODE_TABULAR_22",
        "uses_graph_topology": False,
        "uses_edge_attr": False,
        "input_description": "22 pre-cutoff node features only (no graph edges, no edge_attr)",
    },
    {
        "id": "XGBoost_Node_Edge",
        "name": "XGBoost (22 Node + 40 Aligned Incident Edge Features)",
        "family": "TABULAR_BOOSTING",
        "input_category": "NODE_PLUS_EDGE_TABULAR_62",
        "uses_graph_topology": False,
        "uses_edge_attr": True,
        "input_description": "22 node features + 40 split-local incoming/outgoing mean & max edge_attr features (62 total)",
    },
    {
        "id": "GCN_3L",
        "name": "GCN (3-Layer + LayerNorm)",
        "family": "GNN_NODE_ONLY",
        "input_category": "NODE_PLUS_TOPOLOGY_GNN_22",
        "uses_graph_topology": True,
        "uses_edge_attr": False,
        "input_description": "22 node features + directed graph edge_index (no edge_attr)",
    },
    {
        "id": "GraphSAGE_3L",
        "name": "GraphSAGE (3-Layer)",
        "family": "GNN_NODE_ONLY",
        "input_category": "NODE_PLUS_TOPOLOGY_GNN_22",
        "uses_graph_topology": True,
        "uses_edge_attr": False,
        "input_description": "22 node features + directed graph edge_index (no edge_attr)",
    },
    {
        "id": "GAT_Static_3L",
        "name": "GAT Static Attention (3-Layer, Heads 4-2-1 + LayerNorm)",
        "family": "GNN_NODE_ONLY",
        "input_category": "NODE_PLUS_TOPOLOGY_GNN_22",
        "uses_graph_topology": True,
        "uses_edge_attr": False,
        "input_description": "22 node features + directed graph edge_index (no edge_attr)",
    },
    {
        "id": "GATv2_V1_NodeOnly",
        "name": "GATv2 V1 (3-Layer Dynamic Attention, BatchNorm, No Edge_Attr)",
        "family": "GNN_NODE_ONLY",
        "input_category": "NODE_PLUS_TOPOLOGY_GNN_22",
        "uses_graph_topology": True,
        "uses_edge_attr": False,
        "input_description": "22 node features + directed graph edge_index (no edge_attr)",
    },
    {
        "id": "EdgeGATv2_V2_NodeOnly",
        "name": "EdgeGATv2 V2 (Node-Only / Zero Edge_Attr — Pure Architecture Comparison)",
        "family": "GNN_NODE_ONLY",
        "input_category": "NODE_PLUS_TOPOLOGY_GNN_22",
        "uses_graph_topology": True,
        "uses_edge_attr": False,
        "input_description": "22 node features + directed graph edge_index + LayerNorm + Residuals (edge_attr zeroed)",
    },
    {
        "id": "EdgeGATv2_V2_Full",
        "name": "EdgeGATv2 V2 (Full 22 Node + 10 Edge Features — Proposed)",
        "family": "GNN_EDGE_AWARE",
        "input_category": "NODE_PLUS_TOPOLOGY_PLUS_EDGE_GNN_22_10",
        "uses_graph_topology": True,
        "uses_edge_attr": True,
        "input_description": "22 node features + directed graph edge_index + 10 edge_attr features in all 3 GATv2Conv layers",
    },
]


def run_c4c_benchmark_suite(
    graph=None,
    seeds: List[int] = SEEDS,
    save_results_path: str = BENCHMARK_RESULTS_PATH_V2,
    artifacts_dir: str = C4C_ARTIFACTS_DIR,
) -> Dict[str, Any]:
    os.makedirs(artifacts_dir, exist_ok=True)
    t_start = time.time()

    if graph is None:
        graph = load_full_transaction_graph()

    print("=" * 82)
    print("  ADSL Stage C-4C — Fair Multi-Model Baseline Benchmark Suite")
    print(f"  Models: {[m['id'] for m in BENCHMARK_MODEL_SPECS]} | Seeds: {seeds}")
    print("=" * 82)

    datasets_by_seed: Dict[int, Dict[str, Any]] = {}
    for s in seeds:
        print(f"[C-4C] Building base temporal dataset for seed={s} (hydrate_risk=True)...")
        datasets_by_seed[s] = build_dataset(
            graph=graph,
            save_scaler_path=None,
            hydrate_risk=True,
            seed=s,
        )

    models_report: Dict[str, Any] = {}

    for spec in BENCHMARK_MODEL_SPECS:
        m_id = spec["id"]
        print(f"\n--- Running {m_id}: {spec['name']} ---")
        print(f"    Category: {spec['input_category']} | {spec['input_description']}")

        seed_runs: List[Dict[str, Any]] = []
        for s in seeds:
            t_run = time.time()
            if m_id == "XGBoost_Node":
                ckpt_path = os.path.join(artifacts_dir, f"c4c_{m_id}_seed{s}.json")
                meta_path = os.path.join(artifacts_dir, f"c4c_{m_id}_seed{s}_meta.json")
                meta = train_and_evaluate_xgboost(
                    dataset=datasets_by_seed[s],
                    use_edge_features=False,
                    seed=s,
                    smoothing_power=0.5,
                    save_model_path=ckpt_path,
                    save_metadata_path=meta_path,
                )
            elif m_id == "XGBoost_Node_Edge":
                ckpt_path = os.path.join(artifacts_dir, f"c4c_{m_id}_seed{s}.json")
                meta_path = os.path.join(artifacts_dir, f"c4c_{m_id}_seed{s}_meta.json")
                meta = train_and_evaluate_xgboost(
                    dataset=datasets_by_seed[s],
                    use_edge_features=True,
                    seed=s,
                    smoothing_power=0.5,
                    save_model_path=ckpt_path,
                    save_metadata_path=meta_path,
                )
            else:
                ckpt_path = os.path.join(artifacts_dir, f"c4c_{m_id}_seed{s}.pt")
                meta_path = os.path.join(artifacts_dir, f"c4c_{m_id}_seed{s}_meta.json")

                _set_reproducible_seed(s)
                custom_mod = None
                model_type_str = "EDGE_GATV2"
                ab_cfg = None

                if m_id == "GCN_3L":
                    custom_mod = GCNMuleDetectorV2Baseline()
                    model_type_str = "GCN_3L"
                elif m_id == "GraphSAGE_3L":
                    model_type_str = "GRAPHSAGE"
                elif m_id == "GAT_Static_3L":
                    custom_mod = GATStaticMuleDetectorV2Baseline()
                    model_type_str = "GAT_STATIC_3L"
                elif m_id == "GATv2_V1_NodeOnly":
                    model_type_str = "GATV2"
                elif m_id == "EdgeGATv2_V2_NodeOnly":
                    model_type_str = "EDGE_GATV2"
                    ab_cfg = ABLATION_CONFIGS["A4"]
                elif m_id == "EdgeGATv2_V2_Full":
                    model_type_str = "EDGE_GATV2"
                    ab_cfg = ABLATION_CONFIGS["A0"]

                meta = train_gnn(
                    graph=None,
                    model_type=model_type_str,
                    epochs=120,
                    patience=18,
                    verbose=False,
                    save_model_path=ckpt_path,
                    save_metadata_path=meta_path,
                    save_scaler_path=None,
                    model_version=f"v2.0.0-c4c-{m_id.lower()}",
                    hydrate_risk=True,
                    smoothing_power=0.5,
                    seed=s,
                    ablation_config=ab_cfg,
                    precomputed_dataset=datasets_by_seed[s],
                    custom_model=custom_mod,
                )

            dur_run = time.time() - t_run
            val_m = meta["validation_metrics"]
            test_m = meta["test_metrics"]
            trans_m = test_m["transition_cohort"]
            static_m = test_m["static_cohort"]

            print(
                f"    [Seed {s}] best_ep={meta['best_epoch']:>3}/{meta['epochs_completed']:>3} ({dur_run:.1f}s) | "
                f"Val F1={val_m['f1_score']:.4f} | Test F1={test_m['f1_score']:.4f} (Acc={test_m['accuracy']:.4f}, "
                f"MULE F1={test_m['per_class']['MULE']['f1_score']:.4f}, PR-AUC={test_m['mule_pr_auc']:.4f}) | "
                f"Static F1={static_m['f1_score']:.4f} | "
                f"Trans Act-F1={trans_m['active_macro_f1']:.4f} (MULE F1={trans_m['per_class']['MULE']['f1_score']:.4f})"
            )

            seed_runs.append({
                "seed": s,
                "checkpoint_path": ckpt_path,
                "metadata_path": meta_path,
                "best_epoch": meta["best_epoch"],
                "epochs_completed": meta["epochs_completed"],
                "training_time_sec": meta["training_time_sec"],
                "class_weights": meta["class_weights"],
                "training_metrics": meta["training_metrics"],
                "validation_metrics": val_m,
                "test_metrics": test_m,
            })

        models_report[m_id] = {
            **spec,
            "seeds": seeds,
            "aggregate": {
                "val_eval_mask": _aggregate_seed_metrics(seed_runs, "validation_metrics", None),
                "val_static_cohort": _aggregate_seed_metrics(seed_runs, "validation_metrics", "static_cohort"),
                "val_transition_cohort": _aggregate_seed_metrics(seed_runs, "validation_metrics", "transition_cohort"),
                "test_eval_mask": _aggregate_seed_metrics(seed_runs, "test_metrics", None),
                "test_static_cohort": _aggregate_seed_metrics(seed_runs, "test_metrics", "static_cohort"),
                "test_transition_cohort": _aggregate_seed_metrics(seed_runs, "test_metrics", "transition_cohort"),
            },
            "seed_runs": seed_runs,
        }

    total_elapsed = round(time.time() - t_start, 2)
    payload = {
        "stage": "C-4C",
        "title": "ADSL Fair Multi-Model Baseline Benchmark Suite",
        "generated_at": datetime.now().isoformat(),
        "total_runtime_sec": total_elapsed,
        "seeds": seeds,
        "model_order": [m["id"] for m in BENCHMARK_MODEL_SPECS],
        "artifacts_dir": artifacts_dir,
        "models": models_report,
    }

    if save_results_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_results_path)), exist_ok=True)
        with open(save_results_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[Saved] Stage C-4C Benchmark Report -> {save_results_path} ({total_elapsed:.1f}s)")

    return payload


if __name__ == "__main__":
    run_c4c_benchmark_suite()
