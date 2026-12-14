"""
Phase 1 & Phase 2 Verification Suite for ADSL IEEE Research Paper.

Executes:
1. Phase 1 Dataset Audit (Live DB graph + 5 independent in-memory simulator data seeds):
   - Nodes, edges, class counts per split, prevalence, cross-bank edge share,
     transition-node counts, and class-prior shift (NORMAL % across train/val/test).
2. Phase 2 Strict C4-C Multi-Model Benchmark (5 data seeds x 3 model seeds = 15 runs/model):
   - IsolationForest, LOF, XGBoost_Node, XGBoost_Node_Edge, XGBoost_Node_Heuristics,
     GCN, GraphSAGE, GAT, EdgeGATv2, Original_ADSL_GATv2, ADSL_OPT.
   - Identical chronological splits, identical 22 node + 10 edge features (where applicable),
     identical validation-only F_1.5 threshold selection.
   - Computes 95% bootstrap CIs, paired significance tests, precision@recall (0.7, 0.8, 0.9),
     recall@precision (0.7, 0.8), exact transition MULE counts, and unified PR-curve plot.
3. Phase 1 Label Circularity Check (A3-C):
   - Removes the 13 node features directly used by generate_labels() and evaluates
     ADSL_OPT, EdgeGATv2, and XGBoost_Node across 5 data seeds x 3 model seeds.

Never modifies PostgreSQL databases or existing V1/V2/V3/OPT model files.
Saves outputs exclusively under paper/results/ and paper/figures/.
"""

import json
import os
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(BACKEND_DIR)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from torch.optim.lr_scheduler import CosineAnnealingLR
from xgboost import XGBClassifier

from adsl_opt.model_opt import BiDirGatedEdgeGATv2
from gnn_detection.config import (
    EDGE_FEATURE_DIM,
    GNN_HYPERPARAMS,
    LABEL_MULE,
    NODE_FEATURE_DIM,
    NUM_CLASSES,
)
from gnn_detection.dataset_builder import build_dataset
from gnn_detection.model import (
    EdgeGATv2MuleDetectorV2,
    GATv2MuleDetector,
    GraphSAGEMuleDetector,
)
from gnn_detection.trainer import _compute_class_weights, _set_reproducible_seed
from gnn_detection_v3.losses_v3 import build_v3_criterion
from gnn_detection_v3.trainer_v3 import _compute_v3_augmented_subgraph_loss
from network_monitoring.graph_engine import TransactionNetworkGraph
from scripts.run_adsl_opt_benchmark import _compute_metrics, _select_mule_theta_on_val
from scripts.run_benchmark_v2 import (
    GATStaticMuleDetectorV2Baseline,
    GCNMuleDetectorV2Baseline,
    extract_aligned_incident_edge_features,
    load_full_transaction_graph,
)
from scripts.run_v3_a3_experiment import (
    A3_CONFIGS,
    apply_a3_mask_to_dataset,
    install_a3_mask_hooks,
)
from simulator.normal_transaction_generator import (
    BANK_NAMES,
    LOCATIONS,
    TX_TYPES,
    NormalTransactionGenerator,
)
from simulator.patterns import NetworkPatternGenerator

RESULTS_DIR = os.path.join(ROOT_DIR, "paper", "results")
FIGURES_DIR = os.path.join(ROOT_DIR, "paper", "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

DATA_SEEDS = [101, 202, 303, 404, 505]
MODEL_SEEDS = [42, 123, 456]


# ── In-Memory Account Manager (mirrors simulator.AccountManager with zero DB writes) ──
class InMemoryAccountManager:
    def __init__(self, seed: int, n_per_bank: int = 600):
        rng = random.Random(seed)
        self._rng = rng
        self.accounts_by_bank: Dict[str, List[dict]] = {b: [] for b in BANK_NAMES}
        self.accounts_by_id: Dict[str, dict] = {}
        self._devices: Dict[str, str] = {}
        for b in BANK_NAMES:
            for i in range(1, n_per_bank + 1):
                acc_id = f"{b}-ACC-{i:04d}"
                is_biz = (i % 6 == 0)
                bal = rng.randint(150000, 1200000) if is_biz else rng.randint(15000, 250000)
                acc = {
                    "account_id": acc_id,
                    "bank": b,
                    "account_type": "BUSINESS" if is_biz else "PERSONAL",
                    "current_balance": bal,
                    "home_location": rng.choice(LOCATIONS),
                }
                self.accounts_by_bank[b].append(acc)
                self.accounts_by_id[acc_id] = acc
                self._devices[acc_id] = f"Mobile:{rng.randint(10, 223)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"

    def get_account_device(self, account_id: str, allow_device_switch: bool = False) -> str:
        if allow_device_switch:
            return f"Desktop:{self._rng.randint(10, 223)}.{self._rng.randint(0, 255)}.{self._rng.randint(0, 255)}.{self._rng.randint(1, 254)}"
        return self._devices.get(account_id, "Mobile:10.0.0.1")

    def get_account_location(self, sender: dict, allow_location_switch: bool = False) -> str:
        if allow_location_switch:
            return self._rng.choice(LOCATIONS)
        return sender.get("home_location", "Chennai")


def generate_synthetic_graph(data_seed: int, n_steps: int = 4500) -> Any:
    """
    Generates an isolated, deterministic multi-bank TransactionNetworkGraph in memory
    using the exact same NormalTransactionGenerator + NetworkPatternGenerator rules.
    Zero PostgreSQL writes.
    """
    random.seed(data_seed)
    np.random.seed(data_seed)

    acc_mgr = InMemoryAccountManager(seed=data_seed, n_per_bank=600)
    normal_gen = NormalTransactionGenerator(acc_mgr.accounts_by_bank, acc_mgr.accounts_by_id)
    pattern_gen = NetworkPatternGenerator(acc_mgr)

    tg = TransactionNetworkGraph()
    for acc_id, acc in acc_mgr.accounts_by_id.items():
        tg.add_account_node(acc_id, acc["bank"])

    sim_time = datetime(2026, 6, 1, 8, 0, 0)
    seen_pairs = set()
    tx_counter = 0

    for step in range(n_steps):
        sim_time += timedelta(seconds=random.randint(12, 65))

        # Trigger connected network patterns periodically (creates realistic mule & transition flows)
        if step % 14 == 0:
            pattern_gen.trigger_pattern_sequence(sim_time)

        # Pop ready pattern steps
        while pattern_gen.has_pending_steps(sim_time):
            p_step = pattern_gen.pop_ready_step(sim_time)
            if p_step is None:
                break
            tx_counter += 1
            tx_id = f"SYN_{data_seed}_{tx_counter:06d}"
            is_new = (p_step.sender_account_id, p_step.receiver_account_id) not in seen_pairs
            seen_pairs.add((p_step.sender_account_id, p_step.receiver_account_id))
            tg.add_transaction_edge({
                "transaction_id": tx_id,
                "sender_account_id": p_step.sender_account_id,
                "receiver_account_id": p_step.receiver_account_id,
                "sender_bank": p_step.sender_bank,
                "receiver_bank": p_step.receiver_bank,
                "amount": float(p_step.amount),
                "transaction_type": p_step.tx_type,
                "transaction_timestamp": p_step.scheduled_time.isoformat(),
                "recipient_is_new": is_new,
                "transaction_status": "COMPLETED",
            })

        # Normal transaction
        s_bank = random.choice(BANK_NAMES)
        r_bank = s_bank if random.random() < 0.55 else random.choice([b for b in BANK_NAMES if b != s_bank])
        s_acc = random.choice(acc_mgr.accounts_by_bank[s_bank])
        r_acc = random.choice(acc_mgr.accounts_by_bank[r_bank])
        if s_acc["account_id"] == r_acc["account_id"]:
            continue
        is_biz = s_acc["account_type"] == "BUSINESS"
        tx_type = random.choice(TX_TYPES)
        amt = normal_gen.generate_amount(tx_type, s_acc["current_balance"], is_business=is_biz)
        tx_counter += 1
        tx_id = f"SYN_{data_seed}_{tx_counter:06d}"
        is_new = (s_acc["account_id"], r_acc["account_id"]) not in seen_pairs
        seen_pairs.add((s_acc["account_id"], r_acc["account_id"]))
        tg.add_transaction_edge({
            "transaction_id": tx_id,
            "sender_account_id": s_acc["account_id"],
            "receiver_account_id": r_acc["account_id"],
            "sender_bank": s_bank,
            "receiver_bank": r_bank,
            "amount": float(amt),
            "transaction_type": tx_type,
            "transaction_timestamp": sim_time.isoformat(),
            "recipient_is_new": is_new,
            "transaction_status": "COMPLETED",
        })

    return tg.graph


def extract_dataset_stats(graph: Any, dataset: Dict[str, Any], name: str) -> Dict[str, Any]:
    """Computes complete Phase 1 dataset audit statistics."""
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()
    cross_bank_edges = 0
    total_txs = 0
    for u, v, d in graph.edges(data=True):
        u_bank = graph.nodes[u].get("bank", "SBI")
        v_bank = graph.nodes[v].get("bank", "SBI")
        if u_bank != v_bank:
            cross_bank_edges += 1
        tx_recs = d.get("tx_records")
        total_txs += len(tx_recs) if isinstance(tx_recs, list) and tx_recs else 1

    splits = {}
    for split_name, dkey in (("train", "train_data"), ("val", "val_data"), ("test", "test_data")):
        d = dataset[dkey]
        y = d.y.cpu().numpy()
        emask = d.eval_mask.cpu().numpy().astype(bool)
        y_eval = y[emask]
        n_eval = int(emask.sum())
        c0 = int((y_eval == 0).sum())
        c1 = int((y_eval == 1).sum())
        c2 = int((y_eval == 2).sum())
        trans_cnt = int(d.transition_eval_mask.sum().item()) if hasattr(d, "transition_eval_mask") else 0
        trans_mule = int(((y == 2) & d.transition_eval_mask.cpu().numpy().astype(bool)).sum()) if hasattr(d, "transition_eval_mask") else 0
        splits[split_name] = {
            "total_nodes": int(d.num_nodes),
            "eval_nodes": n_eval,
            "edges": int(d.edge_index.shape[1]),
            "normal_count": c0,
            "suspicious_count": c1,
            "mule_count": c2,
            "normal_pct": round(100.0 * c0 / max(1, n_eval), 2),
            "suspicious_pct": round(100.0 * c1 / max(1, n_eval), 2),
            "mule_pct": round(100.0 * c2 / max(1, n_eval), 2),
            "transition_nodes": trans_cnt,
            "transition_mule_nodes": trans_mule,
        }

    return {
        "name": name,
        "graph_nodes": n_nodes,
        "graph_directed_edges": n_edges,
        "total_transactions": total_txs,
        "cross_bank_edge_share_pct": round(100.0 * cross_bank_edges / max(1, n_edges), 2),
        "splits": splits,
    }


def _compute_pr_operating_points(y_true_mule: np.ndarray, p_mule: np.ndarray) -> Dict[str, float]:
    prec, rec, _ = precision_recall_curve(y_true_mule, p_mule)
    out = {}
    for r_tgt in (0.70, 0.80, 0.90):
        mask = rec >= r_tgt
        out[f"prec_at_rec_{int(r_tgt*100)}"] = float(np.max(prec[mask])) if np.any(mask) else 0.0
    for p_tgt in (0.70, 0.80):
        mask = prec >= p_tgt
        out[f"rec_at_prec_{int(p_tgt*100)}"] = float(np.max(rec[mask])) if np.any(mask) else 0.0
    return out


def _eval_probs_strict(probs: np.ndarray, val_probs: np.ndarray, val_data: Any, test_data: Any) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    y_val = val_data.y.cpu().numpy()
    v_mask = val_data.eval_mask.cpu().numpy().astype(bool)
    val_sel = _select_mule_theta_on_val(val_probs, y_val, v_mask, beta=1.5)
    theta = val_sel["theta"]

    y_test = test_data.y.cpu().numpy()
    t_mask = test_data.eval_mask.cpu().numpy().astype(bool)
    t_trans = test_data.transition_eval_mask.cpu().numpy().astype(bool)

    m = _compute_metrics(probs, y_test, t_mask, mule_theta=theta)
    m_tr = _compute_metrics(probs, y_test, t_trans, mule_theta=theta) if t_trans.sum() > 0 else {}

    p_mule_eval = probs[t_mask, LABEL_MULE]
    y_mule_eval = (y_test[t_mask] == LABEL_MULE).astype(int)
    op_pts = _compute_pr_operating_points(y_mule_eval, p_mule_eval)

    # Exact transition counts
    if t_trans.sum() > 0:
        ps_tr = probs[t_trans]
        yt_tr = y_test[t_trans]
        yp_tr = np.where(ps_tr[:, LABEL_MULE] >= theta, LABEL_MULE, np.argmax(ps_tr[:, :2], axis=1))
        tr_mule_true = int((yt_tr == LABEL_MULE).sum())
        tr_tp = int(((yp_tr == LABEL_MULE) & (yt_tr == LABEL_MULE)).sum())
        tr_fp = int(((yp_tr == LABEL_MULE) & (yt_tr != LABEL_MULE)).sum())
    else:
        tr_mule_true, tr_tp, tr_fp = 0, 0, 0

    metrics = {
        "theta_val": float(theta),
        "accuracy": float(m["accuracy"]),
        "macro_f1": float(m["f1_score"]),
        "mule_precision": float(m["per_class"]["MULE"]["precision"]),
        "mule_recall": float(m["per_class"]["MULE"]["recall"]),
        "mule_f1": float(m["per_class"]["MULE"]["f1_score"]),
        "roc_auc": float(m["mule_roc_auc"] if m["mule_roc_auc"] is not None else 0.5),
        "pr_auc": float(m["mule_pr_auc"] if m["mule_pr_auc"] is not None else 0.0),
        "transition_macro_f1": float(m_tr.get("active_macro_f1", 0.0)) if m_tr else 0.0,
        "transition_mule_precision": float(m_tr["per_class"]["MULE"]["precision"]) if m_tr else 0.0,
        "transition_mule_recall": float(m_tr["per_class"]["MULE"]["recall"]) if m_tr else 0.0,
        "transition_mule_f1": float(m_tr["per_class"]["MULE"]["f1_score"]) if m_tr else 0.0,
        "transition_mule_count": tr_mule_true,
        "transition_tp_count": tr_tp,
        "transition_fp_count": tr_fp,
        **op_pts,
    }
    return metrics, y_mule_eval, p_mule_eval


def _select_anomaly_theta_on_val(scores_val: np.ndarray, y_val: np.ndarray, v_mask: np.ndarray, beta: float = 1.5) -> float:
    s = scores_val[v_mask]
    yb = (y_val[v_mask] == LABEL_MULE).astype(int)
    best_f, best_t = -1.0, float(np.median(s))
    for q in np.linspace(0.05, 0.95, 91):
        t = float(np.quantile(s, q))
        pred = (s >= t).astype(int)
        tp = int(((pred == 1) & (yb == 1)).sum())
        fp = int(((pred == 1) & (yb == 0)).sum())
        fn = int(((pred == 0) & (yb == 1)).sum())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom = (beta ** 2) * p + r
        fb = (1.0 + beta ** 2) * p * r / denom if denom > 0 else 0.0
        if fb > best_f:
            best_f = fb
            best_t = t
    return best_t


def run_unsupervised_model(kind: str, dataset: Dict[str, Any], seed: int) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    train_data = dataset["train_data"]
    val_data = dataset["val_data"]
    test_data = dataset["test_data"]

    X_tr = train_data.x[train_data.eval_mask].cpu().numpy()
    X_val = val_data.x.cpu().numpy()
    X_te = test_data.x.cpu().numpy()

    if kind == "IsolationForest":
        clf = IsolationForest(n_estimators=200, contamination="auto", random_state=seed)
        clf.fit(X_tr)
        s_val = -clf.score_samples(X_val)
        s_te = -clf.score_samples(X_te)
    elif kind == "LOF":
        clf = LocalOutlierFactor(n_neighbors=min(20, max(5, len(X_tr) // 5)), novelty=True)
        clf.fit(X_tr)
        s_val = -clf.score_samples(X_val)
        s_te = -clf.score_samples(X_te)
    else:
        raise ValueError(kind)

    y_val = val_data.y.cpu().numpy()
    v_mask = val_data.eval_mask.cpu().numpy().astype(bool)
    theta = _select_anomaly_theta_on_val(s_val, y_val, v_mask, beta=1.5)

    y_test = test_data.y.cpu().numpy()
    t_mask = test_data.eval_mask.cpu().numpy().astype(bool)
    t_trans = test_data.transition_eval_mask.cpu().numpy().astype(bool)

    s_eval = s_te[t_mask]
    y_eval_bin = (y_test[t_mask] == LABEL_MULE).astype(int)
    pred_bin = (s_eval >= theta).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_eval_bin, pred_bin, pos_label=1, average="binary", zero_division=0)
    acc = accuracy_score(y_eval_bin, pred_bin)
    macro_f1 = f1_score(y_eval_bin, pred_bin, average="macro", zero_division=0)
    roc = roc_auc_score(y_eval_bin, s_eval) if len(np.unique(y_eval_bin)) > 1 else 0.5
    pr = average_precision_score(y_eval_bin, s_eval) if y_eval_bin.sum() > 0 else 0.0
    op_pts = _compute_pr_operating_points(y_eval_bin, s_eval)

    if t_trans.sum() > 0:
        s_tr = s_te[t_trans]
        y_tr_bin = (y_test[t_trans] == LABEL_MULE).astype(int)
        pred_tr = (s_tr >= theta).astype(int)
        p_tr, r_tr, f1_tr, _ = precision_recall_fscore_support(y_tr_bin, pred_tr, pos_label=1, average="binary", zero_division=0)
        mf1_tr = f1_score(y_tr_bin, pred_tr, average="macro", zero_division=0)
        tr_mule_true = int(y_tr_bin.sum())
        tr_tp = int(((pred_tr == 1) & (y_tr_bin == 1)).sum())
        tr_fp = int(((pred_tr == 1) & (y_tr_bin == 0)).sum())
    else:
        p_tr = r_tr = f1_tr = mf1_tr = 0.0
        tr_mule_true = tr_tp = tr_fp = 0

    return {
        "theta_val": float(theta),
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "mule_precision": float(p),
        "mule_recall": float(r),
        "mule_f1": float(f1),
        "roc_auc": float(roc),
        "pr_auc": float(pr),
        "transition_macro_f1": float(mf1_tr),
        "transition_mule_precision": float(p_tr),
        "transition_mule_recall": float(r_tr),
        "transition_mule_f1": float(f1_tr),
        "transition_mule_count": tr_mule_true,
        "transition_tp_count": tr_tp,
        "transition_fp_count": tr_fp,
        **op_pts,
    }, y_eval_bin, s_eval


def _build_heuristic_features(X: np.ndarray) -> np.ndarray:
    """Appends 4 domain heuristic features from the 22 node features."""
    in_deg = np.maximum(X[:, 2], 0.0)
    out_deg = np.maximum(X[:, 3], 0.0)
    tot_deg = np.maximum(in_deg + out_deg, 1e-6)
    io_ratio = np.minimum(in_deg, out_deg) / tot_deg
    short_dwell_rate = X[:, 7] / tot_deg
    burst_ratio = X[:, 15] / tot_deg
    cross_bank_ratio = X[:, 13] / tot_deg
    return np.column_stack([X, io_ratio, short_dwell_rate, burst_ratio, cross_bank_ratio])


def run_xgboost_model(kind: str, dataset: Dict[str, Any], seed: int, drop_indices: Optional[List[int]] = None) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    train_data = dataset["train_data"]
    val_data = dataset["val_data"]
    test_data = dataset["test_data"]

    def _get_X(d):
        x = d.x.cpu().numpy().copy()
        if drop_indices:
            keep = [i for i in range(x.shape[1]) if i not in drop_indices]
            x = x[:, keep]
            return x
        if kind == "XGBoost_Node":
            return x
        elif kind == "XGBoost_Node_Edge":
            ea = extract_aligned_incident_edge_features(d)
            return np.concatenate([x, ea], axis=1)
        elif kind == "XGBoost_Node_Heuristics":
            return _build_heuristic_features(x)
        raise ValueError(kind)

    X_tr = _get_X(train_data)[train_data.eval_mask.cpu().numpy().astype(bool)]
    y_tr = train_data.y.cpu().numpy()[train_data.eval_mask.cpu().numpy().astype(bool)]
    X_val = _get_X(val_data)
    X_te = _get_X(test_data)

    counts = np.bincount(y_tr, minlength=NUM_CLASSES).astype(float)
    weights = np.where(counts > 0, len(y_tr) / (NUM_CLASSES * np.maximum(counts, 1.0)), 1.0)
    sw = np.array([weights[c] for c in y_tr])

    clf = XGBClassifier(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=seed,
        n_jobs=1,
        eval_metric="mlogloss",
    )
    clf.fit(X_tr, y_tr, sample_weight=sw)
    p_val = clf.predict_proba(X_val)
    p_te = clf.predict_proba(X_te)
    return _eval_probs_strict(p_te, p_val, val_data, test_data)


def train_and_eval_gnn(
    arch_name: str,
    dataset: Dict[str, Any],
    seed: int,
    a3_drop_indices: Optional[List[int]] = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    _set_reproducible_seed(seed)
    train_data = dataset["train_data"]
    val_data = dataset["val_data"]
    test_data = dataset["test_data"]
    aug_subgraphs = dataset.get("aug_data", [])

    hidden_dim = GNN_HYPERPARAMS["hidden_dim"]
    dropout = GNN_HYPERPARAMS["dropout"]

    if arch_name == "GCN":
        model = GCNMuleDetectorV2Baseline(NODE_FEATURE_DIM, hidden_dim, dropout, NUM_CLASSES)
        use_edge_attr = False
    elif arch_name == "GraphSAGE":
        model = GraphSAGEMuleDetector(NODE_FEATURE_DIM, hidden_dim, dropout, NUM_CLASSES)
        use_edge_attr = False
    elif arch_name == "GAT":
        model = GATStaticMuleDetectorV2Baseline(NODE_FEATURE_DIM, hidden_dim, 4, 2, 1, dropout, NUM_CLASSES)
        use_edge_attr = False
    elif arch_name == "Original_ADSL_GATv2":
        model = GATv2MuleDetector(NODE_FEATURE_DIM, hidden_dim, 4, 2, 1, dropout, NUM_CLASSES)
        use_edge_attr = False
    elif arch_name == "EdgeGATv2":
        model = EdgeGATv2MuleDetectorV2(NODE_FEATURE_DIM, EDGE_FEATURE_DIM, hidden_dim, 4, 2, 1, dropout, NUM_CLASSES)
        use_edge_attr = True
    elif arch_name == "ADSL_OPT":
        model = BiDirGatedEdgeGATv2(NODE_FEATURE_DIM, EDGE_FEATURE_DIM, hidden_dim, 16, dropout, NUM_CLASSES, True, True)
        use_edge_attr = True
    else:
        raise ValueError(arch_name)

    if a3_drop_indices:
        install_a3_mask_hooks(model, a3_drop_indices)

    if arch_name == "ADSL_OPT":
        criterion, _ = build_v3_criterion({"type": "focal", "gamma": 1.0, "smoothing_power": 0.35}, train_data.y[train_data.eval_mask], num_classes=NUM_CLASSES)
        lr, wd = 0.0025, 3e-4
    else:
        cw = _compute_class_weights(train_data.y[train_data.eval_mask], num_classes=NUM_CLASSES, smoothing_power=0.5)
        criterion = nn.CrossEntropyLoss(weight=cw)
        lr, wd = GNN_HYPERPARAMS["learning_rate"], GNN_HYPERPARAMS["weight_decay"]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = CosineAnnealingLR(optimizer, T_max=GNN_HYPERPARAMS["epochs"], eta_min=1e-5)

    best_val_f1 = -1.0
    best_state = None
    patience_cnt = 0
    patience_lim = 35
    train_mask = train_data.eval_mask
    val_mask = val_data.eval_mask

    for epoch in range(1, GNN_HYPERPARAMS["epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        if use_edge_attr:
            logits = model(train_data.x, train_data.edge_index, edge_attr=train_data.edge_attr)
        else:
            logits = model(train_data.x, train_data.edge_index)
        loss = criterion(logits[train_mask], train_data.y[train_mask])

        if aug_subgraphs and arch_name in ("EdgeGATv2", "ADSL_OPT"):
            aug_loss, aug_cnt, _ = _compute_v3_augmented_subgraph_loss(model, aug_subgraphs, criterion, torch.device("cpu"))
            if aug_cnt > 0:
                loss = loss + 0.15 * aug_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            if use_edge_attr:
                v_logits = model(val_data.x, val_data.edge_index, edge_attr=val_data.edge_attr)
            else:
                v_logits = model(val_data.x, val_data.edge_index)
            v_preds = v_logits[val_mask].argmax(dim=-1).cpu().numpy()
            v_true = val_data.y[val_mask].cpu().numpy()
            v_mf1 = float(f1_score(v_true, v_preds, average="macro", zero_division=0))

        if v_mf1 > best_val_f1:
            best_val_f1 = v_mf1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience_lim:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        if use_edge_attr:
            p_val = F.softmax(model(val_data.x, val_data.edge_index, edge_attr=val_data.edge_attr), dim=-1).cpu().numpy()
            p_te = F.softmax(model(test_data.x, test_data.edge_index, edge_attr=test_data.edge_attr), dim=-1).cpu().numpy()
        else:
            p_val = F.softmax(model(val_data.x, val_data.edge_index), dim=-1).cpu().numpy()
            p_te = F.softmax(model(test_data.x, test_data.edge_index), dim=-1).cpu().numpy()

    return _eval_probs_strict(p_te, p_val, val_data, test_data)


def bootstrap_ci(y_true: np.ndarray, p_score: np.ndarray, fn, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ps = p_score[idx]
        if len(np.unique(yt)) < 2:
            continue
        vals.append(float(fn(yt, ps)))
    if not vals:
        return 0.0, 0.0, 0.0
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    t0 = time.time()
    print("=== Phase 1: Dataset Audit ===")
    db_graph = load_full_transaction_graph()
    db_ds = build_dataset(graph=db_graph, save_scaler_path=None, hydrate_risk=True)
    db_audit = extract_dataset_stats(db_graph, db_ds, "Live_DB_Graph")

    synth_datasets: Dict[int, Dict[str, Any]] = {}
    synth_audits: List[Dict[str, Any]] = []
    for ds_seed in DATA_SEEDS:
        g = generate_synthetic_graph(ds_seed, n_steps=2800)
        ds = build_dataset(graph=g, save_scaler_path=None, hydrate_risk=False, seed=ds_seed)
        synth_datasets[ds_seed] = ds
        synth_audits.append(extract_dataset_stats(g, ds, f"Synth_Seed_{ds_seed}"))

    # Aggregate 5-seed dataset audit
    agg_audit = {
        "graph_nodes_mean": float(np.mean([a["graph_nodes"] for a in synth_audits])),
        "graph_edges_mean": float(np.mean([a["graph_directed_edges"] for a in synth_audits])),
        "total_transactions_mean": float(np.mean([a["total_transactions"] for a in synth_audits])),
        "cross_bank_edge_share_pct_mean": float(np.mean([a["cross_bank_edge_share_pct"] for a in synth_audits])),
        "cross_bank_edge_share_pct_std": float(np.std([a["cross_bank_edge_share_pct"] for a in synth_audits], ddof=1)),
        "splits": {},
    }
    for sp in ("train", "val", "test"):
        agg_audit["splits"][sp] = {}
        for k in ("eval_nodes", "edges", "normal_count", "suspicious_count", "mule_count", "normal_pct", "mule_pct", "transition_nodes", "transition_mule_nodes"):
            vals = [a["splits"][sp][k] for a in synth_audits]
            agg_audit["splits"][sp][f"{k}_mean"] = round(float(np.mean(vals)), 2)
            agg_audit["splits"][sp][f"{k}_std"] = round(float(np.std(vals, ddof=1)), 2)

    with open(os.path.join(RESULTS_DIR, "phase1_dataset_audit.json"), "w") as f:
        json.dump({"live_db": db_audit, "synthetic_5_seeds": synth_audits, "synthetic_aggregate": agg_audit}, f, indent=2)
    print(f"Saved phase1_dataset_audit.json ({time.time() - t0:.1f}s)")

    print("=== Phase 2: 5 Data Seeds x 3 Model Seeds Benchmark ===")
    models_to_run = [
        ("IsolationForest", "unsup"),
        ("LOF", "unsup"),
        ("XGBoost_Node", "xgb"),
        ("XGBoost_Node_Edge", "xgb"),
        ("XGBoost_Node_Heuristics", "xgb"),
        ("GCN", "gnn"),
        ("GraphSAGE", "gnn"),
        ("GAT", "gnn"),
        ("EdgeGATv2", "gnn"),
        ("Original_ADSL_GATv2", "gnn"),
        ("ADSL_OPT", "gnn"),
    ]

    raw_runs: Dict[str, List[Dict[str, Any]]] = {m: [] for m, _ in models_to_run}
    pooled_preds: Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]] = {m: ([], []) for m, _ in models_to_run}

    for ds_seed in DATA_SEEDS:
        ds = synth_datasets[ds_seed]
        for m_name, m_kind in models_to_run:
            seeds_iter = [MODEL_SEEDS[0]] if m_kind == "unsup" else MODEL_SEEDS
            for m_seed in seeds_iter:
                if m_kind == "unsup":
                    met, yt, ps = run_unsupervised_model(m_name, ds, m_seed)
                elif m_kind == "xgb":
                    met, yt, ps = run_xgboost_model(m_name, ds, m_seed)
                else:
                    met, yt, ps = train_and_eval_gnn(m_name, ds, m_seed)
                met["data_seed"] = ds_seed
                met["model_seed"] = m_seed
                raw_runs[m_name].append(met)
                pooled_preds[m_name][0].append(yt)
                pooled_preds[m_name][1].append(ps)
        print(f"  Completed data_seed={ds_seed} ({time.time() - t0:.1f}s)")

    summary_models: Dict[str, Any] = {}
    metric_keys = [
        "accuracy", "macro_f1", "mule_precision", "mule_recall", "mule_f1",
        "roc_auc", "pr_auc", "transition_macro_f1", "transition_mule_precision",
        "transition_mule_recall", "transition_mule_f1",
        "prec_at_rec_70", "prec_at_rec_80", "prec_at_rec_90",
        "rec_at_prec_70", "rec_at_prec_80",
    ]

    for m_name, _ in models_to_run:
        runs = raw_runs[m_name]
        agg = {"n_runs": len(runs)}
        for k in metric_keys:
            vals = [r[k] for r in runs]
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
        agg["transition_mule_count_total"] = int(sum(r["transition_mule_count"] for r in runs))
        agg["transition_tp_total"] = int(sum(r["transition_tp_count"] for r in runs))
        agg["transition_fp_total"] = int(sum(r["transition_fp_count"] for r in runs))

        yt_all = np.concatenate(pooled_preds[m_name][0])
        ps_all = np.concatenate(pooled_preds[m_name][1])
        roc_m, roc_lo, roc_hi = bootstrap_ci(yt_all, ps_all, roc_auc_score, n_boot=1000, seed=42)
        pr_m, pr_lo, pr_hi = bootstrap_ci(yt_all, ps_all, average_precision_score, n_boot=1000, seed=42)
        agg["bootstrap_ci_95"] = {
            "roc_auc": [round(roc_m, 4), round(roc_lo, 4), round(roc_hi, 4)],
            "pr_auc": [round(pr_m, 4), round(pr_lo, 4), round(pr_hi, 4)],
        }
        summary_models[m_name] = agg

    # Paired significance tests (ADSL_OPT vs baselines across the 15 paired runs)
    sig_tests = {}
    opt_runs = raw_runs["ADSL_OPT"]
    for comp in ("XGBoost_Node_Edge", "XGBoost_Node", "GraphSAGE", "EdgeGATv2", "Original_ADSL_GATv2"):
        comp_runs = raw_runs[comp]
        sig_tests[f"ADSL_OPT_vs_{comp}"] = {}
        for k in ("mule_recall", "mule_f1", "macro_f1", "pr_auc", "roc_auc"):
            a = np.array([r[k] for r in opt_runs])
            b = np.array([r[k] for r in comp_runs])
            diff = a - b
            t_stat, t_p = stats.ttest_rel(a, b)
            try:
                w_stat, w_p = stats.wilcoxon(diff)
            except Exception:
                w_stat, w_p = 0.0, 1.0
            sig_tests[f"ADSL_OPT_vs_{comp}"][k] = {
                "mean_diff": round(float(np.mean(diff)), 4),
                "t_stat": round(float(t_stat), 4) if np.isfinite(t_stat) else 0.0,
                "t_pvalue": float(t_p) if np.isfinite(t_p) else 1.0,
                "wilcoxon_pvalue": float(w_p),
            }

    # Plot unified threshold-free PR curves
    plt.figure(figsize=(8.5, 6.2), dpi=200)
    plot_models = [
        ("ADSL_OPT", "#D62728", "-", 2.4),
        ("EdgeGATv2", "#1F77B4", "--", 1.8),
        ("Original_ADSL_GATv2", "#9467BD", "-.", 1.6),
        ("GraphSAGE", "#2CA02C", ":", 1.8),
        ("XGBoost_Node_Edge", "#FF7F0E", "-", 1.8),
        ("XGBoost_Node", "#8C564B", "--", 1.5),
        ("GCN", "#7F7F7F", ":", 1.4),
    ]
    for m_name, col, ls, lw in plot_models:
        yt_all = np.concatenate(pooled_preds[m_name][0])
        ps_all = np.concatenate(pooled_preds[m_name][1])
        prec, rec, _ = precision_recall_curve(yt_all, ps_all)
        ap = average_precision_score(yt_all, ps_all)
        plt.plot(rec, prec, label=f"{m_name} (AP={ap:.3f})", color=col, linestyle=ls, linewidth=lw)
    plt.xlabel("MULE Recall", fontsize=11)
    plt.ylabel("MULE Precision", fontsize=11)
    plt.title("Threshold-Free Precision-Recall Curves (5 Data Seeds x 3 Model Seeds)", fontsize=12)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.02])
    plt.grid(alpha=0.3)
    plt.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    pr_plot_path = os.path.join(FIGURES_DIR, "pr_curves.png")
    plt.savefig(pr_plot_path)
    plt.close()

    # Label Circularity Check (A3-C: drop 13 topology node features)
    print("=== Phase 1b: Label Circularity Check (A3-C) ===")
    a3c_drop = A3_CONFIGS["A3-C"]["drop_node_indices"]
    circularity_results: Dict[str, Any] = {}
    for m_name, m_kind in (("ADSL_OPT", "gnn"), ("EdgeGATv2", "gnn"), ("XGBoost_Node", "xgb")):
        c_runs = []
        for ds_seed in DATA_SEEDS:
            masked_ds = apply_a3_mask_to_dataset(synth_datasets[ds_seed], a3c_drop)
            for m_seed in MODEL_SEEDS:
                if m_kind == "xgb":
                    met, _, _ = run_xgboost_model(m_name, synth_datasets[ds_seed], m_seed, drop_indices=a3c_drop)
                else:
                    met, _, _ = train_and_eval_gnn(m_name, masked_ds, m_seed, a3_drop_indices=a3c_drop)
                c_runs.append(met)
        circularity_results[m_name] = {
            k: round(float(np.mean([r[k] for r in c_runs])), 4)
            for k in ("macro_f1", "mule_precision", "mule_recall", "mule_f1", "roc_auc", "pr_auc")
        }
        for k in ("macro_f1", "mule_f1", "pr_auc"):
            circularity_results[m_name][f"{k}_std"] = round(float(np.std([r[k] for r in c_runs], ddof=1)), 4)

    out_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_seeds": DATA_SEEDS,
        "model_seeds": MODEL_SEEDS,
        "models": summary_models,
        "significance_tests": sig_tests,
        "label_circularity_a3c": {
            "dropped_node_indices": a3c_drop,
            "dropped_node_names": A3_CONFIGS["A3-C"]["drop_node_names"],
            "results": circularity_results,
        },
        "raw_runs": raw_runs,
    }
    with open(os.path.join(RESULTS_DIR, "phase2_benchmark_5x3.json"), "w") as f:
        json.dump(out_payload, f, indent=2)
    print(f"All Phase 1 & Phase 2 checks complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
