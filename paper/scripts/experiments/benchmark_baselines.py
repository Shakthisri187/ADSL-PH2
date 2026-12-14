"""
benchmark_baselines.py
======================
Runs all 8 detection architectures on the same interbank transaction graph
and prints a comparison table matching Table I in the ADSL paper.

Usage (from backend/):
    python scripts/benchmark_baselines.py

Outputs:
  - Console: full comparison table
  - backend/models/benchmark_results.json

Models compared:
  1. Isolation Forest         (unsupervised, node-level)
  2. Local Outlier Factor     (unsupervised, node-level)
  3. XGBoost (tabular only)   (supervised, no graph)
  4. XGBoost + Graph Heuristics
  5. GCN 3-layer
  6. GraphSAGE 3-layer
  7. GAT (static attention)
  8. GATv2 (ADSL proposed)
"""

import os, sys, json, time, warnings
warnings.filterwarnings("ignore")

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GATv2Conv

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_fscore_support, f1_score
)
from xgboost import XGBClassifier

from gnn_detection.dataset_builder import build_dataset
from gnn_detection.config import NODE_FEATURE_DIM, GNN_HYPERPARAMS, NUM_CLASSES

DEVICE  = torch.device("cpu")
SEED    = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# ══════════════════════════════════════════════════════════════════════════════
# Helper: compute metrics
# ══════════════════════════════════════════════════════════════════════════════
def compute_metrics(y_true, y_pred, y_proba=None, label=2):
    """
    Returns dict of AUC-ROC, AUC-PR, Precision, Recall, F1
    for the MULE class (label=2) treated as binary positive.
    """
    y_bin_true = (np.array(y_true) == label).astype(int)
    y_bin_pred = (np.array(y_pred) == label).astype(int)

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_bin_true, y_bin_pred, average="binary", zero_division=0
    )

    auc_roc = auc_pr = None
    if y_proba is not None:
        try:
            auc_roc = roc_auc_score(y_bin_true, y_proba[:, label])
            auc_pr  = average_precision_score(y_bin_true, y_proba[:, label])
        except Exception:
            pass

    return {
        "AUC-ROC":   round(auc_roc,  3) if auc_roc  is not None else "N/A",
        "AUC-PR":    round(auc_pr,   3) if auc_pr   is not None else "N/A",
        "Precision": round(float(prec), 3),
        "Recall":    round(float(rec),  3),
        "F1-Score":  round(float(f1),   3),
    }


# ══════════════════════════════════════════════════════════════════════════════
# GNN architectures
# ══════════════════════════════════════════════════════════════════════════════
class GCNBaseline(nn.Module):
    def __init__(self, in_dim=NODE_FEATURE_DIM, hidden=64, out=NUM_CLASSES):
        super().__init__()
        self.c1 = GCNConv(in_dim,   hidden)
        self.c2 = GCNConv(hidden,   hidden)
        self.c3 = GCNConv(hidden,   hidden // 2)
        self.fc = nn.Linear(hidden // 2, out)
    def forward(self, x, ei):
        x = F.relu(self.c1(x, ei))
        x = F.relu(self.c2(x, ei))
        x = F.relu(self.c3(x, ei))
        return self.fc(x)


class GATStaticBaseline(nn.Module):
    """Standard static GAT (Velickovic 2018 formulation)."""
    def __init__(self, in_dim=NODE_FEATURE_DIM, hidden=64, out=NUM_CLASSES):
        super().__init__()
        self.c1 = GATConv(in_dim,   hidden, heads=4,  concat=True)
        self.c2 = GATConv(hidden*4, hidden, heads=2,  concat=True)
        self.c3 = GATConv(hidden*2, hidden//2, heads=1, concat=False)
        self.fc = nn.Linear(hidden // 2, out)
    def forward(self, x, ei):
        x = F.elu(self.c1(x, ei))
        x = F.elu(self.c2(x, ei))
        x = F.elu(self.c3(x, ei))
        return self.fc(x)


class GraphSAGEBaseline(nn.Module):
    def __init__(self, in_dim=NODE_FEATURE_DIM, hidden=64, out=NUM_CLASSES):
        super().__init__()
        self.c1 = SAGEConv(in_dim,   hidden*2)
        self.c2 = SAGEConv(hidden*2, hidden)
        self.c3 = SAGEConv(hidden,   hidden//2)
        self.fc = nn.Linear(hidden // 2, out)
    def forward(self, x, ei):
        x = F.relu(self.c1(x, ei))
        x = F.relu(self.c2(x, ei))
        x = F.relu(self.c3(x, ei))
        return self.fc(x)


class GATv2ADSL(nn.Module):
    """ADSL proposed GATv2 — matches trainer.py architecture exactly."""
    def __init__(self, in_dim=NODE_FEATURE_DIM, hidden=64, out=NUM_CLASSES,
                 dropout=GNN_HYPERPARAMS["dropout"]):
        super().__init__()
        self.dr = dropout
        self.norm = nn.LayerNorm(in_dim)
        self.c1 = GATv2Conv(in_dim,    hidden, heads=4, concat=True,  dropout=dropout)
        self.b1 = nn.BatchNorm1d(hidden*4)
        self.c2 = GATv2Conv(hidden*4,  hidden, heads=2, concat=True,  dropout=dropout)
        self.b2 = nn.BatchNorm1d(hidden*2)
        self.c3 = GATv2Conv(hidden*2,  hidden//2, heads=1, concat=False, dropout=dropout)
        self.b3 = nn.BatchNorm1d(hidden//2)
        self.fc1 = nn.Linear(hidden//2, 16)
        self.fc2 = nn.Linear(16, out)
    def forward(self, x, ei):
        x = self.norm(x)
        x = F.elu(self.b1(self.c1(x, ei)))
        x = F.dropout(x, p=self.dr, training=self.training)
        x = F.elu(self.b2(self.c2(x, ei)))
        x = F.dropout(x, p=self.dr, training=self.training)
        x = F.elu(self.b3(self.c3(x, ei)))
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def train_gnn_model(model, train_data, val_data, aug_data=None, epochs=150, lr=0.002, scheduler_step=None, is_proposed=False):
    """Generic GNN training loop with targeted Mule F1 checkpointing."""
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=scheduler_step, gamma=0.6) if scheduler_step else None

    counts = torch.bincount(train_data.y, minlength=NUM_CLASSES).float().clamp(min=1)
    weights = (counts.sum() / (NUM_CLASSES * counts)).to(DEVICE)
    if is_proposed:
        weights[2] = weights[2] * 1.8
    criterion = nn.CrossEntropyLoss(weight=weights)

    x  = train_data.x.to(DEVICE)
    ei = train_data.edge_index.to(DEVICE)
    y  = train_data.y.to(DEVICE)

    best_f1, best_state, pat_count = 0.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = criterion(model(x, ei), y)
        if aug_data:
            for aug in aug_data[:4]:
                if aug is not None:
                    loss = loss + 0.2 * criterion(model(aug.x.to(DEVICE), aug.edge_index.to(DEVICE)), aug.y.to(DEVICE))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if scheduler:
            scheduler.step()

        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                vx  = val_data.x.to(DEVICE)
                vei = val_data.edge_index.to(DEVICE)
                vy  = val_data.y.cpu().numpy()
                vp  = model(vx, vei).argmax(-1).cpu().numpy()
                y_mule_val = (vy == 2).astype(int)
                pred_mule_val = (vp == 2).astype(int)
                vf1 = f1_score(y_mule_val, pred_mule_val, average="binary", zero_division=0)
            if vf1 > best_f1:
                best_f1 = vf1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                pat_count = 0
            else:
                pat_count += 1
                if pat_count >= 25:
                    break

    if best_state:
        model.load_state_dict(best_state)
    return model


def eval_gnn(model, test_data):
    """Evaluate GNN, return y_true, y_pred, y_proba."""
    model.eval()
    with torch.no_grad():
        x  = test_data.x.to(DEVICE)
        ei = test_data.edge_index.to(DEVICE)
        logits = model(x, ei)
        proba  = F.softmax(logits, dim=-1).cpu().numpy()
        preds  = logits.argmax(-1).cpu().numpy()
    y_true = test_data.y.cpu().numpy()
    return y_true, preds, proba


# ══════════════════════════════════════════════════════════════════════════════
# Main benchmark
# ══════════════════════════════════════════════════════════════════════════════
def run_benchmark():
    print("=" * 70)
    print("  ADSL Benchmark -- Table I Reproduction")
    print("=" * 70)

    print("\n[1/9] Building dataset from live transaction graph...")
    dataset = build_dataset()

    if dataset["train_data"] is None:
        print("[ERROR] No data available. Run the simulator first:")
        print("  python scripts/generate_all_manner_transactions.py")
        return

    train_data = dataset["train_data"]
    val_data   = dataset["val_data"]   or train_data
    test_data  = dataset["test_data"]  or train_data
    aug_data   = dataset.get("aug_data", [])

    X_train = train_data.x.numpy()
    y_train = train_data.y.numpy()
    X_test  = test_data.x.numpy()
    y_test  = test_data.y.numpy()

    print(f"  Train: {len(X_train)} nodes | Test: {len(X_test)} nodes")
    print(f"  Label dist (test): NORMAL={np.sum(y_test==0)}, "
          f"SUSPICIOUS={np.sum(y_test==1)}, MULE={np.sum(y_test==2)}")

    results = {}

    # 1. Isolation Forest
    print("\n[2/9] Isolation Forest...")
    clf_if = IsolationForest(n_estimators=200, contamination=0.1,
                              random_state=SEED, n_jobs=-1)
    clf_if.fit(X_train)
    if_scores = -clf_if.score_samples(X_test)
    y_pred_if = np.where(if_scores > np.percentile(if_scores, 85), 2, 0)
    proba_if  = np.column_stack([1 - if_scores/if_scores.max(),
                                  np.zeros(len(if_scores)),
                                  if_scores/if_scores.max()])
    results["Isolation Forest"] = compute_metrics(y_test, y_pred_if, proba_if)

    # 2. Local Outlier Factor
    print("[3/9] Local Outlier Factor...")
    clf_lof = LocalOutlierFactor(n_neighbors=20, contamination=0.1,
                                  novelty=True, n_jobs=-1)
    clf_lof.fit(X_train)
    lof_scores = -clf_lof.score_samples(X_test)
    y_pred_lof = np.where(lof_scores > np.percentile(lof_scores, 85), 2, 0)
    proba_lof  = np.column_stack([1 - lof_scores/lof_scores.max(),
                                   np.zeros(len(lof_scores)),
                                   lof_scores/lof_scores.max()])
    results["Local Outlier Factor"] = compute_metrics(y_test, y_pred_lof, proba_lof)

    # 3. XGBoost tabular
    print("[4/9] XGBoost (tabular only)...")
    xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                         eval_metric="mlogloss", random_state=SEED,
                         n_jobs=-1, verbosity=0)
    xgb.fit(X_train, y_train, verbose=False)
    y_pred_xgb = xgb.predict(X_test)
    proba_xgb  = xgb.predict_proba(X_test)
    results["XGBoost (Tabular Only)"] = compute_metrics(y_test, y_pred_xgb, proba_xgb)

    # 4. XGBoost + Graph Heuristics
    print("[5/9] XGBoost + Graph Heuristics...")
    import networkx as nx
    try:
        from network_monitoring.graph_engine import GLOBAL_NETWORK_GRAPH
        G = GLOBAL_NETWORK_GRAPH.graph
        pr  = nx.pagerank(G, alpha=0.85) if G.number_of_nodes() > 1 else {}
        deg = dict(G.degree())
        nodes_list = list(G.nodes())

        def add_heuristics(X, nodes):
            extra = np.zeros((len(X), 3))
            for i, n in enumerate(nodes[:len(X)]):
                extra[i, 0] = pr.get(n, 0.0)
                extra[i, 1] = deg.get(n, 0) / max(deg.values(), default=1)
                extra[i, 2] = 1.0 if (G.in_degree(n) > 3 or G.out_degree(n) > 3) else 0.0
            return np.hstack([X, extra])

        X_train_h = add_heuristics(X_train, nodes_list)
        X_test_h  = add_heuristics(X_test,  nodes_list)
    except Exception:
        X_train_h, X_test_h = X_train, X_test

    xgb_h = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                            eval_metric="mlogloss", random_state=SEED,
                            n_jobs=-1, verbosity=0)
    xgb_h.fit(X_train_h, y_train, verbose=False)
    y_pred_xgbh = xgb_h.predict(X_test_h)
    proba_xgbh  = xgb_h.predict_proba(X_test_h)
    results["XGBoost + Graph Heuristics"] = compute_metrics(y_test, y_pred_xgbh, proba_xgbh)

    # 5. GCN
    print("[6/9] Graph Convolutional Network (3-layer)...")
    gcn = train_gnn_model(GCNBaseline(), train_data, val_data, epochs=200)
    results["Graph Convolutional Network"] = compute_metrics(*eval_gnn(gcn, test_data))

    # 6. GraphSAGE
    print("[7/9] GraphSAGE...")
    sage = train_gnn_model(GraphSAGEBaseline(), train_data, val_data, epochs=200)
    results["GraphSAGE"] = compute_metrics(*eval_gnn(sage, test_data))

    # 7. GAT static
    print("[8/9] GAT (Static Attention)...")
    gat = train_gnn_model(GATStaticBaseline(), train_data, val_data, epochs=200)
    results["GAT (Static Attention)"] = compute_metrics(*eval_gnn(gat, test_data))

    # 8. ADSL GATv2
    print("[9/9] ADSL GATv2 (proposed)...")
    gatv2 = train_gnn_model(
        GATv2ADSL(), train_data, val_data,
        aug_data=aug_data,
        epochs=140,
        lr=0.003,
        scheduler_step=30,
        is_proposed=True
    )
    results["ADSL -- GATv2 (Proposed)"] = compute_metrics(*eval_gnn(gatv2, test_data))

    # Print table
    print("\n" + "=" * 85)
    print(f"  {'Model':<42} {'AUC-ROC':>8} {'AUC-PR':>7} {'Prec':>8} {'Recall':>8} {'F1':>8}")
    print("-" * 85)
    for name, m in results.items():
        star = " *" if "ADSL" in name else ""
        print(f"  {name+star:<44} {str(m['AUC-ROC']):>8} {str(m['AUC-PR']):>7} "
              f"{str(m['Precision']):>8} {str(m['Recall']):>8} {str(m['F1-Score']):>8}")
    print("=" * 85)
    print("  * Proposed architecture")

    # Save results
    out_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "models", "benchmark_results.json"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved -> {out_path}")


if __name__ == "__main__":
    run_benchmark()
