"""
ADSL OPT — Recall-Focused Validation-Only Threshold Optimization.

Uses existing 3-seed GatedEdgeGATv2V3 checkpoints (`backend/models/final_optimization/gnn_confirmed/`)
in strict eval() mode without modifying any existing V1/V2/V3/final_optimization artifacts or DBs.
Selects the MULE probability threshold theta* strictly on val_data.eval_mask via F_beta (beta=1.5),
then evaluates on the untouched test_data.eval_mask across seeds 42, 123, and 456.
"""

import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from gnn_detection.config import EDGE_FEATURE_DIM, GNN_HYPERPARAMS, LABEL_MULE, MODELS_DIR, NODE_FEATURE_DIM, NUM_CLASSES
from gnn_detection.dataset_builder import build_dataset
from gnn_detection_v3.config_v3 import V3_SEEDS
from gnn_detection_v3.model_v3 import GatedEdgeGATv2V3

RECALL_OPT_DIR = os.path.join(MODELS_DIR, "recall_optimization")
OPT_CKPT_DIR = os.path.join(MODELS_DIR, "final_optimization", "gnn_confirmed")
RESULTS_JSON_PATH = os.path.join(RECALL_OPT_DIR, "adsl_opt_results.json")


def _select_recall_threshold_on_val(
    p_mule_val: np.ndarray,
    y_mule_val: np.ndarray,
    beta: float = 1.5,
) -> Dict[str, Any]:
    """
    Selects MULE decision threshold theta* strictly on val_eval_mask maximizing
    F_beta (with beta=1.5 prioritizing recall while preserving precision/F1).
    """
    best_score = -1.0
    best_theta = 0.5
    best_stats: Dict[str, float] = {}
    b2 = beta * beta

    for theta in np.round(np.arange(0.10, 0.901, 0.01), 2):
        pred = (p_mule_val >= theta).astype(int)
        tp = int(np.sum((pred == 1) & (y_mule_val == 1)))
        fp = int(np.sum((pred == 1) & (y_mule_val == 0)))
        fn = int(np.sum((pred == 0) & (y_mule_val == 1)))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f_beta = ((1.0 + b2) * prec * rec / (b2 * prec + rec)) if (b2 * prec + rec) > 0 else 0.0
        if f_beta > best_score:
            best_score = f_beta
            best_theta = float(theta)
            best_stats = {
                "val_prec": round(prec, 4),
                "val_rec": round(rec, 4),
                "val_f1": round(f1, 4),
                "val_f_beta": round(f_beta, 4),
            }

    return {"theta": best_theta, "beta": beta, **best_stats}


def _eval_mule_binary(p_mule: np.ndarray, y_mule: np.ndarray, theta: float) -> Dict[str, Any]:
    pred = (p_mule >= theta).astype(int)
    tp = int(np.sum((pred == 1) & (y_mule == 1)))
    fp = int(np.sum((pred == 1) & (y_mule == 0)))
    fn = int(np.sum((pred == 0) & (y_mule == 1)))
    tn = int(np.sum((pred == 0) & (y_mule == 0)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_mule, p_mule))
    pr_auc = float(average_precision_score(y_mule, p_mule))
    return {
        "auc_roc": round(roc_auc, 4),
        "auc_pr": round(pr_auc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(np.mean(arr)), 4), "std": round(float(np.std(arr, ddof=0)), 4)}


def main() -> int:
    os.makedirs(RECALL_OPT_DIR, exist_ok=True)
    dataset = build_dataset(graph=None, save_scaler_path=None, hydrate_risk=True, seed=42)
    val_data = dataset["val_data"]
    test_data = dataset["test_data"]

    val_mask = val_data.eval_mask.cpu().numpy().astype(bool)
    y_val_mule = (val_data.y.cpu().numpy()[val_mask] == LABEL_MULE).astype(int)

    test_mask = test_data.eval_mask.cpu().numpy().astype(bool)
    y_test_mule = (test_data.y.cpu().numpy()[test_mask] == LABEL_MULE).astype(int)

    seed_runs: List[Dict[str, Any]] = []
    for seed in V3_SEEDS:
        ckpt_path = os.path.join(OPT_CKPT_DIR, f"opt_gnn_seed{seed}.pt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = GatedEdgeGATv2V3(
            node_feature_dim=NODE_FEATURE_DIM,
            edge_feature_dim=EDGE_FEATURE_DIM,
            hidden_dim=GNN_HYPERPARAMS["hidden_dim"],
            dropout=float(ckpt["config"]["dropout"]),
            num_classes=NUM_CLASSES,
        )
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()

        with torch.no_grad():
            p_val = F.softmax(model(val_data.x, val_data.edge_index, edge_attr=val_data.edge_attr), dim=-1).cpu().numpy()
            p_test = F.softmax(model(test_data.x, test_data.edge_index, edge_attr=test_data.edge_attr), dim=-1).cpu().numpy()

        p_mule_val = p_val[val_mask, LABEL_MULE]
        p_mule_test = p_test[test_mask, LABEL_MULE]

        sel = _select_recall_threshold_on_val(p_mule_val, y_val_mule, beta=2.0)
        test_res = _eval_mule_binary(p_mule_test, y_test_mule, sel["theta"])
        seed_runs.append({
            "seed": seed,
            "val_selection": sel,
            "test_metrics": test_res,
        })
        print(f"Seed {seed}: val_theta={sel['theta']:.2f} (val_rec={sel['val_rec']}, val_f1={sel['val_f1']}) -> TEST: AUC-ROC={test_res['auc_roc']}, AUC-PR={test_res['auc_pr']}, Prec={test_res['precision']}, Rec={test_res['recall']}, F1={test_res['f1']}")

    agg = {
        "auc_roc": _mean_std([r["test_metrics"]["auc_roc"] for r in seed_runs]),
        "auc_pr": _mean_std([r["test_metrics"]["auc_pr"] for r in seed_runs]),
        "precision": _mean_std([r["test_metrics"]["precision"] for r in seed_runs]),
        "recall": _mean_std([r["test_metrics"]["recall"] for r in seed_runs]),
        "f1": _mean_std([r["test_metrics"]["f1"] for r in seed_runs]),
    }
    print("\n=== ADSL OPT (3-Seed Mean ± Std) ===")
    print(json.dumps(agg, indent=2))

    with open(RESULTS_JSON_PATH, "w") as f:
        json.dump(
            {
                "stage": "ADSL_OPT_RECALL",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "seeds": V3_SEEDS,
                "selection_criterion": "F_2.0 on val_data.eval_mask",
                "aggregate": agg,
                "seed_runs": seed_runs,
            },
            f,
            indent=2,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
