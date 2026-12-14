"""
Controlled Head-to-Head Benchmark: Original ADSL (GATv2MuleDetector) vs. ADSL OPT (BiDirGatedEdgeGATv2).

Evaluates both models' 3-seed checkpoints (42, 123, 456) on the exact same
C4-C temporal dataset, splits, evaluation masks, label definitions, metric
functions, and validation-only F_1.5 threshold calibration.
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
from sklearn.metrics import classification_report

from adsl_opt.model_opt import BiDirGatedEdgeGATv2
from gnn_detection.config import (
    EDGE_FEATURE_DIM,
    GNN_HYPERPARAMS,
    LABEL_MULE,
    MODELS_DIR,
    NODE_FEATURE_DIM,
    NUM_CLASSES,
)
from gnn_detection.dataset_builder import build_dataset
from gnn_detection.model import GATv2MuleDetector
from gnn_detection_v3.config_v3 import V3_SEEDS
from scripts.run_adsl_opt_benchmark import _agg_runs, _compute_metrics, _select_mule_theta_on_val

C4C_DIR = os.path.join(MODELS_DIR, "c4c_benchmarks")
OPT_DIR = os.path.join(MODELS_DIR, "adsl_opt", "confirmed")
OUT_PATH = os.path.join(MODELS_DIR, "adsl_opt", "head_to_head_benchmark.json")


def _load_and_eval_seed(model_kind: str, seed: int, val_data: Any, test_data: Any) -> Dict[str, Any]:
    if model_kind == "original_adsl":
        ckpt_path = os.path.join(C4C_DIR, f"c4c_GATv2_V1_NodeOnly_seed{seed}.pt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model = GATv2MuleDetector(
            node_feature_dim=NODE_FEATURE_DIM,
            hidden_dim=GNN_HYPERPARAMS["hidden_dim"],
            heads_l1=GNN_HYPERPARAMS["heads_layer1"],
            heads_l2=GNN_HYPERPARAMS["heads_layer2"],
            heads_l3=GNN_HYPERPARAMS["heads_layer3"],
            dropout=GNN_HYPERPARAMS["dropout"],
            num_classes=NUM_CLASSES,
        )
        model.load_state_dict(sd, strict=True)
        model.eval()
        with torch.no_grad():
            p_val = F.softmax(model(val_data.x, val_data.edge_index), dim=-1).cpu().numpy()
            p_test = F.softmax(model(test_data.x, test_data.edge_index), dim=-1).cpu().numpy()
    elif model_kind == "adsl_opt":
        ckpt_path = os.path.join(OPT_DIR, f"adsl_opt_seed{seed}.pt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = BiDirGatedEdgeGATv2(
            node_feature_dim=NODE_FEATURE_DIM,
            edge_feature_dim=EDGE_FEATURE_DIM,
            hidden_dim=GNN_HYPERPARAMS["hidden_dim"],
            edge_emb_dim=16,
            dropout=float(ckpt["config"]["dropout"]),
            num_classes=NUM_CLASSES,
        )
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        with torch.no_grad():
            p_val = F.softmax(model(val_data.x, val_data.edge_index, edge_attr=val_data.edge_attr), dim=-1).cpu().numpy()
            p_test = F.softmax(model(test_data.x, test_data.edge_index, edge_attr=test_data.edge_attr), dim=-1).cpu().numpy()
    else:
        raise ValueError(model_kind)

    y_val = val_data.y.cpu().numpy()
    v_mask = val_data.eval_mask.cpu().numpy().astype(bool)
    val_sel = _select_mule_theta_on_val(p_val, y_val, v_mask, beta=1.5)

    y_test = test_data.y.cpu().numpy()
    t_mask = test_data.eval_mask.cpu().numpy().astype(bool)
    t_trans = test_data.transition_eval_mask.cpu().numpy().astype(bool)
    t_static = t_mask & (~t_trans)

    def _cls_report(probs: np.ndarray, theta: float = None) -> Dict[str, Any]:
        ps = probs[t_mask]
        yt = y_test[t_mask]
        if theta is None:
            yp = np.argmax(ps, axis=1)
        else:
            yp = np.where(ps[:, LABEL_MULE] >= theta, LABEL_MULE, np.argmax(ps[:, :2], axis=1))
        return classification_report(yt, yp, labels=[0, 1, 2], target_names=["NORMAL", "SUSPICIOUS", "MULE"], output_dict=True, zero_division=0)

    return {
        "seed": seed,
        "checkpoint_path": ckpt_path,
        "val_threshold_selection": val_sel,
        "test_raw": {
            "overall": _compute_metrics(p_test, y_test, t_mask, None),
            "static": _compute_metrics(p_test, y_test, t_static, None),
            "transition": _compute_metrics(p_test, y_test, t_trans, None),
            "classification_report": _cls_report(p_test, None),
        },
        "test_calibrated": {
            "overall": _compute_metrics(p_test, y_test, t_mask, val_sel["theta"]),
            "static": _compute_metrics(p_test, y_test, t_static, val_sel["theta"]),
            "transition": _compute_metrics(p_test, y_test, t_trans, val_sel["theta"]),
            "classification_report": _cls_report(p_test, val_sel["theta"]),
        },
    }


def main() -> int:
    dataset = build_dataset(graph=None, save_scaler_path=None, hydrate_risk=True, seed=42)
    val_data = dataset["val_data"]
    test_data = dataset["test_data"]

    out: Dict[str, Any] = {
        "stage": "CONTROLLED_HEAD_TO_HEAD_BENCHMARK",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seeds": V3_SEEDS,
        "models": {},
    }

    for mkey, label in [("original_adsl", "Original ADSL (GATv2)"), ("adsl_opt", "ADSL OPT (BiDirGatedEdgeGATv2)")]:
        runs = [_load_and_eval_seed(mkey, s, val_data, test_data) for s in V3_SEEDS]
        raw_agg = _agg_runs(runs, "test_raw")
        cal_agg = _agg_runs(runs, "test_calibrated")
        out["models"][mkey] = {
            "label": label,
            "raw_aggregate": raw_agg,
            "calibrated_aggregate": cal_agg,
            "seed_runs": runs,
        }
        print(f"\n=== {label} ===")
        print("RAW:", json.dumps(raw_agg, indent=2))
        print("CAL:", json.dumps(cal_agg, indent=2))

    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved head-to-head benchmark to {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
