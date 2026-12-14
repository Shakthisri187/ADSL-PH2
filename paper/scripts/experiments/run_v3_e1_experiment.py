"""
ADSL V3-E1: Three-Seed Experiment Runner (Seeds 42, 123, 456).
Trains GatedEdgeGATv2V3 on the isolated V3 pipeline and compares against
backend/models/v3/v3_e0_baseline_reference.json.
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

from gnn_detection.dataset_builder import build_dataset
from gnn_detection_v3.config_v3 import (
    GATED_EDGE_GATV2_TYPE,
    GATED_EDGE_GATV2_VERSION,
    V3_E0_REFERENCE_PATH,
    V3_E1_DIR,
    V3_E1_RESULTS_PATH,
    V3_SEEDS,
)
from gnn_detection_v3.trainer_v3 import train_v3_e1


def _mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=0)), 4),
    }


def _aggregate_gate(runs: List[Dict[str, Any]], cohort_key: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for gran in ("per_node_mean", "element_wise"):
        out[gran] = {}
        for stat in ("mean", "std", "pct_below_0_25", "pct_above_0_75"):
            vals = [r["gate_diagnostics"][cohort_key][gran][stat] for r in runs]
            out[gran][stat] = _mean_std(vals)
    return out


def main() -> int:
    print("=" * 72)
    print("  ADSL V3-E1: GatedEdgeGATv2V3 Three-Seed Experiment")
    print("=" * 72)

    precomputed_dataset = build_dataset(graph=None, save_scaler_path=None, hydrate_risk=True, seed=42)
    seed_runs: List[Dict[str, Any]] = []
    for seed in V3_SEEDS:
        print(f"\n--- Training Seed {seed} ---")
        meta = train_v3_e1(
            seed=seed,
            precomputed_dataset=precomputed_dataset,
            save_dir=V3_E1_DIR,
            verbose=True,
        )
        seed_runs.append(meta)

    agg = {
        "test_overall": {
            "accuracy": _mean_std([r["test_metrics"]["accuracy"] for r in seed_runs]),
            "macro_f1": _mean_std([r["test_metrics"]["f1_score"] for r in seed_runs]),
            "weighted_f1": _mean_std([r["test_metrics"]["f1_weighted"] for r in seed_runs]),
            "mule_f1": _mean_std([r["test_metrics"]["per_class"]["MULE"]["f1_score"] for r in seed_runs]),
            "mule_roc_auc": _mean_std([r["test_metrics"]["mule_roc_auc"] for r in seed_runs]),
            "mule_pr_auc": _mean_std([r["test_metrics"]["mule_pr_auc"] for r in seed_runs]),
        },
        "test_static_cohort": {
            "macro_f1": _mean_std([r["test_metrics"]["static_cohort"]["f1_score"] for r in seed_runs]),
        },
        "test_transition_cohort": {
            "three_class_macro_f1": _mean_std([r["test_metrics"]["transition_cohort"]["f1_score"] for r in seed_runs]),
            "active_class_macro_f1": _mean_std([r["test_metrics"]["transition_cohort"]["active_macro_f1"] for r in seed_runs]),
            "mule_precision": _mean_std([r["test_metrics"]["transition_cohort"]["per_class"]["MULE"]["precision"] for r in seed_runs]),
            "mule_recall": _mean_std([r["test_metrics"]["transition_cohort"]["per_class"]["MULE"]["recall"] for r in seed_runs]),
            "mule_f1": _mean_std([r["test_metrics"]["transition_cohort"]["per_class"]["MULE"]["f1_score"] for r in seed_runs]),
        },
        "gate_diagnostics": {
            "overall_eval_mask": _aggregate_gate(seed_runs, "overall_eval_mask"),
            "static_cohort": _aggregate_gate(seed_runs, "static_cohort"),
            "transition_cohort": _aggregate_gate(seed_runs, "transition_cohort"),
        },
    }

    with open(V3_E0_REFERENCE_PATH, "r") as f:
        e0_ref = json.load(f)

    payload = {
        "stage": "V3-E1",
        "model_type": GATED_EDGE_GATV2_TYPE,
        "model_version": GATED_EDGE_GATV2_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seeds": V3_SEEDS,
        "aggregate": agg,
        "v3_e0_reference_anchor": e0_ref.get("c4c_three_seed_baselines", {}).get("EdgeGATv2_V2_Full"),
        "seed_runs": seed_runs,
    }

    os.makedirs(V3_E1_DIR, exist_ok=True)
    with open(V3_E1_RESULTS_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n[V3-E1] Saved 3-seed results to: {V3_E1_RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
