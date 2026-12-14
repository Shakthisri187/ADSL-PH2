"""
ADSL V3-E2: Loss and Class-Prior Calibration Experiment Runner.

Executes:
  - E2-A: Focal Loss sweep (gamma in {1.0, 1.5, 2.0}, smoothing_power in {0.0, 0.25, 0.50})
          selected strictly on val_eval_mask Macro F1 (tie-break: unadjusted val CE loss),
          followed by 3-seed confirmation [42, 123, 456].
  - E2-B: Training-Prior Logit Adjustment sweep (tau in {0.25, 0.50, 0.75, 1.00})
          selected strictly on val_eval_mask Macro F1 (tie-break: unadjusted val CE loss),
          followed by 3-seed confirmation [42, 123, 456].
  - E2-C: Controlled combination of best E2-A and E2-B (testing alpha=1 vs alpha(p*)
          on val_eval_mask), followed by 3-seed confirmation [42, 123, 456].

All outputs saved exclusively under backend/models/v3/e2/.
"""

import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import numpy as np

from gnn_detection.dataset_builder import build_dataset
from gnn_detection_v3.config_v3 import (
    GATED_EDGE_GATV2_TYPE,
    V3_E0_REFERENCE_PATH,
    V3_E1_RESULTS_PATH,
    V3_MODELS_DIR,
    V3_SEEDS,
)
from gnn_detection_v3.trainer_v3 import train_v3

V3_E2_DIR = os.path.join(V3_MODELS_DIR, "e2")
V3_E2_RESULTS_PATH = os.path.join(V3_E2_DIR, "v3_e2_results.json")
V3_E2_VERSION = "v3.0.0-e2-loss-prior-cal"


def _mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=0)), 4),
    }


def _select_best_by_validation(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Selects the best configuration strictly by:
      1. Highest validation macro F1 (val_data.eval_mask)
      2. Lowest ordinary unweighted CrossEntropyLoss on unadjusted validation logits
    Never inspects test metrics.
    """
    return max(
        candidates,
        key=lambda c: (
            float(c["val_macro_f1"]),
            -float(c["val_unadjusted_ce_loss"]),
        ),
    )


def _aggregate_three_seeds(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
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
    }


def _run_three_seeds(
    precomputed_dataset: Dict[str, Any],
    loss_config: Dict[str, Any],
    save_dir: str,
    stage: str,
    ckpt_prefix: str,
) -> Dict[str, Any]:
    runs: List[Dict[str, Any]] = []
    for seed in V3_SEEDS:
        meta = train_v3(
            seed=seed,
            precomputed_dataset=precomputed_dataset,
            save_dir=save_dir,
            loss_config=loss_config,
            stage=stage,
            ckpt_prefix=ckpt_prefix,
            model_version=V3_E2_VERSION,
            verbose=True,
        )
        runs.append(meta)
    return {
        "loss_config": loss_config,
        "aggregate": _aggregate_three_seeds(runs),
        "seed_runs": runs,
    }


def main() -> int:
    print("=" * 72)
    print("  ADSL V3-E2: Loss & Class-Prior Calibration Experiments")
    print("=" * 72)

    precomputed_dataset = build_dataset(graph=None, save_scaler_path=None, hydrate_risk=True, seed=42)

    # ── E2-A: Focal Loss Validation Sweep (seed=42) ──────────────────────────
    e2a_candidates: List[Dict[str, Any]] = []
    for gamma in (1.0, 1.5, 2.0):
        for sp in (0.0, 0.25, 0.50):
            cfg = {"type": "focal", "gamma": gamma, "smoothing_power": sp}
            sweep_dir = os.path.join(V3_E2_DIR, "e2a", "sweep")
            meta = train_v3(
                seed=42,
                precomputed_dataset=precomputed_dataset,
                save_dir=sweep_dir,
                loss_config=cfg,
                stage="V3-E2A-SWEEP",
                ckpt_prefix=f"e2a_g{gamma}_p{sp}",
                model_version=V3_E2_VERSION,
                verbose=False,
            )
            e2a_candidates.append({
                "loss_config": cfg,
                "val_macro_f1": meta["best_val_macro_f1"],
                "val_unadjusted_ce_loss": meta["best_val_unadjusted_ce_loss"],
            })

    best_e2a = _select_best_by_validation(e2a_candidates)
    e2a_results = _run_three_seeds(
        precomputed_dataset,
        loss_config=best_e2a["loss_config"],
        save_dir=os.path.join(V3_E2_DIR, "e2a"),
        stage="V3-E2A",
        ckpt_prefix="v3_e2a",
    )

    # ── E2-B: Training-Prior Logit Adjustment Sweep (seed=42) ────────────────
    e2b_candidates: List[Dict[str, Any]] = []
    for tau in (0.25, 0.50, 0.75, 1.00):
        cfg = {"type": "logit_adjusted", "tau": tau}
        sweep_dir = os.path.join(V3_E2_DIR, "e2b", "sweep")
        meta = train_v3(
            seed=42,
            precomputed_dataset=precomputed_dataset,
            save_dir=sweep_dir,
            loss_config=cfg,
            stage="V3-E2B-SWEEP",
            ckpt_prefix=f"e2b_tau{tau}",
            model_version=V3_E2_VERSION,
            verbose=False,
        )
        e2b_candidates.append({
            "loss_config": cfg,
            "val_macro_f1": meta["best_val_macro_f1"],
            "val_unadjusted_ce_loss": meta["best_val_unadjusted_ce_loss"],
        })

    best_e2b = _select_best_by_validation(e2b_candidates)
    e2b_results = _run_three_seeds(
        precomputed_dataset,
        loss_config=best_e2b["loss_config"],
        save_dir=os.path.join(V3_E2_DIR, "e2b"),
        stage="V3-E2B",
        ckpt_prefix="v3_e2b",
    )

    # ── E2-C: Controlled Combination (alpha=1 vs alpha(p*) on val only) ──────
    gamma_star = best_e2a["loss_config"]["gamma"]
    p_star = best_e2a["loss_config"]["smoothing_power"]
    tau_star = best_e2b["loss_config"]["tau"]
    e2c_candidates: List[Dict[str, Any]] = []
    for sp_c in sorted({0.0, float(p_star)}):
        cfg = {
            "type": "focal_logit_adjusted",
            "gamma": gamma_star,
            "tau": tau_star,
            "smoothing_power": sp_c,
        }
        sweep_dir = os.path.join(V3_E2_DIR, "e2c", "sweep")
        meta = train_v3(
            seed=42,
            precomputed_dataset=precomputed_dataset,
            save_dir=sweep_dir,
            loss_config=cfg,
            stage="V3-E2C-SWEEP",
            ckpt_prefix=f"e2c_g{gamma_star}_t{tau_star}_p{sp_c}",
            model_version=V3_E2_VERSION,
            verbose=False,
        )
        e2c_candidates.append({
            "loss_config": cfg,
            "val_macro_f1": meta["best_val_macro_f1"],
            "val_unadjusted_ce_loss": meta["best_val_unadjusted_ce_loss"],
        })

    best_e2c = _select_best_by_validation(e2c_candidates)
    e2c_results = _run_three_seeds(
        precomputed_dataset,
        loss_config=best_e2c["loss_config"],
        save_dir=os.path.join(V3_E2_DIR, "e2c"),
        stage="V3-E2C",
        ckpt_prefix="v3_e2c",
    )

    with open(V3_E0_REFERENCE_PATH, "r") as f:
        e0_ref = json.load(f)
    with open(V3_E1_RESULTS_PATH, "r") as f:
        e1_ref = json.load(f)

    payload = {
        "stage": "V3-E2",
        "model_type": GATED_EDGE_GATV2_TYPE,
        "model_version": V3_E2_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seeds": V3_SEEDS,
        "validation_selection_policy": {
            "primary_metric": "val_eval_mask_macro_f1",
            "tie_breaker": "ordinary_unweighted_ce_loss_on_unadjusted_val_logits",
        },
        "e2a_sweep": e2a_candidates,
        "e2a": e2a_results,
        "e2b_sweep": e2b_candidates,
        "e2b": e2b_results,
        "e2c_sweep": e2c_candidates,
        "e2c": e2c_results,
        "baselines": {
            "v2_edge_gatv2_full": e0_ref.get("c4c_three_seed_baselines", {}).get("EdgeGATv2_V2_Full"),
            "v3_e1_gated_edge_gatv2": e1_ref.get("aggregate"),
        },
    }

    os.makedirs(V3_E2_DIR, exist_ok=True)
    with open(V3_E2_RESULTS_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n[V3-E2] Saved complete results to: {V3_E2_RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
