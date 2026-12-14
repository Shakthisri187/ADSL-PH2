"""
ADSL V3-E0: Read-Only Baseline Verification & Reference Anchor Export.

Strict preservation rules:
  - No model training or retraining.
  - No modifications to V1/V2 checkpoints, metadata, scalers, or benchmark results.
  - No database INSERT/UPDATE/DELETE/ALTER/DROP/TRUNCATE.
  - Dataset construction uses save_scaler_path=None so existing artifacts are never overwritten.
  - Outputs only backend/models/v3/v3_e0_baseline_reference.json.
"""

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import torch

from gnn_detection.config import (
    ABLATION_RESULTS_PATH_V2,
    BENCHMARK_RESULTS_PATH_V2,
    EDGE_FEATURE_DIM,
    METADATA_PATH,
    METADATA_PATH_V2,
    MODEL_PATH,
    MODEL_PATH_V2,
    MODELS_DIR,
    NODE_FEATURE_DIM,
    SCALER_PATH_V2,
)
from gnn_detection.dataset_builder import build_dataset
from gnn_detection.model import EdgeGATv2MuleDetectorV2
from gnn_detection.trainer import _compute_cohort_metrics, _set_reproducible_seed

V3_DIR = os.path.join(MODELS_DIR, "v3")
V3_E0_REFERENCE_PATH = os.path.join(V3_DIR, "v3_e0_baseline_reference.json")

PROTECTED_ARTIFACTS: Dict[str, str] = {
    "v1_checkpoint": MODEL_PATH,
    "v1_metadata": METADATA_PATH,
    "v2_checkpoint": MODEL_PATH_V2,
    "v2_metadata": METADATA_PATH_V2,
    "v2_scaler": SCALER_PATH_V2,
    "c4b_ablation_results": ABLATION_RESULTS_PATH_V2,
    "c4c_benchmark_results": BENCHMARK_RESULTS_PATH_V2,
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_hashes(paths: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for key, p in paths.items():
        if not os.path.exists(p):
            raise FileNotFoundError(f"Protected artifact missing: {p}")
        out[key] = {
            "path": os.path.relpath(p, os.path.dirname(BACKEND_DIR)).replace("\\", "/"),
            "size_bytes": os.path.getsize(p),
            "sha256": sha256_file(p),
        }
    return out


def _strip_arrays(cohort: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in cohort.items() if k not in ("y_true", "y_pred")}


def _extract_c4b_summary(ablation_path: str) -> Dict[str, Any]:
    with open(ablation_path, "r") as f:
        raw = json.load(f)
    summary: Dict[str, Any] = {}
    for cfg_id in raw.get("ablation_order", []):
        entry = raw["ablations"][cfg_id]
        agg = entry["aggregate"]
        test_all = agg["test_eval_mask"]
        test_stat = agg["test_static_cohort"]
        test_trans = agg["test_transition_cohort"]
        summary[cfg_id] = {
            "name": entry["name"],
            "config": entry.get("config", {}),
            "seeds": entry["seeds"],
            "test_overall_macro_f1": {
                "mean": test_all["f1_score_mean"],
                "std": test_all["f1_score_std"],
            },
            "test_overall_mule_class_f1": {
                "mean": test_all["per_class"]["MULE"]["f1_score_mean"],
                "std": test_all["per_class"]["MULE"]["f1_score_std"],
            },
            "test_overall_mule_recall": {
                "mean": test_all["per_class"]["MULE"]["recall_mean"],
                "std": test_all["per_class"]["MULE"]["recall_std"],
            },
            "test_overall_mule_precision": {
                "mean": test_all["per_class"]["MULE"]["precision_mean"],
                "std": test_all["per_class"]["MULE"]["precision_std"],
            },
            "test_static_cohort_macro_f1": {
                "mean": test_stat["f1_score_mean"],
                "std": test_stat["f1_score_std"],
            },
            "test_transition_cohort_macro_f1": {
                "mean": test_trans["f1_score_mean"],
                "std": test_trans["f1_score_std"],
            },
            "test_transition_cohort_mule_class_f1": {
                "mean": test_trans["per_class"]["MULE"]["f1_score_mean"],
                "std": test_trans["per_class"]["MULE"]["f1_score_std"],
            },
        }
    return summary


def _extract_c4c_summary(benchmark_path: str) -> Dict[str, Any]:
    with open(benchmark_path, "r") as f:
        raw = json.load(f)
    summary: Dict[str, Any] = {}
    for m_id in raw.get("model_order", []):
        entry = raw["models"][m_id]
        agg = entry["aggregate"]
        test_all = agg["test_eval_mask"]
        test_stat = agg["test_static_cohort"]
        test_trans = agg["test_transition_cohort"]
        summary[m_id] = {
            "name": entry["name"],
            "family": entry["family"],
            "input_category": entry["input_category"],
            "uses_graph_topology": entry["uses_graph_topology"],
            "uses_edge_attr": entry["uses_edge_attr"],
            "seeds": entry["seeds"],
            "test_overall_accuracy": {
                "mean": test_all["accuracy_mean"],
                "std": test_all["accuracy_std"],
            },
            "test_overall_macro_f1": {
                "mean": test_all["f1_score_mean"],
                "std": test_all["f1_score_std"],
            },
            "test_overall_weighted_f1": {
                "mean": test_all["f1_weighted_mean"],
                "std": test_all["f1_weighted_std"],
            },
            "test_overall_mule_roc_auc": {
                "mean": test_all["mule_roc_auc_mean"],
                "std": test_all["mule_roc_auc_std"],
            },
            "test_overall_mule_pr_auc": {
                "mean": test_all["mule_pr_auc_mean"],
                "std": test_all["mule_pr_auc_std"],
            },
            "test_per_class": test_all["per_class"],
            "test_static_cohort_macro_f1": {
                "mean": test_stat["f1_score_mean"],
                "std": test_stat["f1_score_std"],
            },
            "test_transition_cohort_macro_f1": {
                "mean": test_trans["f1_score_mean"],
                "std": test_trans["f1_score_std"],
            },
            "test_transition_cohort_mule_class_f1": {
                "mean": test_trans["per_class"]["MULE"]["f1_score_mean"],
                "std": test_trans["per_class"]["MULE"]["f1_score_std"],
            },
        }
    return summary


def main() -> int:
    print("=" * 72)
    print("  ADSL V3-E0: Read-Only Baseline Verification")
    print("=" * 72)

    checks: List[Dict[str, Any]] = []

    def record_check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})
        tag = "PASS" if passed else "FAIL"
        print(f"[{tag}] {name}: {detail}")

    # 1. Pre-verification hashes of all protected V1/V2 artifacts
    hashes_before = snapshot_hashes(PROTECTED_ARTIFACTS)
    record_check(
        "protected_artifacts_present_before",
        len(hashes_before) == len(PROTECTED_ARTIFACTS),
        f"Recorded SHA-256 for {len(hashes_before)} protected V1/V2 artifacts.",
    )

    # 2. Load V2 metadata and scaler
    with open(METADATA_PATH_V2, "r") as f:
        v2_meta = json.load(f)
    with open(SCALER_PATH_V2, "r") as f:
        v2_scaler = json.load(f)

    # 3. Construct dataset in-memory without writing scaler
    _set_reproducible_seed(42)
    dataset = build_dataset(graph=None, save_scaler_path=None, hydrate_risk=True, seed=42)
    train_data = dataset["train_data"]
    val_data = dataset["val_data"]
    test_data = dataset["test_data"]
    split_diag = dataset["split_diagnostics"]

    # Verify chronological split sizes & masks
    expected_splits = {
        "train_nodes": v2_meta["split_diagnostics"]["train"]["feat_nodes"],
        "train_eval_mask": v2_meta["train_eval_mask_samples"],
        "val_nodes": v2_meta["split_diagnostics"]["val"]["feat_nodes"],
        "val_eval_mask": v2_meta["val_eval_mask_samples"],
        "test_nodes": v2_meta["split_diagnostics"]["test"]["feat_nodes"],
        "test_eval_mask": v2_meta["test_eval_mask_samples"],
        "test_transition_eval_mask": v2_meta["test_metrics"]["transition_cohort"]["evaluated_nodes"],
    }
    actual_splits = {
        "train_nodes": int(train_data.num_nodes),
        "train_eval_mask": int(train_data.eval_mask.sum().item()),
        "val_nodes": int(val_data.num_nodes),
        "val_eval_mask": int(val_data.eval_mask.sum().item()),
        "test_nodes": int(test_data.num_nodes),
        "test_eval_mask": int(test_data.eval_mask.sum().item()),
        "test_transition_eval_mask": int(test_data.transition_eval_mask.sum().item()),
    }
    actual_splits["test_static_eval_mask"] = (
        actual_splits["test_eval_mask"] - actual_splits["test_transition_eval_mask"]
    )
    splits_ok = all(actual_splits[k] == v for k, v in expected_splits.items())
    record_check(
        "chronological_split_sizes_and_masks",
        splits_ok,
        f"actual={actual_splits}, expected={expected_splits}",
    )

    # Verify scaler match
    scaler_match = dataset["norm_params"] == v2_scaler["norm_params"]
    record_check(
        "frozen_scaler_exact_match",
        scaler_match,
        "In-memory training-fitted norm_params match gnn_feature_norm_v2.json exactly.",
    )

    # 4. Independently load V2 checkpoint in eval mode
    device = torch.device("cpu")
    ckpt = torch.load(MODEL_PATH_V2, map_location=device, weights_only=True)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    model = EdgeGATv2MuleDetectorV2(
        node_feature_dim=NODE_FEATURE_DIM,
        edge_feature_dim=EDGE_FEATURE_DIM,
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    record_check(
        "v2_checkpoint_independent_load_eval",
        not model.training,
        f"Loaded EdgeGATv2MuleDetectorV2 strictly in eval mode (training={model.training}).",
    )

    # 5. Reproduce Seed 42 metrics
    with torch.no_grad():
        val_all = _compute_cohort_metrics(model, val_data, device, mask_attr="eval_mask", allow_empty=False)
        val_trans = _compute_cohort_metrics(model, val_data, device, mask_attr="transition_eval_mask", allow_empty=True)
        val_static_mask = val_data.eval_mask & (~val_data.transition_eval_mask)
        val_static = _compute_cohort_metrics(model, val_data, device, mask_attr="static_eval_mask", custom_mask=val_static_mask)

        test_all = _compute_cohort_metrics(model, test_data, device, mask_attr="eval_mask", allow_empty=False)
        test_trans = _compute_cohort_metrics(model, test_data, device, mask_attr="transition_eval_mask", allow_empty=True)
        test_static_mask = test_data.eval_mask & (~test_data.transition_eval_mask)
        test_static = _compute_cohort_metrics(model, test_data, device, mask_attr="static_eval_mask", custom_mask=test_static_mask)

    ref_val = v2_meta["validation_metrics"]
    ref_test = v2_meta["test_metrics"]

    tol = 1e-4
    val_match = (
        abs(val_all["accuracy"] - ref_val["accuracy"]) <= tol
        and abs(val_all["f1_score"] - ref_val["f1_score"]) <= tol
        and abs(val_all["per_class"]["MULE"]["f1_score"] - ref_val["per_class"]["MULE"]["f1_score"]) <= tol
        and abs(val_trans["f1_score"] - ref_val["transition_cohort"]["f1_score"]) <= tol
        and abs(val_trans["per_class"]["MULE"]["f1_score"] - ref_val["transition_cohort"]["per_class"]["MULE"]["f1_score"]) <= tol
    )
    record_check(
        "seed42_validation_reproduction",
        val_match,
        f"reproduced(acc={val_all['accuracy']}, macro_f1={val_all['f1_score']}, mule_f1={val_all['per_class']['MULE']['f1_score']}, "
        f"trans_macro_f1={val_trans['f1_score']}, trans_mule_f1={val_trans['per_class']['MULE']['f1_score']})",
    )

    test_match = (
        abs(test_all["accuracy"] - ref_test["accuracy"]) <= tol
        and abs(test_all["f1_score"] - ref_test["f1_score"]) <= tol
        and abs(test_all["per_class"]["NORMAL"]["f1_score"] - ref_test["per_class"]["NORMAL"]["f1_score"]) <= tol
        and abs(test_all["per_class"]["SUSPICIOUS"]["f1_score"] - ref_test["per_class"]["SUSPICIOUS"]["f1_score"]) <= tol
        and abs(test_all["per_class"]["MULE"]["f1_score"] - ref_test["per_class"]["MULE"]["f1_score"]) <= tol
        and abs(test_trans["f1_score"] - ref_test["transition_cohort"]["f1_score"]) <= tol
        and abs(test_trans["per_class"]["MULE"]["f1_score"] - ref_test["transition_cohort"]["per_class"]["MULE"]["f1_score"]) <= tol
    )
    record_check(
        "seed42_test_reproduction",
        test_match,
        f"reproduced(acc={test_all['accuracy']}, macro_f1={test_all['f1_score']}, mule_f1={test_all['per_class']['MULE']['f1_score']}, "
        f"static_macro_f1={test_static['f1_score']}, trans_macro_f1={test_trans['f1_score']}, "
        f"trans_mule_f1={test_trans['per_class']['MULE']['f1_score']})",
    )

    # 6. Extract C4-B & C4-C 3-seed baseline summaries
    c4b_summary = _extract_c4b_summary(ABLATION_RESULTS_PATH_V2)
    c4c_summary = _extract_c4c_summary(BENCHMARK_RESULTS_PATH_V2)
    record_check(
        "c4b_c4c_three_seed_extraction",
        len(c4b_summary) == 9 and len(c4c_summary) == 8,
        f"Extracted {len(c4b_summary)} C4-B ablation configs and {len(c4c_summary)} C4-C benchmark models.",
    )

    # 7. Post-verification hashes
    hashes_after = snapshot_hashes(PROTECTED_ARTIFACTS)
    hashes_unchanged = all(
        hashes_before[k]["sha256"] == hashes_after[k]["sha256"]
        for k in PROTECTED_ARTIFACTS
    )
    record_check(
        "protected_artifacts_unchanged_after",
        hashes_unchanged,
        "All 7 protected V1/V2 artifact SHA-256 hashes are identical before and after verification.",
    )

    all_passed = all(c["passed"] for c in checks)

    os.makedirs(V3_DIR, exist_ok=True)
    payload = {
        "stage": "V3-E0",
        "title": "ADSL V3 Read-Only Baseline Reference Anchor",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "all_checks_passed": all_passed,
        "verification_checks": checks,
        "protected_artifact_hashes": {
            "before": hashes_before,
            "after": hashes_after,
            "identical": hashes_unchanged,
        },
        "dataset_splits": {
            "actual": actual_splits,
            "expected": expected_splits,
            "cutoffs": split_diag.get("cutoffs", {}),
        },
        "v2_seed42_reproduced": {
            "validation": {
                "overall_eval_mask": _strip_arrays(val_all),
                "static_cohort": _strip_arrays(val_static),
                "transition_cohort": _strip_arrays(val_trans),
            },
            "test": {
                "overall_eval_mask": _strip_arrays(test_all),
                "static_cohort": _strip_arrays(test_static),
                "transition_cohort": _strip_arrays(test_trans),
            },
            "metric_disambiguation_note": (
                "transition_cohort.f1_score is the 3-class macro F1 over transition nodes "
                "(where NORMAL support=0, so macro average includes 0.0 for NORMAL); "
                "transition_cohort.per_class.MULE.f1_score is the MULE-class F1 within the transition cohort."
            ),
        },
        "c4b_three_seed_baselines": c4b_summary,
        "c4c_three_seed_baselines": c4c_summary,
    }

    with open(V3_E0_REFERENCE_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n[V3-E0] Saved reference anchor to: {V3_E0_REFERENCE_PATH}")
    print(f"[V3-E0] Overall status: {'PASS' if all_passed else 'FAIL'} ({sum(c['passed'] for c in checks)}/{len(checks)})")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
