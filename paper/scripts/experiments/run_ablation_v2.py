"""
Stage C-4B: Controlled Feature & Message-Passing Ablation Suite (V2 EdgeGATv2).
Executes ONLY the 9 approved ablation configurations across seeds [42, 123, 456]:
  - A0:    Full 22 node + 10 edge feature model
  - A1:    Remove direct label-rule features (Node: [7,8,9,10,13,14,15,21], Edge: [1,6,7])
  - A2:    Remove direct and strongly correlated topology features
           (Node: [2,3,4,5,6,7,8,9,10,13,14,15,16,21], Edge: [1,6,7])
  - A3:    Remove direct, correlated and upstream risk features
           (Node: [0,2,3,4,5,6,7,8,9,10,13,14,15,16,17,21], Edge: [1,6,7])
  - A4:    Full node features with all edge attributes removed (Edge: [0..9])
  - A5_A0: Self-Loop-Only Message-Passing Ablation (A0 node features)
  - A5_A1: Self-Loop-Only Message-Passing Ablation (A1 node features)
  - A5_A2: Self-Loop-Only Message-Passing Ablation (A2 node features)
  - A5_A3: Self-Loop-Only Message-Passing Ablation (A3 node features)

Saves all C-4B checkpoints and metadata under backend/models/c4b_ablations/
and writes the complete ablation report to backend/models/ablation_results_v2.json.
Never modifies V1 or Stage C-2 authoritative artifacts.
"""

import json
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import numpy as np
import torch

from gnn_detection.config import (
    ABLATION_CONFIGS,
    ABLATION_RESULTS_PATH_V2,
    EDGE_FEATURE_DIM,
    EDGE_FEATURE_NAMES,
    MODELS_DIR,
    NODE_FEATURE_DIM,
    NODE_FEATURE_NAMES,
)
from gnn_detection.dataset_builder import build_dataset
from gnn_detection.trainer import train_gnn
from network_monitoring.graph_engine import TransactionNetworkGraph
from simulator.db_connection import BANK_NAMES, get_bank_connection

ABLATION_ORDER: List[str] = [
    "A0",
    "A1",
    "A2",
    "A3",
    "A4",
    "A5_A0",
    "A5_A1",
    "A5_A2",
    "A5_A3",
]
SEEDS: List[int] = [42, 123, 456]
C4B_ARTIFACTS_DIR = os.path.join(MODELS_DIR, "c4b_ablations")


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


def _aggregate_seed_metrics(seed_runs: List[Dict[str, Any]], section_key: str, cohort_key: str = None) -> Dict[str, Any]:
    """Computes mean and std across seeds for a given metrics block."""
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


def run_c4b_ablation_suite(
    graph=None,
    seeds: List[int] = SEEDS,
    save_results_path: str = ABLATION_RESULTS_PATH_V2,
    artifacts_dir: str = C4B_ARTIFACTS_DIR,
) -> Dict[str, Any]:
    os.makedirs(artifacts_dir, exist_ok=True)
    t_start = time.time()

    if graph is None:
        graph = load_full_transaction_graph()

    print("=" * 78)
    print("  ADSL Stage C-4B — Controlled Feature & Message-Passing Ablation Suite")
    print(f"  Variants: {ABLATION_ORDER} | Seeds: {seeds}")
    print("=" * 78)

    # Pre-build dataset per seed (aug_data sampling depends on seed; temporal splits are deterministic)
    datasets_by_seed: Dict[int, Dict[str, Any]] = {}
    for s in seeds:
        print(f"[C-4B] Building base temporal dataset for seed={s} (hydrate_risk=True)...")
        datasets_by_seed[s] = build_dataset(
            graph=graph,
            save_scaler_path=None,
            hydrate_risk=True,
            seed=s,
        )

    ablation_results: Dict[str, Any] = {}

    for ab_id in ABLATION_ORDER:
        cfg = ABLATION_CONFIGS[ab_id]
        drop_node = sorted(cfg["drop_node_indices"])
        keep_node = [i for i in range(NODE_FEATURE_DIM) if i not in drop_node]
        drop_edge = sorted(cfg["drop_edge_indices"])
        keep_edge = [] if cfg["zero_all_edge_attr"] else [i for i in range(EDGE_FEATURE_DIM) if i not in drop_edge]

        print(f"\n--- Running {ab_id}: {cfg['name']} ---")
        print(f"    Retained Node Indices ({len(keep_node)}/22): {keep_node}")
        print(f"    Dropped Node Indices  ({len(drop_node)}/22): {drop_node}")
        print(f"    Retained Edge Indices ({len(keep_edge)}/10): {keep_edge}")
        print(f"    Dropped Edge Indices  ({len(drop_edge)}/10): {drop_edge} | self_loop_only={cfg['self_loop_only']}")

        seed_runs: List[Dict[str, Any]] = []
        for s in seeds:
            ckpt_path = os.path.join(artifacts_dir, f"gnn_v2_ablation_{ab_id}_seed{s}.pt")
            meta_path = os.path.join(artifacts_dir, f"gnn_v2_ablation_{ab_id}_seed{s}.json")

            t_run = time.time()
            meta = train_gnn(
                graph=None,
                model_type="EDGE_GATV2",
                epochs=120,
                patience=18,
                verbose=False,
                save_model_path=ckpt_path,
                save_metadata_path=meta_path,
                save_scaler_path=None,
                model_version=f"v2.0.0-c4b-{ab_id.lower()}",
                hydrate_risk=True,
                smoothing_power=0.5,
                seed=s,
                ablation_config=cfg,
                precomputed_dataset=datasets_by_seed[s],
            )
            dur_run = time.time() - t_run
            val_m = meta["validation_metrics"]
            test_m = meta["test_metrics"]
            trans_m = test_m["transition_cohort"]
            static_m = test_m["static_cohort"]

            print(
                f"    [Seed {s}] best_ep={meta['best_epoch']:>2}/{meta['epochs_completed']:>2} ({dur_run:.1f}s) | "
                f"Val F1={val_m['f1_score']:.4f} | Test F1={test_m['f1_score']:.4f} (Acc={test_m['accuracy']:.4f}, "
                f"MULE F1={test_m['per_class']['MULE']['f1_score']:.4f}, PR-AUC={test_m['mule_pr_auc']:.4f}) | "
                f"Static F1={static_m['f1_score']:.4f} | "
                f"Trans Active-F1={trans_m['active_macro_f1']:.4f} (MULE F1={trans_m['per_class']['MULE']['f1_score']:.4f})"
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

        ablation_results[ab_id] = {
            "id": ab_id,
            "name": cfg["name"],
            "config": {
                "retained_node_indices": keep_node,
                "retained_node_names": [NODE_FEATURE_NAMES[i] for i in keep_node],
                "dropped_node_indices": drop_node,
                "dropped_node_names": [NODE_FEATURE_NAMES[i] for i in drop_node],
                "retained_edge_indices": keep_edge,
                "retained_edge_names": [EDGE_FEATURE_NAMES[i] for i in keep_edge],
                "dropped_edge_indices": drop_edge,
                "dropped_edge_names": [EDGE_FEATURE_NAMES[i] for i in drop_edge],
                "zero_all_edge_attr": cfg["zero_all_edge_attr"],
                "self_loop_only": cfg["self_loop_only"],
            },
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
    report_payload = {
        "stage": "C-4B",
        "title": "ADSL Controlled Feature & Message-Passing Ablation Suite",
        "generated_at": datetime.now().isoformat(),
        "total_runtime_sec": total_elapsed,
        "seeds": seeds,
        "ablation_order": ABLATION_ORDER,
        "artifacts_dir": artifacts_dir,
        "ablations": ablation_results,
    }

    if save_results_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_results_path)), exist_ok=True)
        with open(save_results_path, "w") as f:
            json.dump(report_payload, f, indent=2)
        print(f"\n[Saved] Stage C-4B Ablation Report -> {save_results_path} ({total_elapsed:.1f}s)")

    return report_payload


if __name__ == "__main__":
    run_c4b_ablation_suite()
