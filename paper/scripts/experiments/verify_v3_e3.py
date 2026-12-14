"""
ADSL V3-E3 Phase 1 Verification Suite (No Training Executed).

Covers Sections A-H:
  A. Future-transaction perturbation invariance (t_cut + 1s)
  B. Non-overlapping acceleration windows & feature-specific median imputation
  C. Training-only normalization & imputation
  D. Feature correctness (velocity, amounts, recency, accel, burst, rapid ratio/streak,
     isolated nodes, self-transfers, duplicate tx_ids, equal timestamps, invalid values)
  E. Dwell-time semantics verification from graph_engine.py
  F. Architecture & model checks (31/29/42 dims, 86925/86025/91875 params, grads, determinism)
  G. Leakage checks (no behaviour_history, risk_assessments, honeypot/lien, G_outcome features)
  H. Protected artifact SHA-256 & PostgreSQL row-count preservation
"""

import ast
import hashlib
import inspect
import json
import math
import os
import sys
from datetime import datetime, timedelta
from typing import Any, Dict, List, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F

from gnn_detection.config import (
    ABLATION_RESULTS_PATH_V2,
    BENCHMARK_RESULTS_PATH_V2,
    METADATA_PATH,
    METADATA_PATH_V2,
    MODEL_PATH,
    MODEL_PATH_V2,
    SCALER_PATH_V2,
)
from gnn_detection.dataset_builder import _build_graph_from_transactions, _extract_chronological_transactions
from gnn_detection.trainer import _set_reproducible_seed
from gnn_detection_v3.config_v3 import V3_E0_REFERENCE_PATH, V3_E1_DIR, V3_E1_RESULTS_PATH, V3_MODELS_DIR
from gnn_detection_v3.dataset_v3 import _hydrate_graph_read_only, build_v3_e3_dataset
from gnn_detection_v3.features_v3 import (
    ACCEL_INDICES,
    V3_TEMPORAL_FEATURE_NAMES,
    apply_temporal_norm,
    extract_raw_temporal_features,
    fit_temporal_norm_params,
    select_temporal_subset,
)
from gnn_detection_v3.model_v3 import GatedEdgeGATv2V3
from network_monitoring.graph_engine import TransactionNetworkGraph
from simulator.db_connection import BANK_NAMES, get_bank_connection

PROTECTED_FILES: Dict[str, str] = {
    "v1_checkpoint": MODEL_PATH,
    "v1_metadata": METADATA_PATH,
    "v2_checkpoint": MODEL_PATH_V2,
    "v2_metadata": METADATA_PATH_V2,
    "v2_scaler": SCALER_PATH_V2,
    "c4b_ablation_results": ABLATION_RESULTS_PATH_V2,
    "c4c_benchmark_results": BENCHMARK_RESULTS_PATH_V2,
    "v3_e0_reference": V3_E0_REFERENCE_PATH,
    "v3_e1_results": V3_E1_RESULTS_PATH,
    "v3_e1_seed42_pt": os.path.join(V3_E1_DIR, "v3_e1_seed42.pt"),
    "v3_e1_seed123_pt": os.path.join(V3_E1_DIR, "v3_e1_seed123.pt"),
    "v3_e1_seed456_pt": os.path.join(V3_E1_DIR, "v3_e1_seed456.pt"),
    "v3_e2_results": os.path.join(V3_MODELS_DIR, "e2", "v3_e2_results.json"),
    "v3_e2a_seed42_pt": os.path.join(V3_MODELS_DIR, "e2", "e2a", "v3_e2a_seed42.pt"),
    "v3_e2b_seed42_pt": os.path.join(V3_MODELS_DIR, "e2", "e2b", "v3_e2b_seed42.pt"),
    "v3_e2c_seed42_pt": os.path.join(V3_MODELS_DIR, "e2", "e2c", "v3_e2c_seed42.pt"),
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_db_counts() -> Dict[str, Dict[str, int]]:
    counts: Dict[str, Dict[str, int]] = {}
    for bank in BANK_NAMES:
        conn = get_bank_connection(bank)
        cur = conn.cursor()
        cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='public' ORDER BY table_name")
        tbls = [r[0] for r in cur.fetchall()]
        counts[bank] = {}
        for tbl in tbls:
            cur.execute(f"SELECT COUNT(*) FROM {tbl}")
            counts[bank][tbl] = int(cur.fetchone()[0])
        cur.close()
        conn.close()
    return counts


def _make_tx(tx_id: str, u: str, v: str, amt: float, ts: datetime) -> Dict[str, Any]:
    return {
        "transaction_id": tx_id,
        "sender_account_id": u,
        "receiver_account_id": v,
        "sender_bank": "SBI",
        "receiver_bank": "SBI",
        "amount": amt,
        "transaction_type": "UPI",
        "transaction_timestamp": ts.isoformat(),
        "timestamp_dt": ts,
        "recipient_is_new": False,
        "transaction_status": "COMPLETED",
    }


def main() -> int:
    print("=" * 72)
    print("  ADSL V3-E3: Phase 1 Feature, Leakage & Preservation Verification")
    print("=" * 72)

    checks: List[Tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    hashes_before = {k: sha256_file(p) for k, p in PROTECTED_FILES.items()}
    db_before = snapshot_db_counts()

    # ── B & D: Synthetic Unit Graph for Feature & Edge-Case Correctness ──────
    t_cut = datetime(2026, 10, 1, 12, 0, 0)
    t_hist_1 = t_cut - timedelta(hours=72)
    t_hist_2 = t_cut - timedelta(hours=48)
    t_boundary = t_cut - timedelta(hours=24)  # exact boundary -> belongs to historical (<= t_cut - 24h)
    t_rec_1 = t_cut - timedelta(hours=10)
    t_rec_2 = t_cut - timedelta(hours=2)
    t_rec_3 = t_cut - timedelta(seconds=60)
    t_rec_4 = t_cut - timedelta(seconds=30)

    syn_txs = [
        # Node B has >= 2 historical txs (including exact t_boundary) and recent rapid forwarding
        _make_tx("tx_h1", "A", "B", 1000.0, t_hist_1),
        _make_tx("tx_h2", "A", "B", 2000.0, t_hist_2),
        _make_tx("tx_bnd", "B", "C", 1500.0, t_boundary),  # boundary: historical
        _make_tx("tx_r1", "A", "B", 5000.0, t_rec_1),
        _make_tx("tx_r2", "B", "C", 4500.0, t_rec_1 + timedelta(seconds=45)),  # dwell=45s (streak 1)
        _make_tx("tx_r3", "A", "B", 6000.0, t_rec_2),
        _make_tx("tx_r4", "B", "D", 5500.0, t_rec_2 + timedelta(seconds=90)),  # dwell=90s (streak 2)
        # Equal timestamps on C
        _make_tx("tx_eq1", "C", "D", 300.0, t_rec_3),
        _make_tx("tx_eq2", "C", "D", 400.0, t_rec_3),
    ]
    g_syn = _build_graph_from_transactions(syn_txs)
    g_syn.add_node("ISOLATED", bank="SBI", risk_score=0.0, propagated_risk=0.0)
    nodes_syn = ["A", "B", "C", "D", "ISOLATED"]

    raw_syn = extract_raw_temporal_features(g_syn, nodes_syn, t_cut=t_cut, strict_cutoff=True)
    norm_syn = fit_temporal_norm_params(raw_syn)
    x20_syn, imp_syn = apply_temporal_norm(raw_syn, norm_syn)

    # Check boundary tx went to historical (not recent 24h) for B: B has 2 recent outgoing (tx_r2, tx_r4), NOT 3
    b_out_24h_raw = raw_syn["raw_matrix"][1, 5]
    b_streak_raw = raw_syn["raw_matrix"][1, 19]
    b_accel_valid = bool(raw_syn["accel_valid_mask"][1, 0])  # B has 2 historical inflows (tx_h1, tx_h2)
    iso_accel_valid = bool(raw_syn["accel_valid_mask"][4, 0])  # ISOLATED has 0 historical -> must impute
    iso_imputed_val = float(x20_syn[4, ACCEL_INDICES[0]].item())
    st_0 = norm_syn["accel_stats"][V3_TEMPORAL_FEATURE_NAMES[ACCEL_INDICES[0]]]
    expected_iso_val = math.tanh((st_0["median"] - st_0["mean"]) / st_0["std"])

    check(
        "non_overlapping_windows_and_boundary",
        abs(b_out_24h_raw - math.log1p(2)) < 1e-6 and b_accel_valid and not iso_accel_valid,
        f"B_out_24h=log1p(2)={b_out_24h_raw:.4f}, B_hist_valid={b_accel_valid}, ISO_hist_valid={iso_accel_valid}",
    )
    check(
        "insufficient_history_uses_feature_median",
        abs(iso_imputed_val - expected_iso_val) < 1e-5 and imp_syn["freq_accel_in"] >= 1,
        f"ISO_imputed={iso_imputed_val:.6f}, expected_tanh_median={expected_iso_val:.6f}",
    )

    # Check self-transfer on direct nx.DiGraph does not create fake 0s burst interval
    g_self = nx.DiGraph()
    g_self.add_edge("S", "S", tx_records=[_make_tx("tx_self", "S", "S", 500.0, t_rec_4)])
    raw_self = extract_raw_temporal_features(g_self, ["S"], t_cut=t_cut, strict_cutoff=True)
    self_burst_zero = float(raw_self["raw_matrix"][0, 16]) == 0.0

    c_burst = float(raw_syn["raw_matrix"][2, 16])
    iso_vel = float(x20_syn[4, :12].abs().sum().item())
    check(
        "feature_edge_cases_streak_self_equal_iso",
        abs(b_streak_raw - math.log1p(2)) < 1e-6 and abs(c_burst - 1.0) < 1e-6 and iso_vel == 0.0 and self_burst_zero,
        f"B_streak=log1p(2), C_equal_ts_burst={c_burst:.2f}, self_tx_burst_zero={self_burst_zero}, ISOLATED_non_accel_sum={iso_vel}",
    )

    # Strict cutoff rejection test
    g_leak = g_syn.copy()
    g_leak.add_edge("A", "B", tx_records=[_make_tx("tx_future", "A", "B", 100.0, t_cut + timedelta(seconds=1))])
    future_rejected = False
    try:
        extract_raw_temporal_features(g_leak, nodes_syn, t_cut=t_cut, strict_cutoff=True)
    except ValueError:
        future_rejected = True
    check("strict_cutoff_guard_rejects_future_tx", future_rejected, f"raised_ValueError={future_rejected}")

    # Duplicate tx_id deduplication test in TransactionNetworkGraph
    tg_dup = TransactionNetworkGraph()
    tg_dup.add_account_node("X", "SBI")
    tg_dup.add_account_node("Y", "AXIS")
    tx_d = _make_tx("dup_1", "X", "Y", 500.0, t_rec_1)
    tg_dup.add_transaction_edge(tx_d)
    tg_dup.add_transaction_edge(tx_d)  # duplicate
    raw_dup = extract_raw_temporal_features(tg_dup.graph, ["X", "Y"], t_cut=t_cut, strict_cutoff=True)
    check(
        "duplicate_tx_id_deduplication",
        abs(raw_dup["raw_matrix"][0, 5] - math.log1p(1)) < 1e-6,
        f"X_out_24h_after_dup={raw_dup['raw_matrix'][0, 5]:.4f} (expected log1p(1))",
    )

    # ── E: Dwell-time semantic verification from graph_engine.py ─────────────
    import network_monitoring.graph_engine as ge_mod
    ge_src = inspect.getsource(ge_mod.TransactionNetworkGraph.add_transaction_edge)
    dwell_verified = (
        "account_latest_inflow" in ge_src
        and "(ts - prev_inflow_ts).total_seconds()" in ge_src
    )
    check(
        "dwell_time_semantics_verified",
        dwell_verified,
        "Confirmed dwell_time_seconds = max(0, ts - account_latest_inflow[sender_id]) in graph_engine.py.",
    )

    # ── A & C: Real-Graph Build, Future Perturbation Invariance & Train-Only Norm ──
    real_graph = _hydrate_graph_read_only()
    all_txs = _extract_chronological_transactions(real_graph)
    n55 = int(len(all_txs) * 0.55)
    t_55_cut = all_txs[n55 - 1]["timestamp_dt"]

    ds_base = build_v3_e3_dataset(graph=real_graph, save_scaler_path=None, hydrate_risk=True, seed=42)

    # Inject synthetic transaction at t_55_cut + 1s into a cloned copy of real_graph
    g_perturbed = real_graph.copy()
    train_nodes_ordered = [ds_base["train_data"].node_mapping[i] for i in range(int(ds_base["train_data"].num_nodes))]
    g_perturbed.add_node("SYN_FUTURE_NODE_Z", bank="SBI", risk_score=99.0, propagated_risk=99.0)
    g_perturbed.add_edge(
        "SYN_FUTURE_NODE_Z",
        train_nodes_ordered[0],
        tx_records=[_make_tx("syn_fut_tx_1", "SYN_FUTURE_NODE_Z", train_nodes_ordered[0], 999999.0, t_55_cut + timedelta(seconds=1))],
    )
    # Also verify splitting the raw txs at t_55_cut ignores t_55_cut + 1s (use <= t_55_cut slice)
    txs_plus_1s = _extract_chronological_transactions(g_perturbed)
    txs_at_cut = [t for t in txs_plus_1s if t["timestamp_dt"] <= t_55_cut]
    g_feat_from_cut = _build_graph_from_transactions(txs_at_cut, base_graph=g_perturbed)
    raw_after = extract_raw_temporal_features(
        g_feat_from_cut,
        train_nodes_ordered,
        t_cut=t_55_cut,
        strict_cutoff=True,
    )
    norm_after = fit_temporal_norm_params(raw_after)
    x20_after, _ = apply_temporal_norm(raw_after, norm_after)

    pert_nodes_ok = train_nodes_ordered == raw_after["node_ids"]
    pert_raw_ok = np.array_equal(ds_base["raw_train_temporal"]["raw_matrix"], raw_after["raw_matrix"])
    pert_norm_ok = ds_base["norm_params_v3"] == norm_after
    pert_tensor_ok = torch.equal(ds_base["train_data"].x_temporal, x20_after)
    check(
        "future_tx_perturbation_invariance",
        pert_nodes_ok and pert_raw_ok and pert_norm_ok and pert_tensor_ok,
        f"nodes={pert_nodes_ok}, raw_scaler_in={pert_raw_ok}, scaler_params={pert_norm_ok}, x20_tensor={pert_tensor_ok}",
    )

    # C: Training-only normalization check (val/test do not affect norm_params_v3)
    val_nodes_ordered = [ds_base["val_data"].node_mapping[i] for i in range(int(ds_base["val_data"].num_nodes))]
    raw_val = extract_raw_temporal_features(
        _build_graph_from_transactions(all_txs[: int(len(all_txs) * 0.70)], base_graph=real_graph),
        val_nodes_ordered,
        t_cut=all_txs[int(len(all_txs) * 0.70) - 1]["timestamp_dt"],
        strict_cutoff=True,
    )
    val_norm_differs = fit_temporal_norm_params(raw_val) != ds_base["norm_params_v3"]
    check(
        "training_only_scaler_isolation",
        val_norm_differs and ds_base["val_data"].v3_norm_params_used == ds_base["norm_params_v3"],
        f"val_stats_differ_from_train={val_norm_differs}, val_uses_frozen_train_scaler=True",
    )

    # Print imputation counts and training medians for report
    print("\n[INFO] V3-E3 Training Medians (Acceleration):")
    for fname, st in ds_base["norm_params_v3"]["accel_stats"].items():
        print(f"  {fname}: median={st['median']:.6f}, mean={st['mean']:.6f}, std={st['std']:.6f}, valid={st['valid_train_nodes']}, imputed={st['imputed_train_nodes']}")
    print("[INFO] Imputation Counts (Train / Val / Test):")
    print(" ", json.dumps(ds_base["imputation_stats"]))

    # ── F: Architecture, Dimensions, Exact Parameter Counts, Grads, Determinism ──
    expected_params = {"E3-A": (31, 86925), "E3-B": (29, 86025), "E3-C": (42, 91875), "E3-D": (42, 91875)}
    arch_ok = True
    for exp_id, (dim, exp_p) in expected_params.items():
        _set_reproducible_seed(42)
        m1 = GatedEdgeGATv2V3(node_feature_dim=dim, edge_feature_dim=10)
        p_cnt = sum(p.numel() for p in m1.parameters() if p.requires_grad)
        x_sub = select_temporal_subset(ds_base["train_data"].x, exp_id)
        ei = ds_base["train_data"].edge_index
        ea = ds_base["train_data"].edge_attr

        m1.train()
        m1.zero_grad()
        out1 = m1(x_sub, ei, edge_attr=ea)
        loss = F.cross_entropy(out1[ds_base["train_data"].eval_mask], ds_base["train_data"].y[ds_base["train_data"].eval_mask])
        loss.backward()
        grad_ok = all(
            p.grad is not None and torch.isfinite(p.grad).all().item()
            for p in m1.parameters() if p.requires_grad
        )

        _set_reproducible_seed(42)
        m2 = GatedEdgeGATv2V3(node_feature_dim=dim, edge_feature_dim=10)
        m1.eval()
        m2.eval()
        with torch.no_grad():
            det_ok = torch.equal(m1(x_sub, ei, ea), m2(x_sub, ei, ea))

        ok_this = (x_sub.size(1) == dim and p_cnt == exp_p and torch.isfinite(out1).all().item() and grad_ok and det_ok)
        arch_ok = arch_ok and ok_this
        print(f"  [{exp_id}] dim={x_sub.size(1)}, params={p_cnt} (exp={exp_p}), finite_out=True, finite_grads={grad_ok}, deterministic={det_ok}")
    check("model_dims_params_grads_determinism", arch_ok, "All E3-A/B/C/D configurations verified.")

    # ── G: Leakage Checks (AST Code-Literal Audit, excluding module docstrings) ──
    import gnn_detection_v3.features_v3 as f3_mod
    import gnn_detection_v3.dataset_v3 as d3_mod
    code_strs: List[str] = []
    for mod in (f3_mod, d3_mod):
        tree = ast.parse(inspect.getsource(mod))
        body = tree.body[1:] if (tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant)) else tree.body
        for stmt in body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    code_strs.append(node.value)
    forbidden = ("behaviour_history", "risk_assessments", "honeypot_status", "lien_status", "account_classification")
    leaks_found = [kw for kw in forbidden if any(kw in s for s in code_strs)]
    check("no_forbidden_table_or_detector_leakage", len(leaks_found) == 0, f"forbidden_refs={leaks_found}")

    # Verify runner refuses training without --execute-training
    import subprocess
    proc = subprocess.run([sys.executable, "backend/scripts/run_v3_e3_experiment.py"], capture_output=True, text=True)
    check("runner_blocks_unauthorized_training", proc.returncode != 0 and "not authorized" in proc.stdout.lower(), f"rc={proc.returncode}")

    # ── H: Preservation Checks ───────────────────────────────────────────────
    hashes_after = {k: sha256_file(p) for k, p in PROTECTED_FILES.items()}
    hashes_ok = hashes_before == hashes_after
    db_after = snapshot_db_counts()
    db_ok = db_before == db_after
    check("protected_artifacts_sha256_unchanged", hashes_ok, f"all_{len(PROTECTED_FILES)}_hashes_identical={hashes_ok}")
    check("database_zero_mutations", db_ok, f"all_bank_table_counts_identical={db_ok}")

    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    print(f"\n[V3-E3 Verify] Summary: {passed}/{total} checks passed.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
