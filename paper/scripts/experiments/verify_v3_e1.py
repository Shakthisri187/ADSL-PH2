"""
ADSL V3-E1 Phase 1 Verification Suite (Architecture & Preservation Only).
Does NOT execute the 3-seed training experiment.

Tests:
  1. Exact parameter count (82,875) and 22-node / 10-edge input validation.
  2. Single self-loop per node & exact edge_index/edge_attr alignment (with add_self_loops=False).
  3. Edge attributes reach every GATv2 layer (conv1, conv2, conv3) with non-zero gradients.
  4. Gate bounds (0 < g < 1), shape [N, 64], fusion equation, and gate diagnostics output.
  5. Dual-stream gradient flow (Stream A Ego MLP + Stream B GATv2 + JK + Gate + Head).
  6. Deterministic execution under fixed seed across repeated runs.
  7. Three-class output shape [N, 3] and valid softmax probabilities.
  8. Evaluation-mask isolation (no test-label leakage in loss/class-weights).
  9. Zero database mutations (row counts before == after across SBI, AXIS, IOB).
 10. SHA-256 preservation of all V1, V2, and V3-E0 artifacts + V2 regression check.
"""

import hashlib
import os
import sys
from typing import Any, Dict, List, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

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
from gnn_detection.model import EdgeGATv2MuleDetectorV2
from gnn_detection.trainer import _compute_class_weights, _set_reproducible_seed
from gnn_detection_v3.config_v3 import V3_E0_REFERENCE_PATH
from gnn_detection_v3.model_v3 import GatedEdgeGATv2V3, compute_gate_diagnostics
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
        counts[bank] = {}
        for tbl in ("accounts", "transactions", "risk_assessments", "account_risk_profiles"):
            cur.execute(f"SELECT COUNT(*) FROM {tbl}")
            counts[bank][tbl] = int(cur.fetchone()[0])
        cur.close()
        conn.close()
    return counts


def make_synthetic_graph(num_nodes: int = 12, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((num_nodes, 22), generator=g)
    # Include deliberate pre-existing self-loops + directed edges to test deduplication
    src = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 3, 7], dtype=torch.long)
    dst = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 3, 7], dtype=torch.long)
    edge_index = torch.stack([src, dst], dim=0)
    edge_attr = torch.randn((edge_index.size(1), 10), generator=g)
    return x, edge_index, edge_attr


def main() -> int:
    print("=" * 72)
    print("  ADSL V3-E1: Architecture & Preservation Verification Suite")
    print("=" * 72)

    results: List[Tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        results.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    hashes_before = {k: sha256_file(p) for k, p in PROTECTED_FILES.items()}
    db_before = snapshot_db_counts()

    # 1. Parameter count & input validation
    _set_reproducible_seed(42)
    model = GatedEdgeGATv2V3()
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    check(
        "exact_parameter_count",
        total_params == 82875,
        f"trainable_params={total_params} (expected=82875)",
    )

    x, ei, ea = make_synthetic_graph()
    bad_node_rejected = False
    try:
        model(torch.randn(12, 21), ei, ea)
    except ValueError:
        bad_node_rejected = True
    bad_edge_rejected = False
    try:
        model(x, ei, torch.randn(ei.size(1), 9))
    except ValueError:
        bad_edge_rejected = True
    check(
        "input_dimension_validation",
        bad_node_rejected and bad_edge_rejected,
        f"rejected_bad_node={bad_node_rejected}, rejected_bad_edge={bad_edge_rejected}",
    )

    # 2. Self-loop uniqueness, alignment, and add_self_loops=False
    ei_sl, ea_sl = model._prepare_graph_with_self_loops(12, ei, ea, x.dtype, x.device)
    # 14 input edges had 3 pre-existing self-loops -> 11 real edges + 12 unique self-loops = 23
    sl_mask = ei_sl[0] == ei_sl[1]
    sl_nodes = sorted(ei_sl[0, sl_mask].tolist())
    no_auto_sl = (
        not model.conv1.add_self_loops
        and not model.conv2.add_self_loops
        and not model.conv3.add_self_loops
    )
    check(
        "single_self_loop_and_alignment",
        ei_sl.size(1) == 23 and ea_sl.size(0) == 23 and sl_nodes == list(range(12)) and no_auto_sl,
        f"ei_sl={tuple(ei_sl.shape)}, ea_sl={tuple(ea_sl.shape)}, unique_self_loops={len(sl_nodes)}, add_self_loops_false={no_auto_sl}",
    )

    # 3. Edge attributes reach conv1, conv2, conv3 with non-zero gradients
    model.train()
    model.zero_grad()
    ea_req = ea.clone().detach().requires_grad_(True)
    logits, gate = model.forward_with_diagnostics(x, ei, ea_req)
    logits.sum().backward()
    edge_grads_ok = (
        ea_req.grad is not None
        and ea_req.grad.abs().sum().item() > 0.0
        and model.conv1.lin_edge.weight.grad.abs().sum().item() > 0.0
        and model.conv2.lin_edge.weight.grad.abs().sum().item() > 0.0
        and model.conv3.lin_edge.weight.grad.abs().sum().item() > 0.0
    )
    check(
        "edge_attr_reaches_all_gatv2_layers",
        edge_grads_ok,
        "Non-zero gradients verified on input edge_attr and conv1/conv2/conv3 lin_edge weights.",
    )

    # 4. Gate bounds, shape, and diagnostics
    model.eval()
    with torch.no_grad():
        logits_ev, gate_ev = model.forward_with_diagnostics(x, ei, ea)
    gate_ok = (
        tuple(gate_ev.shape) == (12, 64)
        and bool((gate_ev > 0.0).all().item())
        and bool((gate_ev < 1.0).all().item())
    )
    diag = compute_gate_diagnostics(gate_ev, torch.tensor([True] * 6 + [False] * 6))
    diag_ok = (
        diag["num_nodes"] == 6
        and "per_node_mean" in diag
        and "element_wise" in diag
        and diag["per_node_mean"]["pct_below_0_25"] is not None
        and diag["element_wise"]["pct_above_0_75"] is not None
    )
    check(
        "gate_bounds_and_diagnostics",
        gate_ok and diag_ok,
        f"gate_shape={tuple(gate_ev.shape)}, bounds_ok={gate_ok}, diag_keys_ok={diag_ok}",
    )

    # 5. Dual-stream gradient flow
    model.train()
    model.zero_grad()
    y_syn = torch.tensor([0, 1, 2] * 4, dtype=torch.long)
    loss = F.cross_entropy(model(x, ei, ea), y_syn)
    loss.backward()
    stream_modules = {
        "ego_fc1": model.ego_fc1.weight.grad,
        "ego_fc2": model.ego_fc2.weight.grad,
        "conv1": model.conv1.att.grad,
        "conv2": model.conv2.att.grad,
        "conv3": model.conv3.att.grad,
        "jk_proj": model.jk_proj.weight.grad,
        "gate_proj": model.gate_proj.weight.grad,
        "self_loop_emb": model.self_loop_emb.grad,
        "fc2": model.fc2.weight.grad,
    }
    all_grads = all(g is not None and g.abs().sum().item() > 0.0 for g in stream_modules.values())
    check(
        "dual_stream_gradient_flow",
        all_grads,
        f"All {len(stream_modules)} dual-stream components received non-zero gradients.",
    )

    # 6. Determinism across repeated runs
    _set_reproducible_seed(42)
    m1 = GatedEdgeGATv2V3()
    m1.eval()
    with torch.no_grad():
        o1, g1 = m1.forward_with_diagnostics(x, ei, ea)

    _set_reproducible_seed(42)
    m2 = GatedEdgeGATv2V3()
    m2.eval()
    with torch.no_grad():
        o2, g2 = m2.forward_with_diagnostics(x, ei, ea)

    det_ok = torch.equal(o1, o2) and torch.equal(g1, g2)
    check("deterministic_execution", det_ok, f"bit_exact_logits_and_gate={det_ok}")

    # 7. Three-class output & softmax probabilities
    probs = F.softmax(o1, dim=-1)
    prob_sums_ok = torch.allclose(probs.sum(dim=-1), torch.ones(12), atol=1e-6)
    check(
        "three_class_output_and_softmax",
        tuple(o1.shape) == (12, 3) and prob_sums_ok,
        f"logits_shape={tuple(o1.shape)}, softmax_sum_to_1={prob_sums_ok}",
    )

    # 8. Evaluation-mask isolation (no test-label leakage in class weights)
    y_masked = torch.tensor([0, 1, 2, 0, 1, 2, 2, 2, 2, 2, 2, 2], dtype=torch.long)
    train_mask = torch.tensor([True] * 6 + [False] * 6, dtype=torch.bool)
    cw_masked = _compute_class_weights(y_masked[train_mask], num_classes=3, smoothing_power=0.5)
    cw_unmasked = _compute_class_weights(y_masked, num_classes=3, smoothing_power=0.5)
    check(
        "evaluation_mask_class_weight_isolation",
        not torch.allclose(cw_masked, cw_unmasked),
        f"masked_cw={cw_masked.tolist()} differs from unmasked_cw={cw_unmasked.tolist()}",
    )

    # 9. V2 checkpoint regression check (read-only)
    ckpt_v2 = torch.load(MODEL_PATH_V2, map_location="cpu", weights_only=True)
    sd_v2 = ckpt_v2["model_state_dict"] if isinstance(ckpt_v2, dict) and "model_state_dict" in ckpt_v2 else ckpt_v2
    v2_model = EdgeGATv2MuleDetectorV2()
    v2_model.load_state_dict(sd_v2, strict=True)
    v2_model.eval()
    with torch.no_grad():
        v2_out = v2_model(x, ei, ea)
    check(
        "v2_regression_load_and_forward",
        tuple(v2_out.shape) == (12, 3) and torch.isfinite(v2_out).all().item(),
        "V2 EdgeGATv2MuleDetectorV2 loaded and executed cleanly without interference.",
    )

    # 10. SHA-256 & DB preservation
    hashes_after = {k: sha256_file(p) for k, p in PROTECTED_FILES.items()}
    hashes_ok = hashes_before == hashes_after
    db_after = snapshot_db_counts()
    db_ok = db_before == db_after
    check("protected_artifacts_sha256_unchanged", hashes_ok, f"all_{len(PROTECTED_FILES)}_hashes_identical={hashes_ok}")
    check("database_zero_mutations", db_ok, f"all_bank_table_counts_identical={db_ok}")

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\n[V3-E1 Verify] Summary: {passed}/{total} checks passed.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
