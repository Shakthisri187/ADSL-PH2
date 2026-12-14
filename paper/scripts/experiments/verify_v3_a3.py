"""
ADSL V3 — A3 Phase 1 Verification Suite (No Training Executed).

Verifies:
  1. Exact masked feature indices for A3-A, A3-B, and A3-C (Combined Direct Node-Feature Ablation).
  2. Correct retained-feature LayerNorm statistics (manual match to < 1e-6) for V2 and V3.
  3. Masked output dimensions remain identically 0.0 after input_norm in train() and eval() for V2 and V3.
  4. Zero gradients through masked input dimensions, masked input_norm affine params, and first-layer masked columns.
  5. Consistent masking across train_data, val_data, test_data, and aug_data.
  6. Edge features [E, 10] remain completely unmasked and receive non-zero gradients.
  7. Protected V1, V2, E0, E1, E2, E3 SHA-256 hashes and PostgreSQL row counts remain unchanged.
  8. Runner refuses training without `--execute-training`.
"""

import hashlib
import os
import subprocess
import sys
from typing import Dict, List, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from gnn_detection.config import (
    ABLATION_RESULTS_PATH_V2,
    BENCHMARK_RESULTS_PATH_V2,
    METADATA_PATH,
    METADATA_PATH_V2,
    MODEL_PATH,
    MODEL_PATH_V2,
    NODE_FEATURE_DIM,
    SCALER_PATH_V2,
)
from gnn_detection.model import EdgeGATv2MuleDetectorV2
from gnn_detection.trainer import _set_reproducible_seed
from gnn_detection_v3.config_v3 import V3_E0_REFERENCE_PATH, V3_E1_DIR, V3_E1_RESULTS_PATH, V3_MODELS_DIR
from gnn_detection_v3.model_v3 import GatedEdgeGATv2V3
from scripts.run_v3_a3_experiment import (
    A3_CONFIGS,
    V3_A3_DIR,
    apply_a3_mask_to_dataset,
    install_a3_mask_hooks,
)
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
    "v3_e2_results": os.path.join(V3_MODELS_DIR, "e2", "v3_e2_results.json"),
    "v3_e3_results": os.path.join(V3_MODELS_DIR, "e3", "v3_e3_results.json"),
    "v3_e3_scaler": os.path.join(V3_MODELS_DIR, "e3", "v3_e3_scaler.json"),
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


def main() -> int:
    print("=" * 72)
    print("  ADSL V3 — A3 Phase 1 Verification Suite")
    print("=" * 72)

    checks: List[Tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    # Ensure isolated A3 output directory structure exists without running training
    for sub in ("v2", "e1", "e2a"):
        os.makedirs(os.path.join(V3_A3_DIR, sub), exist_ok=True)

    hashes_before = {k: sha256_file(p) for k, p in PROTECTED_FILES.items()}
    db_before = snapshot_db_counts()

    # 1. Exact masked indices & A3-C naming
    expected_idx = {
        "A3-A": [2, 3, 4, 5, 6, 13, 14, 15],
        "A3-B": [7, 8, 9, 10, 21],
        "A3-C": [2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 21],
    }
    idx_ok = all(A3_CONFIGS[k]["drop_node_indices"] == v for k, v in expected_idx.items())
    name_ok = A3_CONFIGS["A3-C"]["name"] == "Combined Direct Node-Feature Ablation"
    check("exact_a3_indices_and_naming", idx_ok and name_ok, f"indices_ok={idx_ok}, a3c_name={A3_CONFIGS['A3-C']['name']!r}")

    # 2, 3, 4: Retained-feature LayerNorm stats, zero masked output, zero masked gradients on BOTH V2 and V3
    _set_reproducible_seed(42)
    x_raw = torch.randn(16, NODE_FEATURE_DIM)
    ei = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]], dtype=torch.long)
    ea = torch.randn(6, 10)
    y = torch.randint(0, 3, (16,))

    for arch_name, model_cls in [("V2", EdgeGATv2MuleDetectorV2), ("V3", GatedEdgeGATv2V3)]:
        for a3_id, a3_cfg in A3_CONFIGS.items():
            drop_idx = a3_cfg["drop_node_indices"]
            keep_idx = [i for i in range(NODE_FEATURE_DIM) if i not in drop_idx]
            model = model_cls()
            # Set non-trivial affine weight/bias to verify affine transform on keep_idx only
            with torch.no_grad():
                model.input_norm.weight.copy_(torch.linspace(0.5, 2.0, NODE_FEATURE_DIM))
                model.input_norm.bias.copy_(torch.linspace(-0.5, 0.5, NODE_FEATURE_DIM))

            hooks = install_a3_mask_hooks(model, drop_idx)
            captured_norm_out: List[torch.Tensor] = []

            def _capture(mod, args, out):
                captured_norm_out.append(out.detach().clone())

            cap_h = model.input_norm.register_forward_hook(_capture)
            try:
                x_in = x_raw.clone()
                x_in[:, drop_idx] = 0.0
                x_in.requires_grad_(True)
                ea_in = ea.clone().detach().requires_grad_(True)

                # Eval mode check
                model.eval()
                with torch.no_grad():
                    _ = model(x_in, ei, edge_attr=ea_in)
                eval_norm = captured_norm_out[-1]
                eval_masked_zero = bool((eval_norm[:, drop_idx] == 0.0).all().item())

                # Manual retained-feature LayerNorm verification
                xk = x_in.detach()[:, keep_idx]
                mk = xk.mean(dim=-1, keepdim=True)
                vk = xk.var(dim=-1, unbiased=False, keepdim=True)
                manual_k = ((xk - mk) / torch.sqrt(vk + model.input_norm.eps)) * model.input_norm.weight.detach()[keep_idx] + model.input_norm.bias.detach()[keep_idx]
                ln_stats_ok = torch.allclose(eval_norm[:, keep_idx], manual_k, atol=1e-6)

                # Train mode + zero gradient check
                model.train()
                model.zero_grad()
                out = model(x_in, ei, edge_attr=ea_in)
                train_norm = captured_norm_out[-1]
                train_masked_zero = bool((train_norm[:, drop_idx] == 0.0).all().item())

                loss = F.cross_entropy(out, y)
                loss.backward()

                x_grad_zero = x_in.grad is not None and bool((x_in.grad[:, drop_idx] == 0.0).all().item())
                ln_w_grad_zero = model.input_norm.weight.grad is not None and bool((model.input_norm.weight.grad[drop_idx] == 0.0).all().item())
                ln_b_grad_zero = model.input_norm.bias.grad is not None and bool((model.input_norm.bias.grad[drop_idx] == 0.0).all().item())
                first_layer_cols_zero = (
                    bool((model.conv1.lin_l.weight.grad[:, drop_idx] == 0.0).all().item())
                    and bool((model.conv1.lin_r.weight.grad[:, drop_idx] == 0.0).all().item())
                    and bool((model.res1.weight.grad[:, drop_idx] == 0.0).all().item())
                )
                if isinstance(model, GatedEdgeGATv2V3):
                    first_layer_cols_zero = first_layer_cols_zero and bool((model.ego_fc1.weight.grad[:, drop_idx] == 0.0).all().item())
                edge_grad_nonzero = ea_in.grad is not None and ea_in.grad.abs().sum().item() > 0.0

                ok = (
                    eval_masked_zero
                    and train_masked_zero
                    and ln_stats_ok
                    and x_grad_zero
                    and ln_w_grad_zero
                    and ln_b_grad_zero
                    and first_layer_cols_zero
                    and edge_grad_nonzero
                )
                check(
                    f"mask_layernorm_and_zero_grads_{arch_name}_{a3_id}",
                    ok,
                    f"ln_ok={ln_stats_ok}, zero_out={eval_masked_zero and train_masked_zero}, "
                    f"zero_grads={x_grad_zero and ln_w_grad_zero and ln_b_grad_zero and first_layer_cols_zero}, edge_grad={edge_grad_nonzero}",
                )
            finally:
                cap_h.remove()
                for h in hooks:
                    h.remove()

    # 5 & 6: Consistent masking across train, val, test, and aug_data + untouched edge_attr
    syn_ds = {
        "train_data": Data(x=x_raw.clone(), edge_index=ei, edge_attr=ea.clone(), y=y),
        "val_data": Data(x=x_raw.clone(), edge_index=ei, edge_attr=ea.clone(), y=y),
        "test_data": Data(x=x_raw.clone(), edge_index=ei, edge_attr=ea.clone(), y=y),
        "aug_data": [Data(x=x_raw.clone(), edge_index=ei, edge_attr=ea.clone(), y=y)],
    }
    drop_c = A3_CONFIGS["A3-C"]["drop_node_indices"]
    masked_ds = apply_a3_mask_to_dataset(syn_ds, drop_c)
    all_splits_masked = (
        bool((masked_ds["train_data"].x[:, drop_c] == 0.0).all().item())
        and bool((masked_ds["val_data"].x[:, drop_c] == 0.0).all().item())
        and bool((masked_ds["test_data"].x[:, drop_c] == 0.0).all().item())
        and bool((masked_ds["aug_data"][0].x[:, drop_c] == 0.0).all().item())
    )
    edges_untouched = (
        torch.equal(masked_ds["train_data"].edge_attr, ea)
        and torch.equal(masked_ds["val_data"].edge_attr, ea)
        and torch.equal(masked_ds["test_data"].edge_attr, ea)
        and torch.equal(masked_ds["aug_data"][0].edge_attr, ea)
    )
    check(
        "consistent_masking_and_untouched_edge_attr",
        all_splits_masked and edges_untouched,
        f"all_splits_masked={all_splits_masked}, edges_untouched={edges_untouched}",
    )

    # 7. Runner blocks unauthorized training
    proc = subprocess.run([sys.executable, "backend/scripts/run_v3_a3_experiment.py"], capture_output=True, text=True)
    check("runner_blocks_unauthorized_training", proc.returncode != 0 and "not authorized" in proc.stdout.lower(), f"rc={proc.returncode}")

    # 8. Preservation checks
    hashes_after = {k: sha256_file(p) for k, p in PROTECTED_FILES.items()}
    hashes_ok = hashes_before == hashes_after
    db_after = snapshot_db_counts()
    db_ok = db_before == db_after
    check("protected_artifacts_sha256_unchanged", hashes_ok, f"all_{len(PROTECTED_FILES)}_hashes_identical={hashes_ok}")
    check("database_zero_mutations", db_ok, f"all_bank_table_counts_identical={db_ok}")

    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    print(f"\n[V3-A3 Verify] Summary: {passed}/{total} checks passed.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
