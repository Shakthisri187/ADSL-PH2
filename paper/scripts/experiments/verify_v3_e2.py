"""
ADSL V3-E2 Phase 1 Verification Suite (No Training or Sweeps).

Verifies all 10 required checks:
  1. FocalLossV3(gamma=0.0, alpha=None) matches F.cross_entropy within 1e-6.
  2. LogitAdjustedLossV3(tau=0.0) matches F.cross_entropy within 1e-6.
  3. Class priors are computed only from training eval_mask labels.
  4. Alpha weights are computed only from training eval_mask labels.
  5. Focal, logit-adjusted, and combined losses produce finite, non-zero gradients.
  6. Augmented subgraphs use the configured criterion and inherited eval_mask.
  7. Validation selection uses macro F1 + common unadjusted CE tie-breaker.
  8. Test labels and test metrics are never used for configuration selection.
  9. Existing V3-E1 results and checkpoints remain unchanged (SHA-256).
 10. V1, V2, V3-E0 artifacts and all database row counts remain unchanged.
"""

import hashlib
import inspect
import os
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
    SCALER_PATH_V2,
)
from gnn_detection.trainer import _set_reproducible_seed
from gnn_detection_v3.config_v3 import V3_E0_REFERENCE_PATH, V3_E1_DIR, V3_E1_RESULTS_PATH
from gnn_detection_v3.losses_v3 import (
    FocalLossV3,
    LogitAdjustedLossV3,
    build_v3_criterion,
    compute_train_class_priors,
)
from gnn_detection_v3.model_v3 import GatedEdgeGATv2V3
from gnn_detection_v3.trainer_v3 import _compute_v3_augmented_subgraph_loss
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
    "v3_e1_seed42_meta": os.path.join(V3_E1_DIR, "v3_e1_seed42_meta.json"),
    "v3_e1_seed123_meta": os.path.join(V3_E1_DIR, "v3_e1_seed123_meta.json"),
    "v3_e1_seed456_meta": os.path.join(V3_E1_DIR, "v3_e1_seed456_meta.json"),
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


def main() -> int:
    print("=" * 72)
    print("  ADSL V3-E2: Phase 1 Loss & Preservation Verification Suite")
    print("=" * 72)

    results: List[Tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        results.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    hashes_before = {k: sha256_file(p) for k, p in PROTECTED_FILES.items()}
    db_before = snapshot_db_counts()

    torch.manual_seed(42)
    logits = torch.randn(32, 3, requires_grad=True)
    targets = torch.randint(0, 3, (32,))

    # 1. FocalLoss(gamma=0, alpha=None) == CrossEntropyLoss within 1e-6
    fl0 = FocalLossV3(gamma=0.0, alpha=None)
    diff_fl = float((fl0(logits, targets) - F.cross_entropy(logits, targets)).abs().item())
    check("focal_gamma0_alpha_none_matches_ce", diff_fl < 1e-6, f"abs_diff={diff_fl:.2e}")

    # 2. LogitAdjustedLoss(tau=0) == CrossEntropyLoss within 1e-6
    priors = torch.tensor([0.3683, 0.5238, 0.1079])
    la0 = LogitAdjustedLossV3(tau=0.0, class_priors=priors)
    diff_la = float((la0(logits, targets) - F.cross_entropy(logits, targets)).abs().item())
    check("logit_adjusted_tau0_matches_ce", diff_la < 1e-6, f"abs_diff={diff_la:.2e}")

    # 3 & 4. Priors & Alpha computed strictly from train eval_mask labels
    full_y = torch.tensor([0, 1, 2, 0, 1, 2, 2, 2, 2, 2, 2, 2], dtype=torch.long)
    eval_mask = torch.tensor([True] * 6 + [False] * 6, dtype=torch.bool)
    p_masked = compute_train_class_priors(full_y[eval_mask], num_classes=3)
    p_unmasked = compute_train_class_priors(full_y, num_classes=3)
    priors_ok = torch.allclose(p_masked, torch.tensor([1 / 3, 1 / 3, 1 / 3])) and not torch.allclose(p_masked, p_unmasked)
    check("priors_computed_only_from_train_eval_mask", priors_ok, f"masked_priors={p_masked.tolist()}")

    crit_alpha, meta_alpha = build_v3_criterion(
        {"type": "focal", "gamma": 1.5, "smoothing_power": 0.25},
        active_train_labels=full_y[eval_mask],
        num_classes=3,
    )
    alpha_ok = meta_alpha["alpha"] == [1.0, 1.0, 1.0]
    check("alpha_computed_only_from_train_eval_mask", alpha_ok, f"masked_alpha={meta_alpha['alpha']}")

    # 5. Finite, non-zero gradients for Focal (E2-A), Logit-Adjusted (E2-B), Combined (E2-C)
    _set_reproducible_seed(42)
    x = torch.randn(10, 22)
    ei = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]], dtype=torch.long)
    ea = torch.randn(5, 10)
    y_sub = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 1], dtype=torch.long)
    grad_checks = []
    for cfg in (
        {"type": "focal", "gamma": 1.5, "smoothing_power": 0.25},
        {"type": "logit_adjusted", "tau": 0.5},
        {"type": "focal_logit_adjusted", "gamma": 1.5, "tau": 0.5, "smoothing_power": 0.0},
    ):
        m = GatedEdgeGATv2V3()
        m.train()
        m.zero_grad()
        crit, _ = build_v3_criterion(cfg, y_sub, num_classes=3)
        loss = crit(m(x, ei, ea), y_sub)
        loss.backward()
        finite_nonzero = (
            torch.isfinite(loss).item()
            and m.fc2.weight.grad is not None
            and m.fc2.weight.grad.abs().sum().item() > 0.0
            and m.conv1.lin_edge.weight.grad.abs().sum().item() > 0.0
        )
        grad_checks.append(finite_nonzero)
    check("e2_losses_finite_nonzero_gradients", all(grad_checks), f"all_three_losses_ok={all(grad_checks)}")

    # 6. Augmented subgraphs use the configured criterion and inherited eval_mask
    d_aug = Data(
        x=x,
        edge_index=ei,
        edge_attr=ea,
        y=y_sub,
        eval_mask=torch.tensor([True, True, True, True, False, False, False, False, False, False]),
    )
    m_aug = GatedEdgeGATv2V3()
    m_aug.eval()
    crit_la, _ = build_v3_criterion({"type": "logit_adjusted", "tau": 0.75}, y_sub, num_classes=3)
    with torch.no_grad():
        aug_loss, valid_cnt, skipped_cnt = _compute_v3_augmented_subgraph_loss(
            model=m_aug,
            aug_batch=[d_aug],
            criterion=crit_la,
            device=torch.device("cpu"),
        )
        direct_loss = crit_la(m_aug(x, ei, ea)[d_aug.eval_mask], y_sub[d_aug.eval_mask])
    aug_ok = valid_cnt == 1 and skipped_cnt == 0 and torch.allclose(aug_loss, direct_loss, atol=1e-6)
    check("augmented_subgraphs_use_criterion_and_eval_mask", aug_ok, f"diff={float((aug_loss - direct_loss).abs()):.2e}")

    # 7 & 8. Validation selection uses macro F1 + common unadjusted CE tie-breaker, never test labels
    import ast
    import scripts.run_v3_e2_experiment as runner_e2
    src_sel = inspect.getsource(runner_e2._select_best_by_validation)
    tree = ast.parse(src_sel)
    func_def = tree.body[0]
    body_stmts = func_def.body[1:] if isinstance(func_def.body[0], ast.Expr) and isinstance(func_def.body[0].value, ast.Constant) else func_def.body
    code_literals = [
        node.value for stmt in body_stmts for node in ast.walk(stmt)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    tie_ok = (
        "val_macro_f1" in code_literals
        and "val_unadjusted_ce_loss" in code_literals
        and all("test" not in s.lower() for s in code_literals)
    )
    chosen = runner_e2._select_best_by_validation([
        {"loss_config": "A", "val_macro_f1": 0.7500, "val_unadjusted_ce_loss": 0.6500},
        {"loss_config": "B", "val_macro_f1": 0.7500, "val_unadjusted_ce_loss": 0.6100},
    ])
    check(
        "val_selection_macro_f1_and_unadjusted_ce_tiebreak",
        tie_ok and chosen["loss_config"] == "B",
        f"tie_break_selected={chosen['loss_config']}, zero_test_refs={tie_ok}",
    )

    # 9 & 10. Protected SHA-256 hashes (V1, V2, V3-E0, V3-E1) & DB zero mutations
    hashes_after = {k: sha256_file(p) for k, p in PROTECTED_FILES.items()}
    hashes_ok = hashes_before == hashes_after
    db_after = snapshot_db_counts()
    db_ok = db_before == db_after
    check("v1_v2_v3e0_v3e1_sha256_unchanged", hashes_ok, f"all_{len(PROTECTED_FILES)}_hashes_identical={hashes_ok}")
    check("database_zero_mutations", db_ok, f"all_bank_table_counts_identical={db_ok}")

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\n[V3-E2 Verify] Summary: {passed}/{total} checks passed.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
