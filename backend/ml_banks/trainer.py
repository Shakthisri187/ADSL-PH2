"""
Phase 3 Training Pipeline:
1. Self-Supervised Pretraining (per-bank unlabeled history <= train_end_ts):
   - SBI GRU: next-transaction amount + channel prediction
   - AXIS Transformer/TCN: temporal contrastive InfoNCE
   - IOB Autoencoder: reconstruction MSE
2. Supervised Fine-Tuning on point-in-time chronological train slice (labels joined by tx_id ONLY after feature freeze)
3. Probability Calibration (Isotonic / Platt) + MAPIE SplitConformalClassifier on disjoint cal slice
4. Unbiased test evaluation report (precision, recall, F1, PR-AUC, ROC-AUC, FPR, hard-negative FPR, Brier, calibration curve)
5. Ablation Baselines on exact same test split: SharedSingleBaselineModel & XGBoost ablation baseline
6. Artifact persistence (SHA-256) & PostgreSQL model_registry registration
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.db import get_conn
from adsl_core.logging import get_logger
from .architectures import SharedSingleBaselineModel, create_bank_architecture
from .calibration import CalibratedConformalWrapper, CalibrationMethod
from .feature_pipeline import build_chronological_bank_sequences
from .registry import register_bank_model_version

logger = get_logger(__name__)

BANK_MODELS_DIR = os.path.join(BACKEND_DIR, "models", "bank_models")
os.makedirs(BANK_MODELS_DIR, exist_ok=True)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_staggered_training_positives(bank: str, seed: int = 202612) -> int:
    """
    Ensures each bank has staggered synthetic attacker scenarios inside the training,
    calibration, and test time windows so chronological evaluation has real positives per split.
    Idempotent by seed_tag prefix.
    """
    from simulator.attacker import AdaptiveAttackerRunner
    from simulator.submission_pipeline import UnifiedSubmissionPipeline

    tag_prefix = f"P3_{bank}_{seed}_"
    with get_conn("CENTRAL") as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM simulator_runs WHERE run_id LIKE %s", (f"{tag_prefix}%",))
            if cur.fetchone()[0] >= 12:
                return 0

    with get_conn(bank) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT MIN(COALESCE(ts, transaction_timestamp)), MAX(COALESCE(ts, transaction_timestamp)) FROM transactions WHERE seed_tag = 'P1_SEED_20261214'"
            )
            r = cur.fetchone()
            t_min = r[0] or datetime(2026, 6, 15, 10, 0, 0)
            t_max = r[1] or datetime(2026, 12, 1, 20, 0, 0)

    span = max(86400.0, (t_max - t_min).total_seconds())
    runner = AdaptiveAttackerRunner(pipeline=UnifiedSubmissionPipeline())
    scenarios = [
        "smurfing_fan_out",
        "layered_cross_bank_chain",
        "circular_round_tripping",
        "mule_herd",
        "account_takeover_burst",
        "scam_push_rapid_onward",
        "rapid_cash_out",
    ]
    # Place scenarios across train (0.20..0.55), cal (0.64..0.76), and test (0.84..0.96)
    fractions = [0.22, 0.30, 0.38, 0.46, 0.54, 0.64, 0.70, 0.76, 0.84, 0.88, 0.92, 0.96]
    created = 0
    for idx, frac in enumerate(fractions):
        run_id = f"{tag_prefix}{idx:02d}"
        with get_conn("CENTRAL") as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM simulator_runs WHERE run_id = %s", (run_id,))
                if cur.fetchone():
                    continue
        sc = scenarios[idx % len(scenarios)]
        base_ts = t_min + timedelta(seconds=span * frac)
        other_banks = [b for b in ("SBI", "AXIS", "IOB") if b != bank]
        runner.run_scenario(
            scenario_id=sc,
            policy_type="scripted",
            seed=seed + idx * 17 + (0 if bank == "SBI" else (100 if bank == "AXIS" else 200)),
            param_overrides={
                "banks_used": [bank] + other_banks,
                "amount": 25000 if bank == "SBI" else (32000 if bank == "AXIS" else 48000),
                "chain_length": 4,
            },
            run_id_override=run_id,
            base_timestamp=base_ts,
        )
        created += 1
    return created


def _load_bank_training_arrays(bank: str) -> Dict[str, Any]:
    """
    Loads point-in-time features from feature_pipeline.py, then joins ground_truth labels
    strictly AFTER feature freezing. Preserves unlabeled history strictly <= train_end_ts for SSL.
    """
    pit = build_chronological_bank_sequences(bank)
    tx_ids: List[str] = pit["tx_ids"]
    timestamps: List[datetime] = pit["timestamps"]
    seqs: np.ndarray = pit["sequences"]
    sums: np.ndarray = pit["summaries"]

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT transaction_id, label, is_hard_negative
                FROM ground_truth
                WHERE entity_type = 'TRANSACTION' AND transaction_id IS NOT NULL
                """
            )
            gt_map = {r[0]: (1 if r[1] in ("MULE", "COMPROMISED") else 0, bool(r[2])) for r in cur.fetchall()}

    labeled_idx: List[int] = []
    y_list: List[int] = []
    hn_list: List[bool] = []
    for i, tid in enumerate(tx_ids):
        if tid in gt_map:
            y, is_hn = gt_map[tid]
            labeled_idx.append(i)
            y_list.append(y)
            hn_list.append(is_hn)

    labeled_idx_arr = np.asarray(labeled_idx, dtype=int)
    y_arr = np.asarray(y_list, dtype=int)
    hn_arr = np.asarray(hn_list, dtype=bool)
    l_ts = [timestamps[i] for i in labeled_idx]
    l_seq = seqs[labeled_idx_arr]
    l_sum = sums[labeled_idx_arr]

    # Strict chronological split by timestamp quantiles so train_max < cal_min <= cal_max < test_min
    n = len(l_seq)
    if n < 30:
        raise ValueError(f"Insufficient labeled transactions in {bank}: {n}")

    # Find strict chronological timestamp cutpoints preserving negatives & positives in every split
    pos_indices = np.where(y_arr == 1)[0]
    if len(pos_indices) >= 6:
        # Ensure at least ~18% of labeled samples land in test and ~15% in cal
        c1_idx = min(int(n * 0.62), int(pos_indices[int(len(pos_indices) * 0.45)]))
        c2_idx = min(int(n * 0.82), int(pos_indices[max(len(pos_indices) - 6, int(len(pos_indices) * 0.72))]))
        if c2_idx <= c1_idx:
            c1_idx, c2_idx = int(n * 0.60), int(n * 0.80)
        c1_ts = l_ts[c1_idx]
        c2_ts = l_ts[c2_idx]
        # Advance c2_ts backwards to latest boundary before c2_ts if c2_ts == l_ts[-1]
        train_mask = np.array([t <= c1_ts for t in l_ts])
        cal_mask = np.array([(t > c1_ts) and (t <= c2_ts) for t in l_ts])
        test_mask = np.array([t > c2_ts for t in l_ts])
        # Guarantee each split has both classes cleanly
        if (
            train_mask.sum() < 20
            or cal_mask.sum() < 20
            or test_mask.sum() < 20
            or (y_arr[train_mask] == 1).sum() < 2
            or (y_arr[cal_mask] == 1).sum() < 2
            or (y_arr[test_mask] == 1).sum() < 2
        ):
            i1, i2 = int(n * 0.60), int(n * 0.80)
            train_mask = np.arange(n) < i1
            cal_mask = (np.arange(n) >= i1) & (np.arange(n) < i2)
            test_mask = np.arange(n) >= i2
    else:
        i1, i2 = int(n * 0.60), int(n * 0.80)
        train_mask = np.arange(n) < i1
        cal_mask = (np.arange(n) >= i1) & (np.arange(n) < i2)
        test_mask = np.arange(n) >= i2

    train_end_ts = max(t for t, m in zip(l_ts, train_mask) if m)
    train_start_ts = min(timestamps)
    # Unlabeled SSL sequences strictly <= train_end_ts (NO calibration/test window leakage)
    ssl_mask = np.array([t <= train_end_ts for t in timestamps])
    ssl_seq = seqs[ssl_mask]
    ssl_sum = sums[ssl_mask]
    if len(ssl_seq) > 12000:
        ssl_seq = ssl_seq[-12000:]
        ssl_sum = ssl_sum[-12000:]

    return {
        "train_start_ts": train_start_ts,
        "train_end_ts": train_end_ts,
        "ssl_seq": ssl_seq,
        "ssl_sum": ssl_sum,
        "X_train_seq": l_seq[train_mask],
        "X_train_sum": l_sum[train_mask],
        "y_train": y_arr[train_mask],
        "X_cal_seq": l_seq[cal_mask],
        "X_cal_sum": l_sum[cal_mask],
        "y_cal": y_arr[cal_mask],
        "X_test_seq": l_seq[test_mask],
        "X_test_sum": l_sum[test_mask],
        "y_test": y_arr[test_mask],
        "hn_test": hn_arr[test_mask],
    }


def _pretrain_bank_ssl(bank: str, model: nn.Module, ssl_seq: np.ndarray, ssl_sum: np.ndarray, epochs: int = 4) -> float:
    """Stage 1: Self-Supervised Pretraining on strictly unlabeled history."""
    if len(ssl_seq) == 0:
        return 0.0
    ds = TensorDataset(torch.from_numpy(ssl_seq), torch.from_numpy(ssl_sum))
    loader = DataLoader(ds, batch_size=256, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    model.train()
    last_loss = 0.0

    for _ep in range(epochs):
        total_l = 0.0
        steps = 0
        for b_seq, b_sum in loader:
            opt.zero_grad()
            if bank == "SBI":
                # Predict step -1 [amt (0), upi (8), imps (9), neft (10), cash (11)]
                pred = model.forward_pretrain(b_seq)
                tgt_amt = b_seq[:, -1, 0:1]
                tgt_ch = b_seq[:, -1, 8:12]
                loss = F.mse_loss(pred[:, 0:1], tgt_amt) + F.binary_cross_entropy_with_logits(pred[:, 1:5], tgt_ch)
            elif bank == "AXIS":
                # Contrastive NT-Xent across two augmented temporal views
                v1 = b_seq + 0.04 * torch.randn_like(b_seq)
                v2 = b_seq + 0.04 * torch.randn_like(b_seq)
                mask = (torch.rand(b_seq.size(0), b_seq.size(1) - 1, 1) > 0.15).float()
                v2[:, :-1, :] = v2[:, :-1, :] * mask
                z1 = model.forward_contrastive_proj(v1)
                z2 = model.forward_contrastive_proj(v2)
                logits = torch.matmul(z1, z2.T) / 0.15
                labels = torch.arange(b_seq.size(0), dtype=torch.long)
                loss = F.cross_entropy(logits, labels)
            else:
                # IOB: reconstruction MSE
                x, x_hat, _, _ = model.forward_reconstruct(b_seq, b_sum)
                loss = F.mse_loss(x_hat, x)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_l += float(loss.item())
            steps += 1
        last_loss = total_l / max(1, steps)
    return round(last_loss, 5)


def _finetune_supervised(
    model: nn.Module,
    X_seq: np.ndarray,
    X_sum: np.ndarray,
    y: np.ndarray,
    epochs: int = 16,
) -> float:
    n_pos = max(1, int((y == 1).sum()))
    n_neg = max(1, int((y == 0).sum()))
    # Balanced sampling in training batches ONLY (cal and test remain untouched chronological distributions)
    w_pos = 1.0 / n_pos
    w_neg = 1.0 / n_neg
    sample_weights = np.where(y == 1, w_pos, w_neg).astype(np.float64)
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=max(len(y), 512), replacement=True)

    criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    ds = TensorDataset(torch.from_numpy(X_seq), torch.from_numpy(X_sum), torch.from_numpy(y.astype(np.float32)))
    loader = DataLoader(ds, batch_size=128, sampler=sampler)
    model.train()
    last_loss = 0.0
    for _ in range(epochs):
        total_l = 0.0
        steps = 0
        for b_seq, b_sum, b_y in loader:
            opt.zero_grad()
            logits = model.forward_logits(b_seq, b_sum)
            loss = criterion(logits, b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_l += float(loss.item())
            steps += 1
        last_loss = total_l / max(1, steps)
    return round(last_loss, 5)


@torch.no_grad()
def _infer_logits(model: nn.Module, X_seq: np.ndarray, X_sum: np.ndarray) -> np.ndarray:
    model.eval()
    logits_all: List[np.ndarray] = []
    for i in range(0, len(X_seq), 512):
        bs = torch.from_numpy(X_seq[i : i + 512])
        bm = torch.from_numpy(X_sum[i : i + 512])
        logits_all.append(model.forward_logits(bs, bm).cpu().numpy())
    return np.concatenate(logits_all, axis=0) if logits_all else np.zeros((0,), dtype=np.float32)


def _compute_eval_report(
    y_test: np.ndarray,
    probs: np.ndarray,
    conformal_labels: Optional[List[str]] = None,
    hn_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    y_pred = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp) / max(1, int(fp + tn))
    roc = float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) > 1 else 0.5
    pr = float(average_precision_score(y_test, probs)) if len(np.unique(y_test)) > 1 else 0.0

    hn_fpr = None
    if hn_mask is not None and hn_mask.sum() > 0:
        hn_y = y_test[hn_mask]
        hn_p = y_pred[hn_mask]
        neg_hn = hn_y == 0
        if neg_hn.sum() > 0:
            hn_fpr = round(float((hn_p[neg_hn] == 1).sum()) / float(neg_hn.sum()), 4)

    frac_pos, mean_pred = calibration_curve(y_test, np.clip(probs, 0.0, 1.0), n_bins=min(8, max(2, len(y_test) // 10)), strategy="uniform")
    conformal_breakdown = {}
    if conformal_labels is not None:
        for lbl in ("CONFIDENT_FRAUD", "CONFIDENT_GENUINE", "UNCERTAIN"):
            conformal_breakdown[lbl] = int(sum(1 for c in conformal_labels if c == lbl))

    return {
        "test_samples": int(len(y_test)),
        "positive_samples": int((y_test == 1).sum()),
        "negative_samples": int((y_test == 0).sum()),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "pr_auc": round(pr, 4),
        "roc_auc": round(roc, 4),
        "fpr": round(fpr, 4),
        "hard_negative_fpr": hn_fpr,
        "brier_score": round(float(brier_score_loss(y_test, np.clip(probs, 0.0, 1.0))), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "calibration_curve": {
            "mean_predicted_prob": [round(float(x), 4) for x in mean_pred],
            "fraction_of_positives": [round(float(x), 4) for x in frac_pos],
        },
        "conformal_breakdown": conformal_breakdown,
    }


def _train_ablation_baselines(data_by_bank: Dict[str, Dict[str, Any]], seed: int) -> Dict[str, Dict[str, Any]]:
    """
    Trains comparison baselines ONLY (not served in live fraud decisions):
    1. SharedSingleBaselineModel pooled across all 3 banks
    2. XGBoost point-in-time ablation baseline
    """
    import xgboost as xgb

    X_pool_seq = np.concatenate([d["X_train_seq"] for d in data_by_bank.values()], axis=0)
    X_pool_sum = np.concatenate([d["X_train_sum"] for d in data_by_bank.values()], axis=0)
    y_pool = np.concatenate([d["y_train"] for d in data_by_bank.values()], axis=0)

    shared_model = SharedSingleBaselineModel()
    _finetune_supervised(shared_model, X_pool_seq, X_pool_sum, y_pool, epochs=6)

    # Flattened tabular matrix for XGBoost ablation
    def _flat(seq, sm):
        return np.concatenate([seq[:, -1, :], sm], axis=1)

    xgb_clf = xgb.XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        random_state=seed,
        eval_metric="logloss",
        scale_pos_weight=max(1.0, float((y_pool == 0).sum()) / max(1, int((y_pool == 1).sum()))),
    )
    xgb_clf.fit(_flat(X_pool_seq, X_pool_sum), y_pool)

    baselines: Dict[str, Dict[str, Any]] = {}
    for bank, d in data_by_bank.items():
        sh_logits_cal = _infer_logits(shared_model, d["X_cal_seq"], d["X_cal_sum"])
        sh_logits_test = _infer_logits(shared_model, d["X_test_seq"], d["X_test_sum"])
        sh_cal = CalibratedConformalWrapper(method="platt", alpha=0.10, seed=seed).fit_and_conformalize(sh_logits_cal, d["y_cal"])
        sh_probs, _ = sh_cal.predict_with_conformal(sh_logits_test)

        xgb_probs = xgb_clf.predict_proba(_flat(d["X_test_seq"], d["X_test_sum"]))[:, 1]

        baselines[bank] = {
            "shared_single_model": _compute_eval_report(d["y_test"], sh_probs, hn_mask=d["hn_test"]),
            "xgboost_ablation_baseline": _compute_eval_report(d["y_test"], xgb_probs, hn_mask=d["hn_test"]),
        }
    return baselines


def train_all_bank_models(
    *,
    seed: int = 202612,
    calibration_method: CalibrationMethod = "platt",
    conformal_alpha: float = 0.10,
    version_tag: Optional[str] = None,
    promote: bool = True,
) -> Dict[str, Any]:
    """
    Full reproducible Phase 3 training pipeline across SBI (GRU), AXIS (Transformer/TCN), and IOB (Autoencoder+Head).
    """
    _set_seed(seed)
    v_tag = version_tag or datetime.utcnow().strftime("v%Y%m%d%H%M%S")

    for bank in ("SBI", "AXIS", "IOB"):
        ensure_staggered_training_positives(bank, seed=202612)

    data_by_bank = {b: _load_bank_training_arrays(b) for b in ("SBI", "AXIS", "IOB")}
    baselines = _train_ablation_baselines(data_by_bank, seed=seed)

    results: Dict[str, Any] = {}
    for bank in ("SBI", "AXIS", "IOB"):
        d = data_by_bank[bank]
        model = create_bank_architecture(bank)

        ssl_loss = _pretrain_bank_ssl(bank, model, d["ssl_seq"], d["ssl_sum"], epochs=5)
        sup_loss = _finetune_supervised(model, d["X_train_seq"], d["X_train_sum"], d["y_train"], epochs=14)

        cal_logits = _infer_logits(model, d["X_cal_seq"], d["X_cal_sum"])
        wrapper = CalibratedConformalWrapper(method=calibration_method, alpha=conformal_alpha, seed=seed)
        wrapper.fit_and_conformalize(cal_logits, d["y_cal"])

        test_logits = _infer_logits(model, d["X_test_seq"], d["X_test_sum"])
        test_probs, test_conf = wrapper.predict_with_conformal(test_logits)

        eval_report = _compute_eval_report(
            d["y_test"],
            test_probs,
            conformal_labels=test_conf,
            hn_mask=d["hn_test"],
        )
        eval_report["ssl_final_loss"] = ssl_loss
        eval_report["supervised_final_loss"] = sup_loss
        eval_report["baselines"] = baselines[bank]

        bank_dir = os.path.join(BANK_MODELS_DIR, bank.lower())
        os.makedirs(bank_dir, exist_ok=True)
        model_name = f"{bank.lower()}_{model.model_family.lower()}"
        model_version = f"{bank.lower()}-{v_tag}"
        ckpt_path = os.path.join(bank_dir, f"{model_version}.pt")

        torch.save(
            {
                "bank": bank,
                "model_name": model_name,
                "model_version": model_version,
                "model_family": model.model_family,
                "seed": seed,
                "state_dict": model.state_dict(),
                "calibrator": wrapper,
                "calibration_method": calibration_method,
                "conformal_alpha": conformal_alpha,
                "eval_report": eval_report,
            },
            ckpt_path,
        )

        reg_info = register_bank_model_version(
            bank_name=bank,
            model_name=model_name,
            model_version=model_version,
            model_family=model.model_family,
            artifact_path=ckpt_path,
            metrics={
                "f1": eval_report["f1"],
                "pr_auc": eval_report["pr_auc"],
                "roc_auc": eval_report["roc_auc"],
                "precision": eval_report["precision"],
                "recall": eval_report["recall"],
                "fpr": eval_report["fpr"],
                "brier_score": eval_report["brier_score"],
            },
            eval_report=eval_report,
            training_window_start=d["train_start_ts"],
            training_window_end=d["train_end_ts"],
            calibration_method=calibration_method,
            conformal_alpha=conformal_alpha,
            is_ablation_only=False,
            promote_if_active=promote,
        )
        results[bank] = {"registry": reg_info, "eval_report": eval_report}

    return results


if __name__ == "__main__":
    summary = train_all_bank_models(seed=202612, version_tag="v1.0.0", promote=True)
    print(json.dumps(summary, indent=2, default=str))
