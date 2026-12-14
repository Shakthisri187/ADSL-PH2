"""
Per-Bank Learned Inference Service & Hot-Reload Registry Cache.
Each bank loads ONLY its own active checkpoint from model_registry:
  - SBI -> SBIGRUSequenceModel
  - AXIS -> AXISTransformerTCNModel
  - IOB -> IOBAutoencoderClassifier
Outputs calibrated_probability in [0.0, 1.0] and MAPIE conformal_label in
{'CONFIDENT_FRAUD', 'CONFIDENT_GENUINE', 'UNCERTAIN'}.
Never queries ground_truth at inference time.
"""

from __future__ import annotations

import os
import sys
import threading
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import numpy as np
import torch

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.logging import get_logger
from .architectures import create_bank_architecture
from .calibration import CalibratedConformalWrapper
from .feature_pipeline import extract_features_at_timestamp
from .registry import compute_file_sha256, get_active_model_record

logger = get_logger(__name__)


class BankModelPredictor:
    def __init__(self, bank_name: str):
        self.bank_name = bank_name.strip().upper()
        self._lock = threading.RLock()
        self._loaded_version: Optional[str] = None
        self._loaded_hash: Optional[str] = None
        self._model_family: Optional[str] = None
        self._model: Optional[torch.nn.Module] = None
        self._wrapper: Optional[CalibratedConformalWrapper] = None
        self._eval_report: Dict[str, Any] = {}

    def ensure_loaded(self, force_reload: bool = False) -> bool:
        with self._lock:
            if (not force_reload) and self._model is not None and self._loaded_version is not None:
                return True
            rec = get_active_model_record(self.bank_name)
            if not rec:
                return False
            ver = rec["model_version"]
            ckpt_path = rec["artifact_path"]
            if not os.path.exists(ckpt_path):
                logger.warning("Model checkpoint missing", extra={"extra_fields": {"bank": self.bank_name, "path": ckpt_path}})
                return False
            if rec.get("artifact_hash") and compute_file_sha256(ckpt_path) != rec["artifact_hash"]:
                logger.error("Model checkpoint SHA-256 mismatch!", extra={"extra_fields": {"bank": self.bank_name, "version": ver}})
                return False

            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = create_bank_architecture(self.bank_name)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._model = model
            self._wrapper = ckpt["calibrator"]
            self._loaded_version = ver
            self._loaded_hash = rec.get("artifact_hash")
            self._model_family = ckpt.get("model_family", model.model_family)
            self._eval_report = ckpt.get("eval_report", {})
            return True

    def status(self) -> Dict[str, Any]:
        loaded = self.ensure_loaded()
        return {
            "bank": self.bank_name,
            "loaded": loaded,
            "model_version": self._loaded_version,
            "model_family": self._model_family,
            "artifact_hash": self._loaded_hash,
            "eval_metrics": {
                k: self._eval_report.get(k)
                for k in ("precision", "recall", "f1", "pr_auc", "roc_auc", "fpr", "brier_score")
            } if self._eval_report else {},
        }

    def predict_transaction(
        self,
        *,
        account_id: str,
        amount: int,
        channel: str,
        tx_ts: Optional[datetime] = None,
        counterpart_id: str = "",
        is_outgoing: bool = True,
        is_cross_bank: bool = False,
        device_ip: str = "",
        exclude_transaction_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not self.ensure_loaded():
            return {
                "bank": self.bank_name,
                "model_loaded": False,
                "model_version": "untrained",
                "model_family": "NONE",
                "calibrated_probability": 0.5,
                "conformal_label": "UNCERTAIN",
            }

        ref_ts = (tx_ts or datetime.now(timezone.utc).replace(tzinfo=None)).replace(microsecond=0)
        seq, summary = extract_features_at_timestamp(
            self.bank_name,
            account_id,
            amount=amount,
            channel=channel,
            tx_ts=ref_ts,
            counterpart_id=counterpart_id,
            is_outgoing=is_outgoing,
            is_cross_bank=is_cross_bank,
            device_ip=device_ip,
            exclude_transaction_id=exclude_transaction_id,
        )
        return self.predict_from_features(seq, summary)

    @torch.no_grad()
    def predict_from_features(self, seq: np.ndarray, summary: np.ndarray) -> Dict[str, Any]:
        with self._lock:
            if not self.ensure_loaded():
                return {
                    "bank": self.bank_name,
                    "model_loaded": False,
                    "model_version": "untrained",
                    "model_family": "NONE",
                    "calibrated_probability": 0.5,
                    "conformal_label": "UNCERTAIN",
                }
            b_seq = torch.from_numpy(seq.astype(np.float32)).unsqueeze(0)
            b_sum = torch.from_numpy(summary.astype(np.float32)).unsqueeze(0)
            logit = float(self._model.forward_logits(b_seq, b_sum).squeeze().item())
            probs, conf_labels = self._wrapper.predict_with_conformal(np.array([logit], dtype=np.float64))
            cal_p = float(np.clip(probs[0], 0.0, 1.0))
            return {
                "bank": self.bank_name,
                "model_loaded": True,
                "model_version": self._loaded_version,
                "model_family": self._model_family,
                "calibrated_probability": round(cal_p, 6),
                "conformal_label": conf_labels[0],
            }


BANK_PREDICTORS: Dict[str, BankModelPredictor] = {
    b: BankModelPredictor(b) for b in ("SBI", "AXIS", "IOB")
}


def reload_bank_predictor(bank_name: str) -> Dict[str, Any]:
    pred = BANK_PREDICTORS[bank_name.strip().upper()]
    pred.ensure_loaded(force_reload=True)
    return pred.status()


def score_submission_with_bank_model(payload: Dict[str, Any]):
    """
    Submission pipeline callback backed by the sender bank's own calibrated learned model + MAPIE.
    Maps conformal prediction set directly to lifecycle decision (NO static score cutoffs):
      CONFIDENT_FRAUD   -> LIEN
      UNCERTAIN         -> WATCH
      CONFIDENT_GENUINE -> ALLOW
    """
    from simulator.submission_pipeline import DecisionOutcome

    # Strictly derive account lookup from raw request-free payload OR bank lookup if provided via scorer wrapper
    bank = str(payload.get("source_bank", "SBI")).upper()
    account_id = str(payload.get("sender_account_id", ""))
    tx_ts_raw = payload.get("tx_timestamp")
    tx_ts = datetime.fromisoformat(tx_ts_raw) if isinstance(tx_ts_raw, str) else tx_ts_raw
    pred = BANK_PREDICTORS[bank].predict_transaction(
        account_id=account_id,
        amount=int(payload.get("amount", 1000)),
        channel=str(payload.get("channel", "UPI")),
        tx_ts=tx_ts,
        counterpart_id=str(payload.get("receiver_account_id", "")),
        is_outgoing=True,
        is_cross_bank=bool(payload.get("is_cross_bank", False)),
        device_ip=str(payload.get("device_ip", "")),
        exclude_transaction_id=payload.get("transaction_id"),
    )
    if not pred["model_loaded"]:
        return DecisionOutcome(
            decision="ALLOW",
            model_version="untrained-coldstart",
            confidence=float(pred["calibrated_probability"]),
            metadata={"conformal_label": pred["conformal_label"], "model_family": "NONE", "bank": bank},
        )
    clabel = pred["conformal_label"]
    decision = "LIEN" if clabel == "CONFIDENT_FRAUD" else ("WATCH" if clabel == "UNCERTAIN" else "ALLOW")
    return DecisionOutcome(
        decision=decision,
        model_version=str(pred["model_version"]),
        confidence=float(pred["calibrated_probability"]),
        metadata={"conformal_label": clabel, "model_family": pred["model_family"], "bank": bank},
    )
