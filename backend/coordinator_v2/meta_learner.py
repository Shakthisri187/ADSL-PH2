"""
Stacking Meta-Learner + MAPIE Conformal Calibration (Stage 4):
Combines:
  - Sending bank calibrated probability & conformal confidence indicators
  - Temporal graph model risk probability
  - Fast structural/behavioral anomaly signal
  - Cross-bank, shadow-edge, and chain position signals
into ONE calibrated probability in [0.0, 1.0] and MAPIE conformal label:
  {'CONFIDENT_FRAUD', 'CONFIDENT_GENUINE', 'UNCERTAIN'}.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ml_banks.calibration import CalibratedConformalWrapper

META_FEATURES = (
    "bank_prob",
    "graph_risk",
    "anomaly_signal",
    "bank_confident_fraud",
    "bank_confident_genuine",
    "is_cross_bank",
    "shadow_ratio",
    "chain_hop_norm",
)


def build_meta_feature_vector(
    *,
    bank_prob: float,
    bank_conformal_label: str,
    graph_risk: float,
    anomaly_signal: float,
    is_cross_bank: bool,
    shadow_edge_count: int,
    ego_edge_count: int,
    chain_hop_index: int,
) -> np.ndarray:
    shadow_ratio = min(1.0, float(shadow_edge_count) / max(1.0, float(ego_edge_count) + 1.0))
    return np.array(
        [
            float(np.clip(bank_prob, 0.0, 1.0)),
            float(np.clip(graph_risk, 0.0, 1.0)),
            float(np.clip(anomaly_signal, 0.0, 1.0)),
            1.0 if bank_conformal_label == "CONFIDENT_FRAUD" else 0.0,
            1.0 if bank_conformal_label == "CONFIDENT_GENUINE" else 0.0,
            1.0 if is_cross_bank else 0.0,
            shadow_ratio,
            min(1.0, float(chain_hop_index) / 5.0),
        ],
        dtype=np.float64,
    )


class StackingMetaLearner:
    """Calibrated logistic/MLP stacker + MAPIE 1.6.0 conformal classifier."""

    def __init__(self):
        self._lock = threading.RLock()
        self.scaler: Optional[StandardScaler] = None
        self.clf: Optional[LogisticRegression] = None
        self.conformal: Optional[CalibratedConformalWrapper] = None
        self.is_trained = False
        self._try_load()

    def _artifact_path(self) -> str:
        return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "coordinator_v2", "stacking_meta.joblib"))

    def _try_load(self) -> None:
        p = self._artifact_path()
        if os.path.exists(p):
            try:
                bundle = joblib.load(p)
                self.scaler = bundle["scaler"]
                self.clf = bundle["clf"]
                self.conformal = bundle["conformal"]
                self.is_trained = True
            except Exception:
                self.is_trained = False

    def fit_and_save(self, X_train: np.ndarray, y_train: np.ndarray, X_cal: np.ndarray, y_cal: np.ndarray, seed: int = 202612) -> Dict[str, Any]:
        scaler = StandardScaler().fit(X_train)
        clf = LogisticRegression(C=1.5, class_weight="balanced", max_iter=500, random_state=seed)
        clf.fit(scaler.transform(X_train), y_train)
        cal_logits = clf.decision_function(scaler.transform(X_cal))
        conformal = CalibratedConformalWrapper(method="platt", alpha=0.10, seed=seed).fit_and_conformalize(cal_logits, y_cal)

        os.makedirs(os.path.dirname(self._artifact_path()), exist_ok=True)
        joblib.dump({"scaler": scaler, "clf": clf, "conformal": conformal}, self._artifact_path())
        with self._lock:
            self.scaler = scaler
            self.clf = clf
            self.conformal = conformal
            self.is_trained = True
        return {"saved_to": self._artifact_path(), "cal_samples": int(len(y_cal))}

    def predict(
        self,
        *,
        bank_prob: float,
        bank_conformal_label: str,
        graph_risk: float,
        anomaly_signal: float,
        is_cross_bank: bool,
        shadow_edge_count: int,
        ego_edge_count: int,
        chain_hop_index: int,
    ) -> Tuple[float, str]:
        feat = build_meta_feature_vector(
            bank_prob=bank_prob,
            bank_conformal_label=bank_conformal_label,
            graph_risk=graph_risk,
            anomaly_signal=anomaly_signal,
            is_cross_bank=is_cross_bank,
            shadow_edge_count=shadow_edge_count,
            ego_edge_count=ego_edge_count,
            chain_hop_index=chain_hop_index,
        ).reshape(1, -1)

        with self._lock:
            if not self.is_trained or self.scaler is None or self.clf is None or self.conformal is None:
                # Smooth log-odds ensemble prior until trainer fits offline stacker
                p = float(np.clip(0.45 * bank_prob + 0.35 * graph_risk + 0.20 * anomaly_signal, 0.0, 1.0))
                return round(p, 6), "UNCERTAIN"

            x_scaled = (feat[0] - self.scaler.mean_) / self.scaler.scale_
            logit = float(np.dot(x_scaled, self.clf.coef_[0]) + self.clf.intercept_[0])
            probs, labels = self.conformal.predict_with_conformal(np.array([logit], dtype=np.float64))
            return round(float(np.clip(probs[0], 0.0, 1.0)), 6), str(labels[0])


GLOBAL_META_LEARNER = StackingMetaLearner()
