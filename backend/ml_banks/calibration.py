"""
Platt / Isotonic Probability Calibration + MAPIE Conformal Classification Wrapper.
Outputs:
  - calibrated_probability strictly in [0.0, 1.0]
  - conformal_label in {'CONFIDENT_FRAUD', 'CONFIDENT_GENUINE', 'UNCERTAIN'}
"""

from __future__ import annotations

from typing import Literal, Tuple
import numpy as np
from mapie.classification import SplitConformalClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

CalibrationMethod = Literal["isotonic", "platt"]
ConformalLabel = Literal["CONFIDENT_FRAUD", "CONFIDENT_GENUINE", "UNCERTAIN"]


class _ScoreCalibratedEstimator(BaseEstimator, ClassifierMixin):
    """
    Sklearn-compatible estimator wrapping raw logits -> Platt/Isotonic probabilities in [0, 1].
    Passed with prefit=True into MAPIE SplitConformalClassifier.
    Input X is 2D shape (n, 1) containing raw logits/scores.
    """

    def __init__(self, method: CalibrationMethod = "isotonic"):
        self.method = method
        self.classes_ = np.array([0, 1], dtype=int)
        self.calibrator_ = None
        self.is_fitted_ = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        scores = np.asarray(X, dtype=np.float64).reshape(-1)
        y_arr = np.asarray(y, dtype=int).reshape(-1)
        # Handle edge case where calibration slice has single class cleanly
        if len(np.unique(y_arr)) < 2:
            self.calibrator_ = None
            self.is_fitted_ = True
            return self

        if self.method == "platt":
            lr = LogisticRegression(C=1.0, max_iter=500, random_state=42)
            lr.fit(scores.reshape(-1, 1), y_arr)
            self.calibrator_ = lr
        else:
            iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
            iso.fit(scores, y_arr.astype(np.float64))
            self.calibrator_ = iso
        self.is_fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = np.asarray(X, dtype=np.float64).reshape(-1)
        if self.calibrator_ is None:
            probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -20.0, 20.0)))
        elif isinstance(self.calibrator_, LogisticRegression):
            probs = self.calibrator_.predict_proba(scores.reshape(-1, 1))[:, 1]
        else:
            probs = self.calibrator_.predict(scores)
        probs = np.clip(probs, 1e-4, 1.0 - 1e-4)
        return np.column_stack([1.0 - probs, probs])

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)[:, 1]
        return (proba >= 0.5).astype(int)


class CalibratedConformalWrapper:
    """Combines Platt/Isotonic calibration with MAPIE SplitConformalClassifier."""

    def __init__(self, method: CalibrationMethod = "isotonic", alpha: float = 0.10, seed: int = 42):
        self.method: CalibrationMethod = method
        self.alpha = float(alpha)
        self.seed = int(seed)
        self.estimator = _ScoreCalibratedEstimator(method=method)
        self.mapie: SplitConformalClassifier | None = None

    def fit_and_conformalize(
        self,
        cal_logits: np.ndarray,
        cal_labels: np.ndarray,
    ) -> "CalibratedConformalWrapper":
        n = len(cal_logits)
        # Split cal slice deterministically into 50% calibrator fit + 50% MAPIE conformalize
        half = max(10, n // 2)
        if n < 20:
            # Tiny slice fallback: reuse slice when sample count < 20
            x_fit = cal_logits.reshape(-1, 1)
            y_fit = cal_labels
            x_conf = cal_logits.reshape(-1, 1)
            y_conf = cal_labels
        else:
            x_fit = cal_logits[:half].reshape(-1, 1)
            y_fit = cal_labels[:half]
            x_conf = cal_logits[half:].reshape(-1, 1)
            y_conf = cal_labels[half:]

        self.estimator.fit(x_fit, y_fit)
        # Guard if x_conf lacks both classes or tiny samples
        confidence = max(0.55, min(0.99, 1.0 - self.alpha))
        self.mapie = SplitConformalClassifier(
            estimator=self.estimator,
            confidence_level=confidence,
            conformity_score="lac",
            prefit=True,
            random_state=self.seed,
        )
        self.mapie.conformalize(x_conf, y_conf)
        return self

    def _ensure_lac_q_hat(self) -> float | None:
        q = getattr(self, "_lac_q_hat", None)
        if q is not None:
            return float(q)
        if self.mapie is None:
            return None
        mc = getattr(self.mapie, "_mapie_classifier", None)
        cs = getattr(mc, "conformity_scores_", None) if mc is not None else None
        if cs is not None and len(cs) > 0:
            n = len(cs)
            level = min(1.0, float(np.ceil((n + 1) * (1.0 - self.alpha)) / n))
            q_val = float(np.quantile(cs, level, method="higher"))
            self._lac_q_hat = q_val
            return q_val
        return None

    def predict_with_conformal(self, logits: np.ndarray) -> Tuple[np.ndarray, list[ConformalLabel]]:
        arr = np.asarray(logits, dtype=np.float64).reshape(-1)
        cal = self.estimator.calibrator_
        if isinstance(cal, LogisticRegression):
            z = cal.coef_[0, 0] * arr + cal.intercept_[0]
            probs = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
            probs = np.clip(probs, 1e-4, 1.0 - 1e-4)
        else:
            probs = np.clip(self.estimator.predict_proba(arr.reshape(-1, 1))[:, 1], 0.0, 1.0)

        if self.mapie is None:
            return probs, ["UNCERTAIN" for _ in range(len(probs))]

        q_hat = self._ensure_lac_q_hat()
        if q_hat is not None:
            labels: list[ConformalLabel] = []
            for p in probs:
                in_0 = (p <= q_hat)
                in_1 = ((1.0 - p) <= q_hat)
                if in_1 and not in_0:
                    labels.append("CONFIDENT_FRAUD")
                elif in_0 and not in_1:
                    labels.append("CONFIDENT_GENUINE")
                else:
                    labels.append("UNCERTAIN")
            return probs, labels

        _y_pred, y_set = self.mapie.predict_set(arr.reshape(-1, 1))
        labels = []
        for i in range(len(probs)):
            in_0 = bool(y_set[i, 0, 0])
            in_1 = bool(y_set[i, 1, 0])
            if in_1 and not in_0:
                labels.append("CONFIDENT_FRAUD")
            elif in_0 and not in_1:
                labels.append("CONFIDENT_GENUINE")
            else:
                labels.append("UNCERTAIN")
        return probs, labels
