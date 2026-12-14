"""
Evidently 0.7.23 Drift Detection for ADSL Phase 6:
Monitors transaction & model signal distributions against reference baseline.
Automatically triggers online retraining / update cycle when significant drift is detected.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, Optional

import pandas as pd
import pandas.core.dtypes.common as pdc

# Pandas 3.1 removed infer_dtype_from_object expected by evidently 0.7.x legacy tests import
if not hasattr(pdc, "infer_dtype_from_object"):
    pdc.infer_dtype_from_object = lambda x: pd.api.types.infer_dtype(x, skipna=False)  # type: ignore[attr-defined]

from evidently import Report
from evidently.presets import DataDriftPreset

from adsl_core.db import get_conn
from adsl_core.logging import get_logger

logger = get_logger(__name__)

DRIFT_COLUMNS = ["amount", "bank_prob", "graph_risk", "anomaly_signal", "meta_prob"]


def _load_decision_feature_windows(reference_limit: int = 80, current_limit: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                SELECT amount::double precision, bank_prob, graph_risk, anomaly_signal, meta_prob
                FROM coordinator_v2_decisions
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (reference_limit + current_limit,),
            )
            rows = cur.fetchall()
    if len(rows) < 12:
        return pd.DataFrame(), pd.DataFrame()
    df = pd.DataFrame(rows, columns=DRIFT_COLUMNS)
    current_df = df.iloc[: min(current_limit, len(df) // 2)].reset_index(drop=True)
    ref_df = df.iloc[min(current_limit, len(df) // 2) :].reset_index(drop=True)
    return ref_df, current_df


def run_evidently_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    *,
    drift_share_threshold: float = 0.40,
) -> Dict[str, Any]:
    """Runs Evidently DataDriftPreset over reference_df vs current_df and parses drifted columns & p-values."""
    if reference_df.empty or current_df.empty:
        return {
            "drifted_columns_count": 0,
            "drift_share": 0.0,
            "dataset_drift_detected": False,
            "column_p_values": {},
            "reference_count": int(len(reference_df)),
            "current_count": int(len(current_df)),
        }

    report = Report([DataDriftPreset(drift_share=drift_share_threshold)])
    snap = report.run(current_data=current_df, reference_data=reference_df)
    raw = snap.dict()

    drifted_count = 0
    drift_share = 0.0
    col_pvals: Dict[str, float] = {}

    for m in raw.get("metrics", []):
        m_name = str(m.get("metric_name", ""))
        cfg = m.get("config", {}) or {}
        val = m.get("value")
        if "DriftedColumnsCount" in m_name and isinstance(val, dict):
            drifted_count = int(round(float(val.get("count", 0.0))))
            drift_share = float(val.get("share", 0.0))
        elif "ValueDrift" in m_name:
            col = str(cfg.get("column", "unknown"))
            try:
                col_pvals[col] = round(float(val), 8)
            except Exception:
                pass

    detected = bool(drift_share >= drift_share_threshold and drifted_count >= 1)
    return {
        "drifted_columns_count": drifted_count,
        "drift_share": round(drift_share, 4),
        "dataset_drift_detected": detected,
        "column_p_values": col_pvals,
        "reference_count": int(len(reference_df)),
        "current_count": int(len(current_df)),
    }


def check_drift_and_trigger_retrain(
    *,
    reference_df: Optional[pd.DataFrame] = None,
    current_df: Optional[pd.DataFrame] = None,
    drift_share_threshold: float = 0.40,
    auto_retrain: bool = True,
) -> Dict[str, Any]:
    """Evaluates data drift via Evidently, persists run metadata, and triggers online retrain if drifted."""
    if reference_df is None or current_df is None:
        reference_df, current_df = _load_decision_feature_windows()

    drift_res = run_evidently_drift_report(
        reference_df, current_df, drift_share_threshold=drift_share_threshold
    )
    drift_id = f"DFT_{uuid.uuid4().hex[:12].upper()}"
    retrain_res = None
    triggered = False

    if drift_res["dataset_drift_detected"] and auto_retrain:
        from .online_learner import GLOBAL_ONLINE_LEARNER

        retrain_res = GLOBAL_ONLINE_LEARNER.run_online_update_cycle(
            trigger_source=f"EVIDENTLY_DRIFT:{drift_id}"
        )
        triggered = True

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO drift_detection_runs (
                    drift_id, drifted_columns_count, drift_share, dataset_drift_detected,
                    column_p_values, reference_count, current_count, triggered_retrain
                ) VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s)
                """,
                (
                    drift_id,
                    drift_res["drifted_columns_count"],
                    drift_res["drift_share"],
                    drift_res["dataset_drift_detected"],
                    json.dumps(drift_res["column_p_values"]),
                    drift_res["reference_count"],
                    drift_res["current_count"],
                    triggered,
                ),
            )
        c_conn.commit()

    logger.info(
        "evidently_drift_check",
        extra={
            "extra_fields": {
                "drift_id": drift_id,
                "detected": drift_res["dataset_drift_detected"],
                "drift_share": drift_res["drift_share"],
                "triggered_retrain": triggered,
            }
        },
    )
    return {
        "drift_id": drift_id,
        **drift_res,
        "triggered_retrain": triggered,
        "retrain_result": retrain_res,
    }
