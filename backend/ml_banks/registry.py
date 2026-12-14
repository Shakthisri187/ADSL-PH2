"""
PostgreSQL Model Registry with SHA-256 artifact verification, versioning, promotion, and rollback.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_core.audit import append_audit_log_with_conn
from adsl_core.db import get_conn
from adsl_core.errors import NotFoundError, ValidationError


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def register_bank_model_version(
    *,
    bank_name: str,
    model_name: str,
    model_version: str,
    model_family: str,
    artifact_path: str,
    metrics: Dict[str, Any],
    eval_report: Dict[str, Any],
    training_window_start: Optional[datetime],
    training_window_end: Optional[datetime],
    calibration_method: str = "isotonic",
    conformal_alpha: float = 0.10,
    is_ablation_only: bool = False,
    promote_if_active: bool = True,
) -> Dict[str, Any]:
    artifact_hash = compute_file_sha256(artifact_path)
    model_id = f"MOD_{uuid.uuid4().hex[:12].upper()}"
    status = "ACTIVE" if (promote_if_active and not is_ablation_only) else ("ARCHIVED" if is_ablation_only else "CANDIDATE")

    with get_conn("CENTRAL") as conn:
        with conn.cursor() as cur:
            if status == "ACTIVE":
                cur.execute(
                    """
                    UPDATE model_registry
                    SET status = 'ARCHIVED'
                    WHERE model_name = %s AND status = 'ACTIVE'
                    """,
                    (model_name,),
                )
            cur.execute(
                """
                INSERT INTO model_registry (
                    model_id, model_name, model_version, model_family, bank_name,
                    status, artifact_path, artifact_hash, metrics, eval_report,
                    training_window_start, training_window_end,
                    calibration_method, conformal_alpha, is_ablation_only,
                    promoted_at
                ) VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s::jsonb, %s::jsonb,
                    %s, %s, %s, %s, %s,
                    CASE WHEN %s = 'ACTIVE' THEN CURRENT_TIMESTAMP ELSE NULL END
                )
                """,
                (
                    model_id, model_name, model_version, model_family, bank_name.upper(),
                    status, artifact_path, artifact_hash,
                    json.dumps(metrics, default=str), json.dumps(eval_report, default=str),
                    training_window_start, training_window_end,
                    calibration_method, conformal_alpha, is_ablation_only,
                    status,
                ),
            )
            append_audit_log_with_conn(
                conn,
                actor="ml_model_registry",
                action=f"MODEL_REGISTERED_{status}",
                resource_type="MODEL",
                resource_id=model_version,
                bank_scope=bank_name.upper(),
                payload={"model_name": model_name, "artifact_hash": artifact_hash, "metrics": metrics},
            )

    return {
        "model_id": model_id,
        "model_name": model_name,
        "model_version": model_version,
        "bank_name": bank_name.upper(),
        "status": status,
        "artifact_hash": artifact_hash,
        "artifact_path": artifact_path,
    }


def promote_model_version(model_name: str, target_version: str, actor: str = "OPERATOR") -> Dict[str, Any]:
    with get_conn("CENTRAL") as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT bank_name, artifact_path, artifact_hash FROM model_registry WHERE model_name = %s AND model_version = %s",
                (model_name, target_version),
            )
            row = cur.fetchone()
            if not row:
                raise NotFoundError(f"Model {model_name} version {target_version} not found")
            bank_name, artifact_path, artifact_hash = row
            if not os.path.exists(artifact_path):
                raise ValidationError(f"Artifact missing on disk: {artifact_path}")
            if artifact_hash and compute_file_sha256(artifact_path) != artifact_hash:
                raise ValidationError(f"Artifact SHA-256 verification failed for {target_version}")

            cur.execute(
                "UPDATE model_registry SET status = 'ARCHIVED' WHERE model_name = %s AND status = 'ACTIVE'",
                (model_name,),
            )
            cur.execute(
                "UPDATE model_registry SET status = 'ACTIVE', promoted_at = CURRENT_TIMESTAMP WHERE model_name = %s AND model_version = %s",
                (model_name, target_version),
            )
            append_audit_log_with_conn(
                conn,
                actor=actor,
                action="MODEL_PROMOTED",
                resource_type="MODEL",
                resource_id=target_version,
                bank_scope=bank_name or "CONSORTIUM",
                payload={"model_name": model_name, "artifact_hash": artifact_hash},
            )
    if bank_name and bank_name.upper() in ("SBI", "AXIS", "IOB"):
        try:
            from .predictor import reload_bank_predictor
            reload_bank_predictor(bank_name.upper())
        except Exception:
            pass
    return {"model_name": model_name, "active_version": target_version, "bank_name": bank_name, "status": "ACTIVE"}


def rollback_model_version(
    model_name: str,
    target_version: Optional[str] = None,
    actor: str = "OPERATOR",
) -> Dict[str, Any]:
    with get_conn("CENTRAL") as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT model_version, bank_name FROM model_registry WHERE model_name = %s AND status = 'ACTIVE'",
                (model_name,),
            )
            active_row = cur.fetchone()
            current_active = active_row[0] if active_row else None

            if target_version is None:
                cur.execute(
                    """
                    SELECT model_version, bank_name, artifact_path, artifact_hash
                    FROM model_registry
                    WHERE model_name = %s AND status IN ('ARCHIVED', 'ROLLED_BACK', 'CANDIDATE')
                      AND model_version <> COALESCE(%s, '')
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (model_name, current_active),
                )
            else:
                cur.execute(
                    """
                    SELECT model_version, bank_name, artifact_path, artifact_hash
                    FROM model_registry
                    WHERE model_name = %s AND model_version = %s
                    """,
                    (model_name, target_version),
                )
            target_row = cur.fetchone()
            if not target_row:
                raise NotFoundError(f"No rollback target available for {model_name}")
            chosen_ver, bank_name, artifact_path, artifact_hash = target_row

            if not os.path.exists(artifact_path):
                raise ValidationError(f"Rollback artifact missing: {artifact_path}")
            if artifact_hash and compute_file_sha256(artifact_path) != artifact_hash:
                raise ValidationError(f"Rollback artifact hash mismatch for {chosen_ver}")

            if current_active:
                cur.execute(
                    "UPDATE model_registry SET status = 'ROLLED_BACK' WHERE model_name = %s AND model_version = %s",
                    (model_name, current_active),
                )
            cur.execute(
                """
                UPDATE model_registry
                SET status = 'ACTIVE', rolled_back_from = %s, promoted_at = CURRENT_TIMESTAMP
                WHERE model_name = %s AND model_version = %s
                """,
                (current_active, model_name, chosen_ver),
            )
            append_audit_log_with_conn(
                conn,
                actor=actor,
                action="MODEL_ROLLED_BACK",
                resource_type="MODEL",
                resource_id=chosen_ver,
                bank_scope=bank_name or "CONSORTIUM",
                payload={"model_name": model_name, "rolled_back_from": current_active, "restored_version": chosen_ver},
            )
    if bank_name and bank_name.upper() in ("SBI", "AXIS", "IOB"):
        try:
            from .predictor import reload_bank_predictor
            reload_bank_predictor(bank_name.upper())
        except Exception:
            pass
    return {
        "model_name": model_name,
        "bank_name": bank_name,
        "rolled_back_from": current_active,
        "active_version": chosen_ver,
        "status": "ACTIVE",
    }


def get_active_model_record(bank_name: str) -> Optional[Dict[str, Any]]:
    bank = bank_name.strip().upper()
    with get_conn("CENTRAL") as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT model_id, model_name, model_version, model_family, bank_name,
                       status, artifact_path, artifact_hash, metrics, eval_report,
                       training_window_start, training_window_end,
                       calibration_method, conformal_alpha, created_at, promoted_at
                FROM model_registry
                WHERE bank_name = %s AND status = 'ACTIVE' AND is_ablation_only = FALSE
                ORDER BY promoted_at DESC NULLS LAST, created_at DESC LIMIT 1
                """,
                (bank,),
            )
            r = cur.fetchone()
            if not r:
                return None
            return {
                "model_id": r[0],
                "model_name": r[1],
                "model_version": r[2],
                "model_family": r[3],
                "bank_name": r[4],
                "status": r[5],
                "artifact_path": r[6],
                "artifact_hash": r[7],
                "metrics": r[8],
                "eval_report": r[9],
                "training_window_start": r[10].isoformat() if r[10] else None,
                "training_window_end": r[11].isoformat() if r[11] else None,
                "calibration_method": r[12],
                "conformal_alpha": float(r[13]) if r[13] is not None else 0.10,
                "created_at": r[14].isoformat() if r[14] else None,
                "promoted_at": r[15].isoformat() if r[15] else None,
            }


def list_registry_versions(bank_name: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_conn("CENTRAL") as conn:
        with conn.cursor() as cur:
            if bank_name:
                cur.execute(
                    """
                    SELECT model_id, model_name, model_version, model_family, bank_name,
                           status, artifact_hash, metrics, calibration_method, conformal_alpha,
                           is_ablation_only, rolled_back_from, created_at, promoted_at
                    FROM model_registry
                    WHERE bank_name = %s
                    ORDER BY created_at DESC
                    """,
                    (bank_name.strip().upper(),),
                )
            else:
                cur.execute(
                    """
                    SELECT model_id, model_name, model_version, model_family, bank_name,
                           status, artifact_hash, metrics, calibration_method, conformal_alpha,
                           is_ablation_only, rolled_back_from, created_at, promoted_at
                    FROM model_registry
                    ORDER BY created_at DESC
                    """
                )
            rows = cur.fetchall()
    return [
        {
            "model_id": r[0],
            "model_name": r[1],
            "model_version": r[2],
            "model_family": r[3],
            "bank_name": r[4],
            "status": r[5],
            "artifact_hash": r[6],
            "metrics": r[7],
            "calibration_method": r[8],
            "conformal_alpha": float(r[9]) if r[9] is not None else 0.10,
            "is_ablation_only": bool(r[10]),
            "rolled_back_from": r[11],
            "created_at": r[12].isoformat() if r[12] else None,
            "promoted_at": r[13].isoformat() if r[13] else None,
        }
        for r in rows
    ]
