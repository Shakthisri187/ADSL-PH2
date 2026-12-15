"""
Ed25519 Cryptographic Signing & Verification for ADSL Phase 8:
- Signs Forensic Reports (JSON payload + PDF bytes), Model Assessments, and Evidence Bundles
- Collects and embeds SHA-256 model-version hashes across all bank models & coordinator artifacts
- Registers only the public key PEM in CENTRAL.signing_keys; private key remains on disk/env
- Any 1-byte modification to payload, PDF bytes, model hashes, or signature breaks verification
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import uuid
from typing import Any, Dict, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from adsl_core.audit import append_audit_log
from adsl_core.db import get_conn
from adsl_core.errors import NotFoundError
from adsl_core.rbac import get_current_actor, get_current_role

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KEY_DIR = os.path.join(BACKEND_DIR, ".keys")
DEFAULT_PRIVATE_KEY_PATH = os.path.join(KEY_DIR, "adsl_ed25519_private.pem")
COORD_MODELS_DIR = os.path.join(BACKEND_DIR, "models", "coordinator_v2")


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_model_version_hashes() -> Dict[str, Any]:
    """
    Collects immutable SHA-256 hashes of all active bank models (from model_registry + disk)
    and coordinator ML/RL model artifacts on disk.
    """
    bank_models: Dict[str, Dict[str, Any]] = {}
    try:
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT bank_name, model_name, model_version, model_family, artifact_path, artifact_hash
                    FROM model_registry
                    WHERE status = 'ACTIVE'
                    ORDER BY bank_name ASC
                    """
                )
                for b_name, m_name, m_ver, m_fam, a_path, a_hash in cur.fetchall():
                    disk_hash = sha256_file(a_path) if a_path else None
                    bank_models[str(b_name or "UNKNOWN").upper()] = {
                        "model_name": m_name,
                        "model_version": m_ver,
                        "model_family": m_fam,
                        "registry_sha256": a_hash,
                        "disk_sha256": disk_hash or a_hash,
                    }
    except Exception:
        pass

    coordinator_artifacts: Dict[str, Optional[str]] = {}
    for fname in ("stacking_meta.joblib", "tgn_role_model.pt", "gru_gatv2_model.pt", "ppo_policy.zip"):
        fpath = os.path.join(COORD_MODELS_DIR, fname)
        digest = sha256_file(fpath)
        if digest:
            coordinator_artifacts[fname] = digest

    bundle = {"bank_models": bank_models, "coordinator_artifacts": coordinator_artifacts}
    bundle["composite_sha256"] = sha256_bytes(canonical_json_bytes(bundle))
    return bundle


def _build_envelope(
    *,
    artifact_type: str,
    artifact_id: str,
    payload_sha256: str,
    pdf_sha256: Optional[str],
    model_version_hashes: Dict[str, Any],
) -> bytes:
    env = {
        "artifact_type": artifact_type,
        "artifact_id": artifact_id,
        "payload_sha256": payload_sha256,
        "pdf_sha256": pdf_sha256,
        "model_version_hashes": model_version_hashes,
    }
    return canonical_json_bytes(env)


class Ed25519SignerService:
    """Thread-safe Ed25519 key loader/signer backed by CENTRAL.signing_keys & CENTRAL.signed_artifacts."""

    def __init__(self):
        self._lock = threading.RLock()
        self._private_key: Optional[Ed25519PrivateKey] = None
        self._public_pem: Optional[str] = None
        self._key_id: Optional[str] = None

    def _ensure_keys(self) -> tuple[Ed25519PrivateKey, str, str]:
        with self._lock:
            if self._private_key is None:
                env_pem = (os.environ.get("ADSL_ED25519_PRIVATE_KEY_PEM") or "").strip()
                if env_pem:
                    priv = serialization.load_pem_private_key(env_pem.encode("utf-8"), password=None)
                elif os.path.isfile(DEFAULT_PRIVATE_KEY_PATH):
                    with open(DEFAULT_PRIVATE_KEY_PATH, "rb") as f:
                        priv = serialization.load_pem_private_key(f.read(), password=None)
                else:
                    os.makedirs(KEY_DIR, exist_ok=True)
                    priv = Ed25519PrivateKey.generate()
                    pem_bytes = priv.private_bytes(
                        encoding=serialization.Encoding.PEM,
                        format=serialization.PrivateFormat.PKCS8,
                        encryption_algorithm=serialization.NoEncryption(),
                    )
                    with open(DEFAULT_PRIVATE_KEY_PATH, "wb") as f:
                        f.write(pem_bytes)
                assert isinstance(priv, Ed25519PrivateKey)
                pub_pem = priv.public_key().public_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PublicFormat.SubjectPublicKeyInfo,
                ).decode("utf-8")
                pub_sha = sha256_bytes(pub_pem.encode("utf-8"))
                key_id = f"ED25519_{pub_sha[:12].upper()}"

                self._private_key = priv
                self._public_pem = pub_pem
                self._key_id = key_id

            assert self._private_key is not None and self._public_pem is not None and self._key_id is not None
            try:
                pub_sha = sha256_bytes(self._public_pem.encode("utf-8"))
                with get_conn("CENTRAL") as c_conn:
                    with c_conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO signing_keys (key_id, algorithm, public_key_pem, public_key_sha256, status)
                            VALUES (%s, 'Ed25519', %s, %s, 'ACTIVE')
                            ON CONFLICT (key_id) DO NOTHING
                            """,
                            (self._key_id, self._public_pem, pub_sha),
                        )
                    c_conn.commit()
            except Exception:
                pass
            return self._private_key, self._public_pem, self._key_id

    def get_public_key_info(self) -> Dict[str, Any]:
        _priv, pub_pem, key_id = self._ensure_keys()
        return {
            "key_id": key_id,
            "algorithm": "Ed25519",
            "public_key_pem": pub_pem,
            "public_key_sha256": sha256_bytes(pub_pem.encode("utf-8")),
        }

    def sign_artifact(
        self,
        *,
        artifact_type: str,
        artifact_id: str,
        payload: Dict[str, Any],
        pdf_bytes: Optional[bytes] = None,
        signer_actor: Optional[str] = None,
        signer_role: Optional[str] = None,
        model_version_hashes: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        priv, _pub_pem, key_id = self._ensure_keys()
        m_hashes = model_version_hashes if model_version_hashes is not None else collect_model_version_hashes()
        payload_sha = sha256_bytes(canonical_json_bytes(payload))
        pdf_sha = sha256_bytes(pdf_bytes) if pdf_bytes is not None else None
        env_bytes = _build_envelope(
            artifact_type=artifact_type,
            artifact_id=artifact_id,
            payload_sha256=payload_sha,
            pdf_sha256=pdf_sha,
            model_version_hashes=m_hashes,
        )
        sig_bytes = priv.sign(env_bytes)
        sig_b64 = base64.b64encode(sig_bytes).decode("ascii")
        sig_id = f"SIG_{uuid.uuid4().hex[:12].upper()}"
        actor = signer_actor or get_current_actor("SYSTEM_SIGNER")
        role = signer_role or get_current_role("system")

        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO signed_artifacts (
                        signature_id, artifact_type, artifact_id, key_id,
                        signer_actor, signer_role, payload_sha256, pdf_sha256,
                        model_version_hashes, signature_b64, canonical_payload
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s::jsonb)
                    """,
                    (
                        sig_id,
                        artifact_type,
                        artifact_id,
                        key_id,
                        actor,
                        role,
                        payload_sha,
                        pdf_sha,
                        json.dumps(m_hashes, default=str),
                        sig_b64,
                        json.dumps(payload, default=str),
                    ),
                )
            c_conn.commit()

        try:
            append_audit_log(
                actor=actor,
                actor_role=role,
                action=f"{artifact_type}_SIGNED",
                resource_type=artifact_type,
                resource_id=artifact_id,
                bank_scope="CONSORTIUM",
                payload={
                    "signature_id": sig_id,
                    "key_id": key_id,
                    "payload_sha256": payload_sha,
                    "pdf_sha256": pdf_sha,
                    "model_composite_sha256": m_hashes.get("composite_sha256"),
                },
            )
        except Exception:
            pass

        return {
            "signature_id": sig_id,
            "artifact_type": artifact_type,
            "artifact_id": artifact_id,
            "key_id": key_id,
            "algorithm": "Ed25519",
            "payload_sha256": payload_sha,
            "pdf_sha256": pdf_sha,
            "model_version_hashes": m_hashes,
            "signature_b64": sig_b64,
        }

    def _load_public_key(self, key_id: str) -> Ed25519PublicKey:
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute("SELECT public_key_pem FROM signing_keys WHERE key_id = %s", (key_id,))
                row = cur.fetchone()
        if row:
            pub = serialization.load_pem_public_key(str(row[0]).encode("utf-8"))
            assert isinstance(pub, Ed25519PublicKey)
            return pub
        priv, _, cur_id = self._ensure_keys()
        if key_id == cur_id:
            return priv.public_key()
        raise NotFoundError(f"Signing key {key_id} not found")

    def verify_artifact(
        self,
        *,
        artifact_type: str,
        artifact_id: str,
        payload: Optional[Dict[str, Any]] = None,
        pdf_bytes: Optional[bytes] = None,
        signature_b64: Optional[str] = None,
        key_id: Optional[str] = None,
        model_version_hashes: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT signature_id, key_id, payload_sha256, pdf_sha256,
                           model_version_hashes, signature_b64, canonical_payload
                    FROM signed_artifacts
                    WHERE artifact_type = %s AND artifact_id = %s
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (artifact_type, artifact_id),
                )
                row = cur.fetchone()

        if not row and signature_b64 is None:
            raise NotFoundError(f"No Ed25519 signature recorded for {artifact_type} {artifact_id}")

        sig_id = row[0] if row else "EXTERNAL"
        stored_key_id = key_id or (row[1] if row else "")
        stored_payload_sha = row[2] if row else None
        stored_pdf_sha = row[3] if row else None
        eff_hashes = model_version_hashes if model_version_hashes is not None else (dict(row[4] or {}) if row else {})
        eff_sig_b64 = signature_b64 if signature_b64 is not None else (row[5] if row else "")
        eff_payload = payload if payload is not None else (dict(row[6] or {}) if row else {})

        computed_payload_sha = sha256_bytes(canonical_json_bytes(eff_payload))
        computed_pdf_sha = sha256_bytes(pdf_bytes) if pdf_bytes is not None else stored_pdf_sha

        failures: list[str] = []
        if stored_payload_sha and computed_payload_sha != stored_payload_sha:
            failures.append(f"payload_sha256 mismatch (expected {stored_payload_sha}, got {computed_payload_sha})")
        if pdf_bytes is not None and stored_pdf_sha and computed_pdf_sha != stored_pdf_sha:
            failures.append(f"pdf_sha256 mismatch (expected {stored_pdf_sha}, got {computed_pdf_sha})")
        elif pdf_bytes is not None and not stored_pdf_sha:
            failures.append("PDF bytes provided but no pdf_sha256 was recorded at signing time")

        env_bytes = _build_envelope(
            artifact_type=artifact_type,
            artifact_id=artifact_id,
            payload_sha256=computed_payload_sha,
            pdf_sha256=computed_pdf_sha,
            model_version_hashes=eff_hashes,
        )

        crypto_ok = False
        try:
            pub_key = self._load_public_key(stored_key_id)
            pub_key.verify(base64.b64decode(eff_sig_b64.encode("ascii")), env_bytes)
            crypto_ok = True
        except (InvalidSignature, ValueError, Exception) as exc:
            failures.append(f"Ed25519 signature verification failed: {type(exc).__name__}")

        valid = bool(crypto_ok and not failures)
        try:
            append_audit_log(
                actor=get_current_actor("VERIFIER"),
                actor_role=get_current_role("system"),
                action=f"{artifact_type}_VERIFIED" if valid else f"{artifact_type}_VERIFICATION_FAILED",
                resource_type=artifact_type,
                resource_id=artifact_id,
                bank_scope="CONSORTIUM",
                payload={"signature_id": sig_id, "valid": valid, "failures": failures},
            )
        except Exception:
            pass

        return {
            "valid": valid,
            "artifact_type": artifact_type,
            "artifact_id": artifact_id,
            "signature_id": sig_id,
            "key_id": stored_key_id,
            "algorithm": "Ed25519",
            "payload_sha256": computed_payload_sha,
            "pdf_sha256": computed_pdf_sha,
            "model_version_hashes": eff_hashes,
            "failures": failures,
        }


GLOBAL_ED25519_SIGNER = Ed25519SignerService()


def sign_report(
    *,
    report_id: str,
    case_id: str,
    report_payload: Dict[str, Any],
    pdf_bytes: Optional[bytes] = None,
    signer_actor: Optional[str] = None,
    signer_role: Optional[str] = None,
) -> Dict[str, Any]:
    sig = GLOBAL_ED25519_SIGNER.sign_artifact(
        artifact_type="REPORT",
        artifact_id=report_id,
        payload={"case_id": case_id, "report_payload": report_payload},
        pdf_bytes=pdf_bytes,
        signer_actor=signer_actor,
        signer_role=signer_role,
    )
    try:
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE reports
                    SET signature_id = %s,
                        payload_sha256 = %s,
                        pdf_sha256 = %s,
                        signature_b64 = %s,
                        signing_key_id = %s,
                        model_version_hashes = %s::jsonb
                    WHERE report_id = %s
                    """,
                    (
                        sig["signature_id"],
                        sig["payload_sha256"],
                        sig["pdf_sha256"],
                        sig["signature_b64"],
                        sig["key_id"],
                        json.dumps(sig["model_version_hashes"], default=str),
                        report_id,
                    ),
                )
            c_conn.commit()
    except Exception:
        pass
    return sig


def sign_model_assessment(
    *,
    decision_id: str,
    assessment_payload: Dict[str, Any],
    signer_actor: Optional[str] = None,
    signer_role: Optional[str] = None,
    model_version_hashes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    sig = GLOBAL_ED25519_SIGNER.sign_artifact(
        artifact_type="MODEL_ASSESSMENT",
        artifact_id=decision_id,
        payload=assessment_payload,
        signer_actor=signer_actor,
        signer_role=signer_role,
        model_version_hashes=model_version_hashes,
    )
    try:
        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE coordinator_v2_decisions
                    SET model_version_hashes = %s::jsonb,
                        assessment_signature_id = %s,
                        assessment_signature_b64 = %s
                    WHERE decision_id = %s
                    """,
                    (
                        json.dumps(sig["model_version_hashes"], default=str),
                        sig["signature_id"],
                        sig["signature_b64"],
                        decision_id,
                    ),
                )
            c_conn.commit()
    except Exception:
        pass
    return sig


def sign_evidence_bundle(
    *,
    bundle_id: str,
    bundle_payload: Dict[str, Any],
    signer_actor: Optional[str] = None,
    signer_role: Optional[str] = None,
) -> Dict[str, Any]:
    return GLOBAL_ED25519_SIGNER.sign_artifact(
        artifact_type="EVIDENCE_BUNDLE",
        artifact_id=bundle_id,
        payload=bundle_payload,
        signer_actor=signer_actor,
        signer_role=signer_role,
    )


def verify_report(
    *,
    report_id: str,
    case_id: Optional[str] = None,
    report_payload: Optional[Dict[str, Any]] = None,
    pdf_bytes: Optional[bytes] = None,
    signature_b64: Optional[str] = None,
    key_id: Optional[str] = None,
    model_version_hashes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    wrapped_payload = None
    eff_sig_b64 = signature_b64
    if report_payload is not None:
        clean_rp = dict(report_payload)
        embedded_sig = clean_rp.pop("signature", None)
        if eff_sig_b64 is None and isinstance(embedded_sig, dict):
            eff_sig_b64 = embedded_sig.get("signature_b64")
        eff_case = case_id or clean_rp.get("case_id")
        if eff_case is None:
            with get_conn("CENTRAL") as c_conn:
                with c_conn.cursor() as cur:
                    cur.execute("SELECT canonical_payload FROM signed_artifacts WHERE artifact_type='REPORT' AND artifact_id=%s ORDER BY created_at DESC LIMIT 1", (report_id,))
                    r = cur.fetchone()
                    if r and isinstance(r[0], dict):
                        eff_case = r[0].get("case_id")
        wrapped_payload = {"case_id": eff_case, "report_payload": clean_rp}

    return GLOBAL_ED25519_SIGNER.verify_artifact(
        artifact_type="REPORT",
        artifact_id=report_id,
        payload=wrapped_payload,
        pdf_bytes=pdf_bytes,
        signature_b64=eff_sig_b64,
        key_id=key_id,
        model_version_hashes=model_version_hashes,
    )


def verify_artifact_signature(
    *,
    artifact_type: str,
    artifact_id: str,
    payload: Optional[Dict[str, Any]] = None,
    pdf_bytes: Optional[bytes] = None,
    signature_b64: Optional[str] = None,
    key_id: Optional[str] = None,
    model_version_hashes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return GLOBAL_ED25519_SIGNER.verify_artifact(
        artifact_type=artifact_type,
        artifact_id=artifact_id,
        payload=payload,
        pdf_bytes=pdf_bytes,
        signature_b64=signature_b64,
        key_id=key_id,
        model_version_hashes=model_version_hashes,
    )
