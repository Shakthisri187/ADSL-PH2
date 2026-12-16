"""
Per-Report Cryptographic Access Key Management:
- Generates 16-character CSPRNG grouped keys (e.g. K7F2-9QXD-31LM-V8TA),
  completely separate from the report's SHA-256 integrity hash and Ed25519 signature.
- Stores:
  (a) Salted Argon2id verification hash (`argon2-cffi`) -> used to verify Investigator/Admin key entry
  (b) AES-256-GCM encrypted copy (`AESGCM` with ADSL_REPORT_MASTER_KEY from .env) -> for password-gated Admin reveal ONLY
  (c) Masked display string (`••••-••••-••••-V8TA`)
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import secrets
from typing import Optional

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from adsl_core.config import BACKEND_DIR, get_settings

# Unambiguous uppercase alphanumeric alphabet (32 chars -> 5 bits/char -> 80 bits entropy across 16 chars)
_KEY_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_PH = PasswordHasher(time_cost=2, memory_cost=65536, parallelism=2, hash_len=32, salt_len=16)
_FALLBACK_MASTER_KEY_FILE = os.path.join(BACKEND_DIR, ".keys", "report_master.key")
_MASTER_KEY_CACHE: Optional[bytes] = None


def generate_report_access_key() -> str:
    """Generates a cryptographically random 16-char grouped access key like K7F2-9QXD-31LM-V8TA."""
    raw = "".join(secrets.choice(_KEY_ALPHABET) for _ in range(16))
    return f"{raw[0:4]}-{raw[4:8]}-{raw[8:12]}-{raw[12:16]}"


def normalize_access_key(candidate: str) -> str:
    """Normalizes spaces/dashes and casing so XXXX-XXXX-XXXX-XXXX matches reliably."""
    cleaned = re.sub(r"[\s\-_\u200b\ufeff]+", "", str(candidate or "")).upper()
    if len(cleaned) == 16:
        return f"{cleaned[0:4]}-{cleaned[4:8]}-{cleaned[8:12]}-{cleaned[12:16]}"
    return cleaned


def mask_access_key(access_key: str) -> str:
    """Returns masked representation like ••••-••••-••••-V8TA."""
    norm = normalize_access_key(access_key)
    last4 = norm[-4:] if len(norm) >= 4 else norm
    return f"••••-••••-••••-{last4}"


def hash_access_key(access_key: str) -> str:
    """Computes a salted Argon2id hash for key verification."""
    norm = normalize_access_key(access_key)
    if len(norm.replace("-", "")) < 16:
        raise ValueError("Access key must contain at least 16 characters")
    return _PH.hash(norm)


def verify_access_key(stored_hash: Optional[str], candidate_key: str) -> bool:
    """Verifies candidate access key against its stored salted Argon2id hash."""
    if not stored_hash or not candidate_key:
        return False
    norm = normalize_access_key(candidate_key)
    if not norm:
        return False
    try:
        return bool(_PH.verify(str(stored_hash), norm))
    except (VerifyMismatchError, InvalidHashError, Exception):
        return False


def _load_master_key_32() -> bytes:
    """Loads 32-byte AES-256-GCM master key from ADSL_REPORT_MASTER_KEY in .env (fallback local .keys file)."""
    global _MASTER_KEY_CACHE
    settings = get_settings()
    raw = (os.environ.get("ADSL_REPORT_MASTER_KEY") or settings.report_master_key or "").strip()
    if raw:
        return hashlib.sha256(f"ADSL_AESGCM_MASTER_V1:{raw}".encode("utf-8")).digest()
    if _MASTER_KEY_CACHE is not None:
        return _MASTER_KEY_CACHE
    key_dir = os.path.dirname(_FALLBACK_MASTER_KEY_FILE)
    os.makedirs(key_dir, exist_ok=True)
    if os.path.isfile(_FALLBACK_MASTER_KEY_FILE):
        with open(_FALLBACK_MASTER_KEY_FILE, "rb") as f:
            hex_str = f.read().decode("ascii").strip()
    else:
        hex_str = secrets.token_hex(32)
        with open(_FALLBACK_MASTER_KEY_FILE, "wb") as f:
            f.write(hex_str.encode("ascii"))
    _MASTER_KEY_CACHE = hashlib.sha256(f"ADSL_AESGCM_MASTER_V1:{hex_str}".encode("utf-8")).digest()
    return _MASTER_KEY_CACHE


def encrypt_access_key_for_admin(access_key: str, *, report_id: str) -> str:
    """Encrypts the access key with AES-256-GCM using server master key, bound to report_id via AAD."""
    norm = normalize_access_key(access_key)
    key32 = _load_master_key_32()
    aesgcm = AESGCM(key32)
    nonce = os.urandom(12)
    aad = f"ADSL_RPT_KEY_V1:{report_id}".encode("utf-8")
    ct = aesgcm.encrypt(nonce, norm.encode("utf-8"), aad)
    return f"AESGCM1:{base64.b64encode(nonce).decode('ascii')}:{base64.b64encode(ct).decode('ascii')}"


def decrypt_access_key_for_admin(encrypted_blob: Optional[str], *, report_id: str) -> str:
    """Decrypts AES-256-GCM access key strictly for password-verified Admin Reveal."""
    if not encrypted_blob or not str(encrypted_blob).startswith("AESGCM1:"):
        raise ValueError("Missing or invalid AES-GCM encrypted access key")
    parts = str(encrypted_blob).split(":", 2)
    if len(parts) != 3:
        raise ValueError("Malformed AES-GCM access key envelope")
    nonce = base64.b64decode(parts[1].encode("ascii"))
    ct = base64.b64decode(parts[2].encode("ascii"))
    key32 = _load_master_key_32()
    aesgcm = AESGCM(key32)
    aad = f"ADSL_RPT_KEY_V1:{report_id}".encode("utf-8")
    plain = aesgcm.decrypt(nonce, ct, aad)
    return plain.decode("utf-8")
