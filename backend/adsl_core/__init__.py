"""
Shared core package for ADSL platform:
- config: unified .env settings
- logging: structured JSON logging with request IDs
- db: psycopg2 ThreadedConnectionPool + plain SQL migration runner
- signing: HMAC-SHA256 account tokenization & SHA-256 hashing
- audit: tamper-evident hash-chained central audit log
- schemas: typed Pydantic v2 models
- ledger: double-entry ledger, hold/refund timeout invariants & rolling behaviour profiles
"""

from .config import get_settings, ADSLSettings
from .errors import (
    ADSLError,
    AccountingInvariantError,
    AuthorizationError,
    DatabaseError,
    NotFoundError,
    ValidationError,
)
from .http import configure_service
from .logging import get_logger, set_request_id, get_request_id
from .signing import tokenize_account, compute_sha256_hash

__all__ = [
    "get_settings",
    "ADSLSettings",
    "ADSLError",
    "AccountingInvariantError",
    "AuthorizationError",
    "DatabaseError",
    "NotFoundError",
    "ValidationError",
    "configure_service",
    "get_logger",
    "set_request_id",
    "get_request_id",
    "tokenize_account",
    "compute_sha256_hash",
]
