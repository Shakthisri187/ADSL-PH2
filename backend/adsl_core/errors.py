"""
Standardized typed exceptions and FastAPI error response handlers.
"""

from __future__ import annotations

from typing import Any, Dict, Optional
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .logging import get_request_id, get_logger

logger = get_logger(__name__)


class ADSLError(Exception):
    def __init__(
        self,
        message: str,
        *,
        code: str = "ADSL_INTERNAL_ERROR",
        status_code: int = 500,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}


class ValidationError(ADSLError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, code="VALIDATION_ERROR", status_code=400, details=details)


class NotFoundError(ADSLError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, code="NOT_FOUND", status_code=404, details=details)


class AuthenticationError(ADSLError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, code="UNAUTHORIZED", status_code=401, details=details)


class AuthorizationError(ADSLError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, code="FORBIDDEN", status_code=403, details=details)


class DatabaseError(ADSLError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, code="DATABASE_ERROR", status_code=503, details=details)


class AccountingInvariantError(ADSLError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, code="ACCOUNTING_INVARIANT_VIOLATION", status_code=409, details=details)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ADSLError)
    async def handle_adsl_error(_request: Request, exc: ADSLError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                },
                "request_id": get_request_id(),
            },
        )
