"""
Shared FastAPI service wiring: request-ID middleware, error handlers, and /health endpoint.
"""

from __future__ import annotations

import time
from typing import Dict
from fastapi import FastAPI, Request
from pydantic import BaseModel

from .db import get_conn
from .errors import install_error_handlers
from .logging import get_logger, get_request_id, set_request_id

logger = get_logger(__name__)


class HealthResponse(BaseModel):
    status: str
    service: str
    port: int
    request_id: str
    databases: Dict[str, str]


def check_databases_health() -> Dict[str, str]:
    results: Dict[str, str] = {}
    for target in ("SBI", "AXIS", "IOB", "CENTRAL"):
        try:
            with get_conn(target) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    cur.fetchone()
            results[target] = "ok"
        except Exception as exc:
            results[target] = f"error: {type(exc).__name__}"
    return results


def configure_service(app: FastAPI, *, service_name: str, port: int) -> None:
    """
    Attaches request-ID middleware, standardized exception handlers, and /health endpoint.
    """
    install_error_handlers(app)

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = set_request_id(request.headers.get("X-Request-ID"))
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "http_request",
            extra={
                "extra_fields": {
                    "service": service_name,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": elapsed_ms,
                }
            },
        )
        return response

    @app.get("/health", response_model=HealthResponse, tags=["health"])
    def health() -> HealthResponse:
        dbs = check_databases_health()
        overall = "ok" if all(v == "ok" for v in dbs.values()) else "degraded"
        return HealthResponse(
            status=overall,
            service=service_name,
            port=port,
            request_id=get_request_id(),
            databases=dbs,
        )
