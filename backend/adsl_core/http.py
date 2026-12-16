"""
Shared FastAPI service wiring: request-ID middleware, error handlers, and /health endpoint.
"""

from __future__ import annotations

import time
from typing import Dict
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .audit import append_audit_log
from .db import get_conn
from .errors import ADSLError, install_error_handlers
from .logging import get_logger, get_request_id, set_request_id
from .rbac import enforce_http_rbac, reset_security_context, set_security_context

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
        auth_hdr = request.headers.get("Authorization")
        role_hdr = request.headers.get("X-ADSL-Role")
        actor_hdr = request.headers.get("X-ADSL-Actor")
        bank_hdr = request.headers.get("X-ADSL-Bank")
        if auth_hdr and auth_hdr.strip().lower().startswith("bearer "):
            from security_v2.auth_routes import verify_bearer_token

            sess = verify_bearer_token(auth_hdr)
            if sess:
                role_hdr = sess.get("role")
                actor_hdr = sess.get("actor")
                bank_hdr = sess.get("bank_scope")
        ctx_tokens = set_security_context(role_hdr, actor_hdr, bank_hdr)
        start = time.perf_counter()
        path = request.url.path
        method = request.method
        try:
            try:
                eff_role = enforce_http_rbac(method, path, role_hdr, actor_hdr, bank_hdr)
            except ADSLError as auth_exc:
                resp = JSONResponse(
                    status_code=auth_exc.status_code,
                    content={
                        "error": {"code": auth_exc.code, "message": auth_exc.message, "details": auth_exc.details},
                        "request_id": req_id,
                    },
                )
                resp.headers["X-Request-ID"] = req_id
                return resp

            response = await call_next(request)
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            response.headers["X-Request-ID"] = req_id

            # Record hash-chained access log for authenticated RBAC requests and report/security views
            is_view_or_sec = (
                eff_role is not None
                or path.startswith("/api/security/")
                or "/report" in path
                or path.endswith("/dossier/pdf")
            )
            if is_view_or_sec and path not in ("/health", "/openapi.json", "/docs", "/redoc") and not path.startswith("/api/security/audit-logs"):
                try:
                    is_report_view = "/report" in path or path.endswith("/dossier/pdf")
                    action_name = "REPORT_VIEWED" if (is_report_view and method in ("GET", "POST")) else f"API_ACCESS_{method}"
                    append_audit_log(
                        actor=actor_hdr or (f"ROLE_{eff_role.upper()}" if eff_role else "SERVICE_CALLER"),
                        actor_role=eff_role or "system",
                        action=action_name,
                        resource_type="REPORT" if is_report_view else "HTTP_ENDPOINT",
                        resource_id=path,
                        bank_scope=(bank_hdr.upper() if bank_hdr else "CONSORTIUM"),
                        payload={"method": method, "path": path, "status_code": response.status_code},
                        request_id=req_id,
                    )
                except Exception:
                    pass

            logger.info(
                "http_request",
                extra={
                    "extra_fields": {
                        "service": service_name,
                        "method": method,
                        "path": path,
                        "status_code": response.status_code,
                        "duration_ms": elapsed_ms,
                    }
                },
            )
            return response
        finally:
            reset_security_context(ctx_tokens)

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
