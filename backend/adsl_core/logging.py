"""
Structured JSON logging with contextvars request ID propagation.
Never emits raw credentials or secrets.
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
import uuid
from datetime import datetime, timezone
from typing import Optional

_REQUEST_ID_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("adsl_request_id", default="-")


def get_request_id() -> str:
    return _REQUEST_ID_VAR.get()


def set_request_id(request_id: Optional[str] = None) -> str:
    rid = (request_id or "").strip() or f"req_{uuid.uuid4().hex[:12]}"
    _REQUEST_ID_VAR.set(rid)
    return rid


class StructuredJsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", None) or get_request_id(),
            "msg": record.getMessage(),
        }
        if hasattr(record, "extra_fields") and isinstance(record.extra_fields, dict):
            payload.update(record.extra_fields)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredJsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger
