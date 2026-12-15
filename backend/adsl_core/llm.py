"""
Unified LLMClient Adapter for ADSL:
- Cloud provider: Google Gemini (`ADSL_LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_EMBED_MODEL`)
- Never logs API keys or secrets; enforces timeouts, retries, Pydantic validation,
  and deterministic evidence-grounded fallbacks when GEMINI_API_KEY is absent or unreachable.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, List, Optional, Type, TypeVar

from pydantic import BaseModel

from .config import get_settings
from .logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    """Unified Google Gemini LLM adapter with Pydantic structured outputs and deterministic evidence fallback."""

    def __init__(self, timeout_sec: float = 15.0, max_retries: int = 1):
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    @property
    def provider(self) -> str:
        return "gemini"

    @property
    def gemini_api_key(self) -> str:
        s = get_settings()
        return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or s.gemini_api_key or "").strip()

    @property
    def gemini_model(self) -> str:
        s = get_settings()
        return (os.environ.get("GEMINI_MODEL") or s.gemini_model or "gemini-2.5-flash").strip()

    @property
    def gemini_embed_model(self) -> str:
        s = get_settings()
        return (os.environ.get("GEMINI_EMBED_MODEL") or s.gemini_embed_model or "gemini-embedding-001").strip()

    def status(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.gemini_model,
            "gemini_configured": bool(self.gemini_api_key),
            "embed_model": self.gemini_embed_model,
        }

    def _call_gemini(
        self,
        system_instruction: str,
        user_prompt: str,
        response_model: Optional[Type[T]] = None,
    ) -> str:
        api_key = self.gemini_api_key
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not configured")
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(self.timeout_sec * 1000)),
        )
        cfg_kwargs: dict[str, Any] = {"system_instruction": system_instruction, "temperature": 0.1}
        if response_model is not None:
            cfg_kwargs["response_mime_type"] = "application/json"
            cfg_kwargs["response_schema"] = response_model
        response = client.models.generate_content(
            model=self.gemini_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        return str(getattr(response, "text", None) or "").strip()

    def generate_structured(
        self,
        system_instruction: str,
        user_prompt: str,
        response_model: Type[T],
        fallback_fn: Callable[[], T],
    ) -> tuple[T, str]:
        """Generates a Pydantic-validated structured output via Gemini, with deterministic fallback."""
        last_err: Optional[str] = None

        if not self.gemini_api_key:
            return fallback_fn(), "deterministic_evidence_fallback(gemini_key_missing)"

        for attempt in range(self.max_retries + 1):
            try:
                raw = self._call_gemini(system_instruction, user_prompt, response_model=response_model)
                parsed = response_model.model_validate_json(raw)
                return parsed, f"gemini:{self.gemini_model}"
            except Exception as exc:
                last_err = type(exc).__name__
                if attempt < self.max_retries:
                    time.sleep(0.2 * (attempt + 1))

        logger.debug("Gemini fallback triggered", extra={"extra_fields": {"provider": "gemini", "error": last_err}})
        return fallback_fn(), f"deterministic_fallback(gemini:{last_err})"

    def generate_text(
        self,
        system_instruction: str,
        user_prompt: str,
        fallback_fn: Callable[[], str],
    ) -> tuple[str, str]:
        """Generates plain text via Gemini, with deterministic fallback."""
        last_err: Optional[str] = None

        if not self.gemini_api_key:
            return fallback_fn(), "deterministic_evidence_fallback(gemini_key_missing)"

        for attempt in range(self.max_retries + 1):
            try:
                raw = self._call_gemini(system_instruction, user_prompt, response_model=None)
                if not raw:
                    raise ValueError("Empty Gemini text response")
                return raw, f"gemini:{self.gemini_model}"
            except Exception as exc:
                last_err = type(exc).__name__
                if attempt < self.max_retries:
                    time.sleep(0.2 * (attempt + 1))

        return fallback_fn(), f"deterministic_fallback(gemini:{last_err})"

    def embed_text(self, text: str) -> Optional[tuple[List[float], str]]:
        """Generates text embeddings via Gemini, or returns None so local FAISS/TF-IDF handles it."""
        try:
            if self.gemini_api_key:
                from google import genai
                client = genai.Client(api_key=self.gemini_api_key)
                emb_model = self.gemini_embed_model
                res = client.models.embed_content(model=emb_model, contents=text)
                vals = list(res.embeddings[0].values)
                return vals, f"gemini:{emb_model}"
        except Exception:
            pass
        return None


GLOBAL_LLM_CLIENT = LLMClient()
