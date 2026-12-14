"""
Controlled Google Gemini API client for ADSL Phase II.
- Reads GEMINI_API_KEY (or GOOGLE_API_KEY) strictly from environment variables.
- Never logs secrets.
- Enforces timeouts, retries, and strict Pydantic structured output validation.
- Provides a safe deterministic fallback when no API key is configured.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
load_dotenv(os.path.join(BACKEND_DIR, ".env"))

T = TypeVar("T", bound=BaseModel)


def get_gemini_api_key() -> str:
    return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()


def is_llm_configured() -> bool:
    return bool(get_gemini_api_key())


def get_gemini_model_name() -> str:
    return os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"


def get_gemini_embed_model_name() -> str:
    return os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip() or "gemini-embedding-001"


class GeminiClient:
    """Thread-safe wrapper around google-genai with timeout, retry, and deterministic fallback."""

    def __init__(self, timeout_sec: float = 20.0, max_retries: int = 2):
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    def _build_client(self):
        api_key = get_gemini_api_key()
        if not api_key:
            return None
        from google import genai
        from google.genai import types

        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(self.timeout_sec * 1000)),
        )

    def generate_structured(
        self,
        system_instruction: str,
        user_prompt: str,
        response_model: Type[T],
        fallback_fn: Callable[[], T],
    ) -> tuple[T, str]:
        """
        Calls Gemini with response_schema=response_model.
        Returns (validated_model_instance, mode_string).
        Never raises on missing API key or transient API failure — falls back cleanly.
        """
        if not is_llm_configured():
            return fallback_fn(), "deterministic_evidence_fallback"

        model_name = get_gemini_model_name()
        last_err: Optional[str] = None

        for attempt in range(self.max_retries + 1):
            try:
                client = self._build_client()
                if client is None:
                    return fallback_fn(), "deterministic_evidence_fallback"

                from google.genai import types

                response = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.1,
                        response_mime_type="application/json",
                        response_schema=response_model,
                    ),
                )
                raw_text = getattr(response, "text", None) or ""
                if not raw_text.strip():
                    raise ValueError("Empty response from Gemini API")

                parsed = response_model.model_validate_json(raw_text)
                return parsed, f"gemini:{model_name}"
            except Exception as exc:
                last_err = type(exc).__name__
                if attempt < self.max_retries:
                    time.sleep(0.6 * (attempt + 1))

        print(f"[Phase2 LLM] Gemini fallback triggered after {last_err}")
        return fallback_fn(), f"deterministic_fallback_after_{last_err}"

    def generate_text(
        self,
        system_instruction: str,
        user_prompt: str,
        fallback_fn: Callable[[], str],
    ) -> tuple[str, str]:
        """Generates grounded plain-text response with retries and deterministic fallback."""
        if not is_llm_configured():
            return fallback_fn(), "deterministic_evidence_fallback"

        model_name = get_gemini_model_name()
        last_err: Optional[str] = None

        for attempt in range(self.max_retries + 1):
            try:
                client = self._build_client()
                if client is None:
                    return fallback_fn(), "deterministic_evidence_fallback"

                from google.genai import types

                response = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.1,
                    ),
                )
                raw_text = (getattr(response, "text", None) or "").strip()
                if not raw_text:
                    raise ValueError("Empty text response from Gemini API")
                return raw_text, f"gemini:{model_name}"
            except Exception as exc:
                last_err = type(exc).__name__
                if attempt < self.max_retries:
                    time.sleep(0.6 * (attempt + 1))

        print(f"[Phase2 LLM] Gemini text fallback triggered after {last_err}")
        return fallback_fn(), f"deterministic_fallback_after_{last_err}"

    def embed_text(self, text: str) -> Optional[tuple[List[float], str]]:
        """
        Generates an embedding vector via Gemini embedding API when configured.
        Returns None when GEMINI_API_KEY is absent or on failure (caller uses structural descriptor fallback).
        """
        if not is_llm_configured():
            return None

        embed_model = get_gemini_embed_model_name()
        try:
            client = self._build_client()
            if client is None:
                return None
            res = client.models.embed_content(model=embed_model, contents=text)
            embeddings = getattr(res, "embeddings", None)
            if embeddings and len(embeddings) > 0:
                vals = list(getattr(embeddings[0], "values", []) or [])
                if vals:
                    return [float(x) for x in vals], f"gemini:{embed_model}"
        except Exception as exc:
            print(f"[Phase2 Embed] Embedding API unavailable ({type(exc).__name__}), using structural fallback.")
        return None


GLOBAL_GEMINI_CLIENT = GeminiClient()
