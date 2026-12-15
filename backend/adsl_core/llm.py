"""
Unified LLMClient Adapter for ADSL (Phase 0 / Phase 7):
- Default provider: local Ollama (`ADSL_LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`)
- Optional cloud provider: Google Gemini (`ADSL_LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, `GEMINI_MODEL`)
- Never logs API keys or secrets; enforces timeouts, retries, Pydantic validation,
  and deterministic evidence-grounded fallbacks when local/cloud LLMs are unreachable.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, List, Optional, Type, TypeVar

import requests
from pydantic import BaseModel

from .config import get_settings
from .logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    """Provider-agnostic LLM adapter supporting Ollama (default) and Gemini (env-configured)."""

    def __init__(self, timeout_sec: float = 15.0, max_retries: int = 1):
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    @property
    def provider(self) -> str:
        s = get_settings()
        env_prov = (os.environ.get("ADSL_LLM_PROVIDER") or s.llm_provider or "ollama").strip().lower()
        return env_prov if env_prov in ("ollama", "gemini") else "ollama"

    @property
    def gemini_api_key(self) -> str:
        s = get_settings()
        return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or s.gemini_api_key or "").strip()

    @property
    def gemini_model(self) -> str:
        s = get_settings()
        return (os.environ.get("GEMINI_MODEL") or s.gemini_model or "gemini-2.5-flash").strip()

    @property
    def ollama_base_url(self) -> str:
        s = get_settings()
        return (os.environ.get("OLLAMA_BASE_URL") or s.ollama_base_url or "http://127.0.0.1:11434").rstrip("/")

    @property
    def ollama_model(self) -> str:
        s = get_settings()
        return (os.environ.get("OLLAMA_MODEL") or s.ollama_model or "llama3.1:8b").strip()

    def status(self) -> dict[str, Any]:
        prov = self.provider
        return {
            "provider": prov,
            "model": self.gemini_model if prov == "gemini" else self.ollama_model,
            "gemini_configured": bool(self.gemini_api_key),
            "ollama_base_url": self.ollama_base_url,
        }

    def _call_ollama_chat(self, system_instruction: str, user_prompt: str, json_schema: Optional[dict] = None) -> str:
        url = f"{self.ollama_base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": self.ollama_model,
            "stream": False,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_schema is not None:
            payload["format"] = json_schema
        resp = requests.post(url, json=payload, timeout=min(self.timeout_sec, 4.0))
        resp.raise_for_status()
        data = resp.json()
        return str((data.get("message") or {}).get("content") or data.get("response") or "").strip()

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
        """Generates a Pydantic-validated structured output via Ollama (default) or Gemini, with deterministic fallback."""
        prov = self.provider
        schema_dict = response_model.model_json_schema()
        last_err: Optional[str] = None

        for attempt in range(self.max_retries + 1):
            try:
                if prov == "gemini":
                    if not self.gemini_api_key:
                        return fallback_fn(), "deterministic_evidence_fallback(gemini_key_missing)"
                    raw = self._call_gemini(system_instruction, user_prompt, response_model=response_model)
                    parsed = response_model.model_validate_json(raw)
                    return parsed, f"gemini:{self.gemini_model}"
                else:
                    prompt_with_schema = (
                        f"{user_prompt}\n\nReturn ONLY valid JSON matching schema keys: "
                        f"{list(schema_dict.get('properties', {}).keys())}"
                    )
                    raw = self._call_ollama_chat(system_instruction, prompt_with_schema, json_schema=schema_dict)
                    if not raw:
                        raise ValueError("Empty response from Ollama")
                    parsed = response_model.model_validate_json(raw)
                    return parsed, f"ollama:{self.ollama_model}"
            except Exception as exc:
                last_err = type(exc).__name__
                if attempt < self.max_retries:
                    time.sleep(0.2 * (attempt + 1))

        logger.debug("LLM fallback triggered", extra={"extra_fields": {"provider": prov, "error": last_err}})
        return fallback_fn(), f"deterministic_fallback({prov}:{last_err})"

    def generate_text(
        self,
        system_instruction: str,
        user_prompt: str,
        fallback_fn: Callable[[], str],
    ) -> tuple[str, str]:
        """Generates plain text via Ollama (default) or Gemini, with deterministic fallback."""
        prov = self.provider
        last_err: Optional[str] = None

        for attempt in range(self.max_retries + 1):
            try:
                if prov == "gemini":
                    if not self.gemini_api_key:
                        return fallback_fn(), "deterministic_evidence_fallback(gemini_key_missing)"
                    raw = self._call_gemini(system_instruction, user_prompt, response_model=None)
                    if not raw:
                        raise ValueError("Empty Gemini text response")
                    return raw, f"gemini:{self.gemini_model}"
                else:
                    raw = self._call_ollama_chat(system_instruction, user_prompt)
                    if not raw:
                        raise ValueError("Empty Ollama text response")
                    return raw, f"ollama:{self.ollama_model}"
            except Exception as exc:
                last_err = type(exc).__name__
                if attempt < self.max_retries:
                    time.sleep(0.2 * (attempt + 1))

        return fallback_fn(), f"deterministic_fallback({prov}:{last_err})"

    def embed_text(self, text: str) -> Optional[tuple[List[float], str]]:
        """Generates text embeddings via configured provider, or None so local FAISS/TF-IDF handles it."""
        prov = self.provider
        try:
            if prov == "gemini" and self.gemini_api_key:
                from google import genai
                client = genai.Client(api_key=self.gemini_api_key)
                emb_model = (os.environ.get("GEMINI_EMBED_MODEL") or get_settings().gemini_embed_model).strip()
                res = client.models.embed_content(model=emb_model, contents=text)
                vals = list(res.embeddings[0].values)
                return vals, f"gemini:{emb_model}"
            elif prov == "ollama":
                url = f"{self.ollama_base_url}/api/embeddings"
                resp = requests.post(url, json={"model": self.ollama_model, "prompt": text}, timeout=2.0)
                if resp.status_code == 200:
                    vec = resp.json().get("embedding")
                    if isinstance(vec, list) and vec:
                        return [float(x) for x in vec], f"ollama:{self.ollama_model}"
        except Exception:
            pass
        return None


GLOBAL_LLM_CLIENT = LLMClient()
