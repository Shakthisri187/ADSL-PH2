"""
Refactored Investigations LLM Adapter:
Delegates cleanly to unified `adsl_core.llm.LLMClient` (Ollama default, Gemini via env var),
preserving legacy compatibility aliases (`GeminiClient`, `GLOBAL_GEMINI_CLIENT`).
"""

from __future__ import annotations

import os
from typing import Any

from adsl_core.llm import GLOBAL_LLM_CLIENT, LLMClient

GeminiClient = LLMClient
GLOBAL_GEMINI_CLIENT = GLOBAL_LLM_CLIENT


def get_gemini_api_key() -> str:
    return GLOBAL_LLM_CLIENT.gemini_api_key


def is_llm_configured() -> bool:
    if GLOBAL_LLM_CLIENT.provider == "gemini":
        return bool(get_gemini_api_key())
    return True


def get_gemini_model_name() -> str:
    return GLOBAL_LLM_CLIENT.gemini_model


def get_gemini_embed_model_name() -> str:
    return (os.environ.get("GEMINI_EMBED_MODEL") or "gemini-embedding-001").strip()

