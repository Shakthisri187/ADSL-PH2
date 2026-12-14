"""
Single configuration module reading backend/.env once cleanly.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Dict
from dotenv import load_dotenv
from pydantic import BaseModel, Field


BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENV_PATH = os.path.join(BACKEND_DIR, ".env")


class ADSLSettings(BaseModel):
    postgres_host: str = Field(default="localhost")
    postgres_port: int = Field(default=5432)
    postgres_user: str = Field(default="postgres")
    postgres_password: str = Field(default="postgres")
    postgres_db: str = Field(default="postgres")

    sbi_database_url: str = Field(default="")
    axis_database_url: str = Field(default="")
    iob_database_url: str = Field(default="")

    token_secret: str = Field(default="")
    llm_provider: str = Field(default="ollama")
    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_model: str = Field(default="llama3.1:8b")
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.5-flash")
    gemini_embed_model: str = Field(default="gemini-embedding-001")
    use_learned_bank_models: bool = Field(default=True)

    def bank_dsn(self, bank_name: str) -> str:
        b = bank_name.strip().upper()
        mapping = {
            "SBI": self.sbi_database_url or self._build_dsn("sbi_db"),
            "AXIS": self.axis_database_url or self._build_dsn("axis_db"),
            "IOB": self.iob_database_url or self._build_dsn("iob_db"),
            "CENTRAL": self._build_dsn(self.postgres_db),
            "POSTGRES": self._build_dsn(self.postgres_db),
        }
        if b not in mapping:
            raise ValueError(f"Unknown database target: {bank_name}")
        return mapping[b]

    def _build_dsn(self, dbname: str) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{dbname}"
        )

    @property
    def bank_names(self) -> tuple[str, ...]:
        return ("SBI", "AXIS", "IOB")

    def all_bank_dsns(self) -> Dict[str, str]:
        return {b: self.bank_dsn(b) for b in self.bank_names}


@lru_cache(maxsize=1)
def get_settings() -> ADSLSettings:
    load_dotenv(ENV_PATH, override=False)
    return ADSLSettings(
        postgres_host=os.environ.get("POSTGRES_HOST", "localhost"),
        postgres_port=int(os.environ.get("POSTGRES_PORT", "5432")),
        postgres_user=os.environ.get("POSTGRES_USER", "postgres"),
        postgres_password=os.environ.get("POSTGRES_PASSWORD", "postgres"),
        postgres_db=os.environ.get("POSTGRES_DB", "postgres"),
        sbi_database_url=os.environ.get("SBI_DATABASE_URL", ""),
        axis_database_url=os.environ.get("AXIS_DATABASE_URL", ""),
        iob_database_url=os.environ.get("IOB_DATABASE_URL", ""),
        token_secret=os.environ.get("ADSL_TOKEN_SECRET", ""),
        llm_provider=os.environ.get("ADSL_LLM_PROVIDER", "ollama"),
        ollama_base_url=os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        ollama_model=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
        gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
        gemini_embed_model=os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001"),
        use_learned_bank_models=os.environ.get("ADSL_USE_LEARNED_BANK_MODELS", "true").strip().lower() in ("1", "true", "yes"),
    )
