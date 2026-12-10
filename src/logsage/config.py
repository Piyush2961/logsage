"""Runtime configuration, loaded from environment variables (prefix ``LOGSAGE_``).

Anthropic settings use the SDK's conventional names (``ANTHROPIC_API_KEY``,
``ANTHROPIC_MODEL``) so the model can be switched without code changes.
Secrets are ``SecretStr`` and never have defaults: they come from the environment only.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# USD per million (input, output) tokens, for the eval's cost column. Prompts stay far below
# Haiku 5.5's 100K-token price tier. Unknown models report no cost unless the
# LOGSAGE_LLM_*_USD_PER_MTOK overrides are set.
MODEL_PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LOGSAGE_", env_file=".env", extra="ignore")

    # LLM
    anthropic_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ANTHROPIC_API_KEY", "LOGSAGE_ANTHROPIC_API_KEY"),
    )
    anthropic_model: str = Field(
        default="claude-sonnet-5-5",
        validation_alias=AliasChoices("ANTHROPIC_MODEL", "LOGSAGE_ANTHROPIC_MODEL"),
    )
    max_prompt_tokens: int = Field(default=12_000, gt=0)
    llm_max_retries: int = Field(default=1, ge=0)  # re-asks after an invalid report
    llm_max_tokens: int = Field(default=16_000, gt=0)
    llm_timeout_s: float = Field(default=120.0, gt=0)
    # None = the model's default effort.
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    llm_input_usd_per_mtok: float | None = Field(default=None, ge=0)
    llm_output_usd_per_mtok: float | None = Field(default=None, ge=0)

    # Extraction
    extract_context_lines: int = Field(default=30, ge=0)
    extract_max_lines: int = Field(default=300, gt=0)

    # Triage
    confidence_threshold: float = Field(default=0.6, ge=0, le=1)
    top_k: int = Field(default=5, gt=0)
    rrf_k: int = Field(default=60, gt=0)

    # Embeddings / retrieval
    embedder_dir: Path = Path("models/all-MiniLM-L6-v2")
    embed_max_length: int = Field(default=256, ge=2)  # tokens; MiniLM was trained on 256
    embed_batch_size: int = Field(default=32, gt=0)
    chroma_dir: Path = Path(".chroma")
    chroma_collection: str = "incidents"

    # Storage
    mongo_url: str = "mongodb://localhost:27017"
    mongo_db: str = "logsage"  # LOGSAGE_MONGO_URL=memory keeps history in process memory

    # REST API: when set, requests must send "Authorization: Bearer <token>".
    api_token: SecretStr | None = None

    # Sources
    jenkins_url: str | None = None
    jenkins_user: str | None = None
    jenkins_token: SecretStr | None = None
    github_token: SecretStr | None = None
    github_repo: str | None = None  # "owner/name"
    orchestrix_url: str | None = None  # Orchestrix controller, e.g. http://localhost:8000

    # MCP: log files the server may read (paths outside these are refused). JSON list in env.
    mcp_log_roots: list[Path] = Field(default_factory=lambda: [Path(".")])

    # Safety: tools that write (record_fix, GitHub comments) are off unless enabled.
    enable_write_tools: bool = False

    def token_prices(self, model: str | None = None) -> tuple[float, float] | None:
        """USD per million (input, output) tokens for ``model``; ``None`` when unknown."""
        known = MODEL_PRICES_USD_PER_MTOK.get(model or self.anthropic_model, (None, None))
        inp = self.llm_input_usd_per_mtok if self.llm_input_usd_per_mtok is not None else known[0]
        out = self.llm_output_usd_per_mtok if self.llm_output_usd_per_mtok is not None else known[1]
        return (inp, out) if inp is not None and out is not None else None


@lru_cache
def get_settings() -> Settings:
    """Return a process-wide cached Settings instance."""
    return Settings()
