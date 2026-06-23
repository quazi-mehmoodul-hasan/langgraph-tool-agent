"""Application configuration (env-driven, 12-factor)."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Strategy: which chat model drives the agent.
    #   scripted -> deterministic, no keys/network (default; used by CI)
    #   openai   -> ChatOpenAI
    #   anthropic-> ChatAnthropic
    llm_provider: Literal["scripted", "openai", "anthropic"] = "scripted"

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-4-6"

    temperature: float = 0.0

    # Loop safety: hard caps so a misbehaving model can't spin forever.
    max_steps: int = 6           # agent-node invocations before forced stop
    recursion_limit: int = 25    # LangGraph's own super-step ceiling

    @property
    def offline(self) -> bool:
        return self.llm_provider == "scripted"


@lru_cache
def get_settings() -> Settings:
    return Settings()
