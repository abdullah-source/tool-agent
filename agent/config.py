"""Central configuration.

Everything that changes between "my laptop" and "production" lives here and is
read from environment variables. Code never hardcodes a provider, a key, or a
host. This is the 12-factor-app idea: config comes from the environment, not the
source tree, so the same image runs anywhere.

This mirrors the swap-by-config style of the companion project anchor-rag: pick
a provider with one env var, and nothing downstream changes.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- which model provider to use -----------------------------------------
    # "stub" needs no API key and runs fully offline: it follows a scripted
    # policy good enough to solve the sample task, which keeps the test suite
    # free and deterministic. Swap to "anthropic" once a key is set, with zero
    # code changes elsewhere.
    provider: Literal["stub", "anthropic"] = "stub"

    # --- provider credentials / model names ----------------------------------
    # The key is read from the environment, never hardcoded. If it is missing
    # while the anthropic provider is selected, construction fails loudly.
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-haiku-4-5-20251001"
    anthropic_max_tokens: int = 1024

    # --- the agent loop -------------------------------------------------------
    # The single most important safety knob: the loop will never run more than
    # this many think-act-observe cycles, so a confused or adversarial model
    # cannot spin forever or rack up unbounded cost. See docs/EXPLAINER.md.
    max_steps: int = 8

    # --- the tool sandbox -----------------------------------------------------
    # File tools may only touch paths inside this directory. Anything resolving
    # outside it (including via "..") is refused. This is the trust boundary
    # between the model's requests and the real filesystem.
    sandbox_dir: Path = Field(default=Path("sandbox"))

    app_name: str = "tool-agent"


@lru_cache
def get_settings() -> Settings:
    """Cached so the whole process shares one immutable Settings object."""
    return Settings()
