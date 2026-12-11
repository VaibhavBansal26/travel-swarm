"""Runtime settings, read from the environment (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

DEFAULT_MODEL = "anthropic:claude-sonnet-5-5"


def _default_model() -> str:
    """Pick a sensible default based on which provider key is configured."""
    if os.getenv("SWARM_MODEL"):
        return os.environ["SWARM_MODEL"]
    if not os.getenv("ANTHROPIC_API_KEY") and os.getenv("OPENAI_API_KEY"):
        return "openai:gpt-4o"
    return DEFAULT_MODEL


@dataclass(frozen=True)
class Settings:
    model: str
    temperature: float | None = None  # None -> provider default (some models reject custom values)
    max_retries: int = 3
    retry_base_delay: float = 2.0
    recursion_limit: int = 40
    db_path: str | None = None  # None -> in-memory checkpointer

    @classmethod
    def from_env(cls, **overrides: object) -> Settings:
        load_dotenv()
        values: dict[str, object] = {
            "model": _default_model(),
            "temperature": float(os.environ["SWARM_TEMPERATURE"]) if os.getenv("SWARM_TEMPERATURE") else None,
            "max_retries": int(os.getenv("SWARM_MAX_RETRIES", "3")),
            "retry_base_delay": float(os.getenv("SWARM_RETRY_DELAY", "2.0")),
            "recursion_limit": int(os.getenv("SWARM_RECURSION_LIMIT", "40")),
            "db_path": os.getenv("SWARM_DB_PATH") or None,
        }
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)  # type: ignore[arg-type]
