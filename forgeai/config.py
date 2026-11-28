"""Settings loaded from forgeai.yaml (or $FORGE_CONFIG) with env overrides."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    factory: str = "qwen2.5:7b-instruct"
    agent: str = "qwen2.5:7b-instruct"
    judge: str = "llama3.1:8b"
    embed: str = "nomic-embed-text"


class Budget(BaseModel):
    """Caps optimizer work (core stages always run so a report is always written)."""
    max_tokens: int | None = None    # real model tokens (prompt + completion), cache hits excluded
    max_minutes: float | None = None  # wall clock for the whole build


class Settings(BaseModel):
    ollama_url: str = "http://localhost:11434"
    models: ModelConfig = ModelConfig()
    temperature: float = 0.0
    seed: int = 42
    num_ctx: int = 8192
    cache_dir: Path = Path(".forge_cache")
    request_timeout: float = 300.0
    max_json_retries: int = 2
    budget: Budget = Field(default_factory=Budget)


def load_settings(path: str | Path | None = None) -> Settings:
    path = Path(path or os.environ.get("FORGE_CONFIG", "forgeai.yaml"))
    data: dict = {}
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    settings = Settings.model_validate(data)
    if url := os.environ.get("FORGE_OLLAMA_URL"):
        settings.ollama_url = url
    for role in ("factory", "agent", "judge", "embed"):
        if val := os.environ.get(f"FORGE_MODEL_{role.upper()}"):
            setattr(settings.models, role, val)
    return settings
