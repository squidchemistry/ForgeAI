"""Prompt templates live as .md files next to this module so they are
committed, diffable and reviewable (the assignment requires the generation
prompts to be committed). Substitution uses string.Template ($var) so JSON
braces in prompts need no escaping.
"""

from __future__ import annotations

from pathlib import Path
from string import Template

PROMPT_DIR = Path(__file__).parent


def load(name: str) -> str:
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")


def render(name: str, **vars: object) -> str:
    return Template(load(name)).substitute({k: str(v) for k, v in vars.items()})
