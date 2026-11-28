"""Test doubles."""

from __future__ import annotations

import json
from typing import Any, Callable

from forgeai.llm import BaseLLM, LLMError


class RouterLLM(BaseLLM):
    """Fake LLM that answers by matching a marker string in the last user
    message. A route value is a dict/str, or a callable(prompt) -> dict/str.
    Unmatched prompts raise LLMError (like a dead model would)."""

    def __init__(self, routes: list[tuple[str, Any]], role: str = "test"):
        super().__init__("router", role, max_json_retries=0)
        self.routes = routes
        self.prompts: list[str] = []

    def _raw_chat(self, messages, *, fmt, temperature, max_tokens):
        prompt = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        self.prompts.append(prompt)
        for marker, response in self.routes:
            if marker in prompt:
                out = response(prompt) if callable(response) else response
                return (json.dumps(out) if not isinstance(out, str) else out), 0, 0
        raise LLMError(f"no route for prompt starting {prompt[:60]!r}")


def between(text: str, start: str, end: str) -> str:
    return text.split(start, 1)[1].split(end, 1)[0].strip()


Route = tuple[str, Any | Callable[[str], Any]]
