"""LLM + embedding clients.

* Ollama over plain HTTP (no SDK dependency).
* Structured output: the pydantic JSON schema is passed as Ollama's ``format``
  (grammar-constrained decoding), then validated; on failure the model is
  shown the validation error and asked again.
* Disk cache keyed on the full request, so re-runs are cheap and the demo
  runs are reproducible.
* Usage accounting per role (tokens, latency, calls) for the budget/report.
"""

from __future__ import annotations

import hashlib
import json
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import httpx
import numpy as np
from pydantic import BaseModel, ValidationError

from .config import Settings

T = TypeVar("T", bound=BaseModel)
Message = dict[str, str]


class LLMError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Usage accounting
# --------------------------------------------------------------------------- #


@dataclass
class RoleUsage:
    calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


@dataclass
class Usage:
    by_role: dict[str, RoleUsage] = field(default_factory=lambda: defaultdict(RoleUsage))

    def record(self, role: str, *, prompt: int, completion: int, seconds: float, cached: bool) -> None:
        u = self.by_role[role]
        u.calls += 1
        u.cache_hits += int(cached)
        u.prompt_tokens += prompt
        u.completion_tokens += completion
        u.seconds += seconds

    @property
    def total_tokens(self) -> int:
        return sum(u.prompt_tokens + u.completion_tokens for u in self.by_role.values())

    def as_dict(self) -> dict[str, Any]:
        return {role: vars(u) for role, u in self.by_role.items()}


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #


class DiskCache:
    def __init__(self, root: Path | None):
        self.root = Path(root) if root else None

    def _path(self, key: str) -> Path:
        assert self.root is not None
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Any | None:
        if not self.root:
            return None
        p = self._path(key)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None
        return None

    def set(self, key: str, value: Any) -> None:
        if not self.root:
            return
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value), encoding="utf-8")


def _key(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


# --------------------------------------------------------------------------- #
# Chat models
# --------------------------------------------------------------------------- #


class BaseLLM(ABC):
    """Shared caching, accounting and JSON-repair logic."""

    def __init__(
        self,
        model: str,
        role: str,
        *,
        temperature: float = 0.0,
        seed: int = 42,
        cache: DiskCache | None = None,
        usage: Usage | None = None,
        max_json_retries: int = 2,
    ):
        self.model = model
        self.role = role
        self.temperature = temperature
        self.seed = seed
        self.cache = cache or DiskCache(None)
        self.usage = usage or Usage()
        self.max_json_retries = max_json_retries

    @abstractmethod
    def _raw_chat(
        self, messages: list[Message], *, fmt: Any, temperature: float, max_tokens: int | None
    ) -> tuple[str, int, int]:
        """Return (content, prompt_tokens, completion_tokens)."""

    def chat(
        self,
        messages: list[Message],
        *,
        fmt: Any = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        temp = self.temperature if temperature is None else temperature
        key = _key({"m": self.model, "msgs": messages, "fmt": fmt, "t": temp, "s": self.seed, "n": max_tokens})
        t0 = time.perf_counter()
        if (hit := self.cache.get(key)) is not None:
            self.usage.record(self.role, prompt=0, completion=0, seconds=0.0, cached=True)
            return hit["content"]
        content, p, c = self._raw_chat(messages, fmt=fmt, temperature=temp, max_tokens=max_tokens)
        self.usage.record(self.role, prompt=p, completion=c, seconds=time.perf_counter() - t0, cached=False)
        self.cache.set(key, {"content": content})
        return content

    def complete_json(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> T:
        """Constrained decode -> validate -> retry with the error shown to the model."""
        msgs = list(messages)
        fmt = schema.model_json_schema()
        last_err = ""
        for _ in range(self.max_json_retries + 1):
            raw = self.chat(msgs, fmt=fmt, temperature=temperature, max_tokens=max_tokens)
            try:
                return schema.model_validate_json(_strip_fences(raw))
            except ValidationError as e:
                last_err = str(e)
                msgs = msgs + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": "That JSON did not match the required schema:\n"
                        f"{last_err[:1500]}\nReturn ONLY the corrected JSON object.",
                    },
                ]
        raise LLMError(f"{self.role}: could not get valid {schema.__name__} after retries: {last_err[:500]}")


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


_TRANSIENT = {502, 503, 504, 520, 522, 524}  # tunnel/proxy hiccups (e.g. Cloudflare)


def _post_with_retry(client: httpx.Client, url: str, payload: dict, attempts: int = 3) -> httpx.Response:
    for i in range(attempts):
        try:
            r = client.post(url, json=payload)
            if r.status_code not in _TRANSIENT or i == attempts - 1:
                return r
        except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError):
            if i == attempts - 1:
                raise
        time.sleep(2 * (i + 1))
    raise AssertionError("unreachable")


class OllamaLLM(BaseLLM):
    def __init__(self, settings: Settings, model: str, role: str, usage: Usage | None = None):
        super().__init__(
            model,
            role,
            temperature=settings.temperature,
            seed=settings.seed,
            cache=DiskCache(settings.cache_dir / "llm"),
            usage=usage,
            max_json_retries=settings.max_json_retries,
        )
        self.url = settings.ollama_url.rstrip("/")
        self.num_ctx = settings.num_ctx
        self.client = httpx.Client(timeout=settings.request_timeout)

    def _raw_chat(self, messages, *, fmt, temperature, max_tokens):
        options: dict[str, Any] = {"temperature": temperature, "seed": self.seed, "num_ctx": self.num_ctx}
        if max_tokens:
            options["num_predict"] = max_tokens
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "stream": False, "options": options}
        if fmt is not None:
            payload["format"] = fmt
        try:
            r = _post_with_retry(self.client, f"{self.url}/api/chat", payload)
            if r.status_code == 400 and isinstance(fmt, dict):
                # Older servers / exotic schemas: fall back to plain JSON mode.
                payload["format"] = "json"
                r = _post_with_retry(self.client, f"{self.url}/api/chat", payload)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"Ollama request failed ({self.model}): {e}") from e
        data = r.json()
        return data["message"]["content"], data.get("prompt_eval_count", 0), data.get("eval_count", 0)


class ScriptedLLM(BaseLLM):
    """Test double: returns queued responses (str or callable(messages)->str)."""

    def __init__(self, responses: list[Any], role: str = "test"):
        super().__init__("scripted", role)
        self.responses = list(responses)
        self.calls: list[list[Message]] = []

    def _raw_chat(self, messages, *, fmt, temperature, max_tokens):
        self.calls.append(messages)
        if not self.responses:
            raise LLMError("ScriptedLLM ran out of responses")
        r = self.responses.pop(0)
        content = r(messages) if callable(r) else r
        if isinstance(content, (dict, list)):
            content = json.dumps(content)
        return content, 0, 0


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #


class Embedder(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised (n, d) float32 matrix."""


class OllamaEmbedder(Embedder):
    def __init__(self, settings: Settings, batch_size: int = 32):
        self.model = settings.models.embed
        self.url = settings.ollama_url.rstrip("/")
        self.cache = DiskCache(settings.cache_dir / "emb")
        self.batch_size = batch_size
        self.client = httpx.Client(timeout=settings.request_timeout)

    def embed(self, texts: list[str]) -> np.ndarray:
        out: list[list[float] | None] = [None] * len(texts)
        missing: list[int] = []
        keys = [_key({"m": self.model, "t": t}) for t in texts]
        for i, k in enumerate(keys):
            if (hit := self.cache.get(k)) is not None:
                out[i] = hit
            else:
                missing.append(i)
        for start in range(0, len(missing), self.batch_size):
            idx = missing[start : start + self.batch_size]
            try:
                r = _post_with_retry(self.client, f"{self.url}/api/embed",
                                     {"model": self.model, "input": [texts[i] for i in idx]})
                r.raise_for_status()
            except httpx.HTTPError as e:
                raise LLMError(f"Ollama embed failed ({self.model}): {e}") from e
            for i, vec in zip(idx, r.json()["embeddings"]):
                out[i] = vec
                self.cache.set(keys[i], vec)
        mat = np.asarray(out, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.clip(norms, 1e-8, None)


# --------------------------------------------------------------------------- #
# Factory helpers
# --------------------------------------------------------------------------- #


def make_llm(settings: Settings, role: str, usage: Usage | None = None) -> OllamaLLM:
    """role in {factory, agent, judge}."""
    model = getattr(settings.models, role)
    return OllamaLLM(settings, model, role, usage=usage)
