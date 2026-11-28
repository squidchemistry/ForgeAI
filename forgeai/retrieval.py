"""Hybrid BM25 + dense retrieval.

Scores exposed per hit:
* ``bm25``     - BM25 normalised by the best hit for this query (relative)
* ``dense``    - cosine similarity (absolute, comparable across queries)
* ``coverage`` - fraction of query content terms present in the chunk (absolute)
* ``score``    - bm25_weight * bm25 + (1 - bm25_weight) * dense

The groundability guard should use the *absolute* signals (dense, coverage);
the relative BM25 score is always 1.0 for the top hit and says nothing about
whether the corpus actually covers a topic.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .docs import Chunk
from .llm import Embedder

_STOP = set(
    "a an and are as at be by can do does for from has have how i in is it its may of on or our "
    "should that the their there this to was we what when where which who why will with you your".split()
)


def stem(token: str) -> str:
    """Light suffix stripping so 'installation' ~ 'install' and 'times' ~ 'time'.
    (Rehearsal on an unseen brief: exact words made 'installation times' look
    absent from a catalogue with an install_lead_time_days column.)
    Applied identically to queries and documents, so it only has to be consistent."""
    if not token.isalpha() or len(token) < 4:
        return token
    t = token
    for pattern in (r"ations?$", r"(ing|ed)$", r"(?<=[sxz])es$|(?<=ch)es$|(?<=sh)es$", r"(?<!s)s$", r"e$"):
        cut = re.sub(pattern, "", t)
        if cut != t and len(cut) >= 3:
            t = cut
    return t


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


class BM25:
    """Lucene-variant BM25. IDF = ln(1 + (N - n + .5)/(n + .5)) is always
    positive, unlike classic Okapi, which goes <= 0 for terms in half the
    corpus - fatal on the 2-3 document folders a live review may bring."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(doc) for doc in corpus]
        self.lens = np.array([len(doc) for doc in corpus], dtype=np.float32)
        self.avgdl = float(self.lens.mean()) or 1.0
        n = len(corpus)
        df = Counter(t for doc in corpus for t in set(doc))
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def get_scores(self, query: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.tfs), dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.lens / self.avgdl)
        for t in set(query):
            if t not in self.idf:
                continue
            tf = np.array([d.get(t, 0) for d in self.tfs], dtype=np.float32)
            scores += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
        return scores


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25: float
    dense: float
    coverage: float


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, bm25_weight: float = 0.5):
        if not chunks:
            raise ValueError("No chunks to index - is the docs folder empty?")
        self.chunks = chunks
        self.embedder = embedder
        self.bm25_weight = bm25_weight if embedder else 1.0
        self._tokens = [tokenize(c.text) for c in chunks]
        self._token_sets = [set(t) for t in self._tokens]
        self.bm25 = BM25(self._tokens)
        self.matrix = embedder.embed([c.text for c in chunks]) if embedder else None

    def search(self, query: str, top_k: int = 5, min_score: float = 0.0) -> list[Hit]:
        q_tokens = tokenize(query)
        raw = self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(self.chunks), dtype=np.float32)
        bm25 = raw / raw.max() if raw.max() > 0 else raw
        if self.matrix is not None and self.embedder is not None:
            q = self.embedder.embed([query])[0]
            dense = np.clip(self.matrix @ q, 0.0, 1.0)
        else:
            dense = np.zeros(len(self.chunks), dtype=np.float32)
        w = self.bm25_weight
        combined = w * bm25 + (1 - w) * dense
        q_set = set(q_tokens)
        hits = []
        for i in np.argsort(-combined)[: max(top_k, 1)]:
            if combined[i] < min_score:
                continue
            cov = len(q_set & self._token_sets[i]) / len(q_set) if q_set else 0.0
            hits.append(Hit(self.chunks[i], float(combined[i]), float(bm25[i]), float(dense[i]), cov))
        return hits
