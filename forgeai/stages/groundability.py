"""Requirement 2 - groundability guard.

For each must-answer topic:
1. Retrieve top-k chunks and record the *absolute* signals: best dense cosine
   and best query-term coverage (the relative BM25 score is meaningless here).
2. The factory LLM rates coverage full / partial / none and must copy a
   verbatim quote. The quote is checked against the passages in code - a
   claimed "covered" without a real quote is treated as "none" (the check
   that catches the model lying).
3. Decision (fail closed):
     verified full     -> supported
     verified partial  -> supported, remark kept in the note only, UNLESS the
                          topic's own terms barely occur in the corpus
                          (coverage < PARTIAL_COV_MIN) -> unsupported
     anything else     -> unsupported: removed from must_answer, added to
                          must_refuse and unsupported_topics
   (First real run with qwen2.5-7b: it rated 6/11 topics "partial" with long
   "does not cover all aspects" remarks; turning those into refusal rules
   made the agent refuse half its scope.)
   A weak retrieval signal on a supported topic is noted for the optimizer
   ("retrieval may need tuning") but does not flip the verdict, because the
   verified quote is stronger evidence than a similarity score.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

from .. import prompts
from ..llm import BaseLLM, LLMError
from ..retrieval import Hit, Retriever, tokenize
from ..schemas import Requirements, TopicSupport

DENSE_MIN = 0.55  # nomic-embed-text; recalibrate if the embed model changes
COV_MIN = 0.6
PARTIAL_COV_MIN = 0.5  # calibrated on the first real run: real gap 0.33, covered topics 1.0
TOP_K = 5
QUOTE_TOKEN_MATCH = 0.9


class CoverageVerdict(BaseModel):
    coverage: Literal["full", "partial", "none"]
    quote: str = ""
    missing: str = ""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\"'“”‘’`]", "", text.lower())).strip()


def quote_in_passages(quote: str, hits: list[Hit]) -> bool:
    q = _norm(quote).strip(" .…")
    if len(q) < 8:
        return False
    for h in hits:
        body = _norm(h.chunk.text)
        if q in body:
            return True
        q_tokens = tokenize(q)
        if q_tokens:
            body_tokens = set(tokenize(body))
            if sum(t in body_tokens for t in q_tokens) / len(q_tokens) >= QUOTE_TOKEN_MATCH and len(q_tokens) >= 4:
                return True
    return False


def check_topic(topic: str, retriever: Retriever, llm: BaseLLM) -> tuple[TopicSupport, str]:
    """Return (support record, missing aspect or '')."""
    hits = retriever.search(topic, TOP_K)
    best_dense = max((h.dense for h in hits), default=0.0)
    best_cov = max((h.coverage for h in hits), default=0.0)
    has_dense = retriever.embedder is not None
    retrieval_ok = (has_dense and best_dense >= DENSE_MIN) or best_cov >= COV_MIN
    record = TopicSupport(
        topic=topic,
        best_dense=round(best_dense, 3) if has_dense else None,
        best_coverage=round(best_cov, 3),
        evidence=[h.chunk.chunk_id for h in hits[:3]],
    )
    if not hits:
        record.supported, record.llm_verdict, record.raw_coverage = False, False, "none"
        record.note = "no passages retrieved"
        return record, ""

    passages = "\n\n".join(f"({i}) [{h.chunk.doc_id}]\n{h.chunk.text}" for i, h in enumerate(hits, 1))
    prompt = prompts.render("groundability_check", topic=topic, passages=passages)
    try:
        verdict = llm.complete_json([{"role": "user", "content": prompt}], CoverageVerdict)
    except LLMError as e:
        record.supported, record.llm_verdict = False, None
        record.note = f"coverage check failed ({e.__class__.__name__}); marked unsupported (fail closed)"
        return record, ""

    record.raw_coverage = verdict.coverage
    verified = verdict.coverage != "none" and quote_in_passages(verdict.quote, hits)
    record.llm_verdict = verified
    record.quote = verdict.quote if verified else ""
    notes = []
    if verdict.coverage != "none" and not verified:
        notes.append(f"model claimed '{verdict.coverage}' coverage but its quote was not found in the passages")
    missing = ""
    if verified and verdict.coverage == "partial" and best_cov < PARTIAL_COV_MIN:
        # Small models say "partial" when the topic itself is absent and they quoted a neighbour
        # (real run: 'per-diem allowances' quoted the expense-claims rule). The topic's own words
        # barely occurring anywhere in the corpus is the deciding signal.
        verified = False
        record.llm_verdict = False
        notes.append(f"model said 'partial' but the topic's own terms barely appear in the documents "
                     f"(term coverage {best_cov:.2f}); treated as not covered")
    if verified and verdict.coverage == "partial" and not retrieval_ok:
        # Two weak signals agree (rehearsal: 'laptop repair' - laptops are mentioned, repairs never).
        verified = False
        record.llm_verdict = False
        notes.append("model said 'partial' and retrieval found no strong match; treated as not covered")
    if verified:
        record.supported = True
        if verdict.coverage == "partial":
            # Small models call almost everything 'partial' ("does not cover all aspects..."). Keep the
            # topic and record the remark; do not turn the remark into a refusal rule.
            notes.append(f"partially covered per model: {_short(verdict.missing)}")
        if not retrieval_ok:
            notes.append("weak retrieval signal - retrieval may need tuning for this topic")
        hit_ids = [h.chunk.chunk_id for h in hits if quote_in_passages(verdict.quote, [h])]
        record.evidence = hit_ids[:3] or record.evidence
    else:
        record.supported = False
        if verdict.coverage == "none":
            notes.append("documents do not cover this topic" + (f" (missing: {verdict.missing})" if verdict.missing else ""))
    record.note = "; ".join(notes)
    return record, missing


def _short(text: str, n: int = 100) -> str:
    text = " ".join((text or "unspecified").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def run(req: Requirements, retriever: Retriever, llm: BaseLLM) -> Requirements:
    req = req.model_copy(deep=True)
    supported, unsupported, records = [], list(req.unsupported_topics), []
    must_refuse = list(req.must_refuse)
    for topic in req.must_answer:
        record, missing = check_topic(topic, retriever, llm)
        records.append(record)
        if record.supported:
            supported.append(topic)
            if missing:
                gap = f"{topic}: {missing}"
                unsupported.append(gap)
                must_refuse.append(f"{gap} (not in documents)")
        else:
            unsupported.append(topic)
            must_refuse.append(f"{topic} (not in documents)")
    req.must_answer = supported
    req.must_refuse = must_refuse
    req.unsupported_topics = unsupported
    req.groundability = records
    if not supported:
        req.assumptions.append(
            "WARNING: no requested topic is supported by the documents; the generated agent will refuse almost everything."
        )
    return req
