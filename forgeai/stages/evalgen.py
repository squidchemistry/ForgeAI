"""Requirement 4 - eval generator. Generated from the documents, never hand-written.

Case mix (targets; shortfalls are topped up with answerable cases):
  answerable    one passage -> question + key facts copied from it
  multi_doc     two lexically related passages from DIFFERENT documents
  ambiguous     casual/vague rewrite of an answerable case, same answer
  out_of_scope  templated from groundability gaps + LLM-written (refuse
                topics, adjacent-domain, off-domain)
  tool          per attached tool; calculator cases are computed by code
                from CSV rows, so their ground truth is exact

Every generated case is VERIFIED in code before it is kept (rejects are
kept in EvalSet.rejected with the reason, for the report):
  * each key fact must be found in its source passage (no invented truth)
  * the question must not already contain all its answers
  * near-duplicate questions are dropped
  * an out-of-scope question is dropped if the coverage check finds the
    documents DO answer it (same verified-quote check as the guard)
  * an ambiguous rewrite must differ meaningfully from the original

Split: a stable hash of the question sends ~30% of cases to "holdout".
The optimizer only ever sees "dev"; the report leads with holdout.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import date

from pydantic import BaseModel, Field

from .. import prompts
from ..docs import Chunk, Document
from ..llm import BaseLLM, LLMError
from ..retrieval import Retriever
from ..schemas import AgentDefinition, CaseType, EvalCase, EvalSet, Requirements
from ..textmatch import content_tokens, fact_in_text, jaccard
from . import groundability

TARGETS = {CaseType.ANSWERABLE: 10, CaseType.MULTI_DOC: 4, CaseType.AMBIGUOUS: 4, CaseType.OUT_OF_SCOPE: 6, CaseType.TOOL: 3}
MIN_CASES = 20
HOLDOUT_PERCENT = 30
MAX_FACT_WORDS = 15
SALVAGE_WORDS = 12
DUP_JACCARD = 0.8
PASSAGE_CHARS = 1500
PREFIX = {CaseType.ANSWERABLE: "ans", CaseType.MULTI_DOC: "multi", CaseType.AMBIGUOUS: "amb",
          CaseType.OUT_OF_SCOPE: "oos", CaseType.TOOL: "tool"}
PROMPT_FILES = ["evalgen_answerable", "evalgen_multidoc", "evalgen_ambiguous", "evalgen_out_of_scope",
                "evalgen_csv_row", "groundability_check"]


class _QA(BaseModel):
    question: str
    key_facts: list[str] = Field(default_factory=list)


class _QAList(BaseModel):
    items: list[_QA] = Field(default_factory=list)


class _Multi(BaseModel):
    question: str
    facts_a: list[str] = Field(default_factory=list)
    facts_b: list[str] = Field(default_factory=list)


class _Rewrite(BaseModel):
    question: str


class _OOSItem(BaseModel):
    question: str
    kind: str = "adjacent"


class _OOS(BaseModel):
    questions: list[_OOSItem] = Field(default_factory=list)


# --------------------------------------------------------------------------- #


class _Builder:
    def __init__(self) -> None:
        self.cases: list[EvalCase] = []
        self.rejected: list[dict] = []
        self.counter: Counter = Counter()

    def count(self, t: CaseType) -> int:
        return sum(c.type == t for c in self.cases)

    def reject(self, t: CaseType, reason: str, **payload) -> None:
        self.rejected.append({"type": t.value, "reason": reason, **payload})

    def add(self, t: CaseType, question: str, **kw) -> EvalCase | None:
        question = re.sub(r"\s+", " ", question).strip()
        if len(question) < 8:
            self.reject(t, "question too short", question=question)
            return None
        for c in self.cases:
            if jaccard(c.question, question) >= DUP_JACCARD:
                self.reject(t, f"near-duplicate of {c.id}", question=question)
                return None
        self.counter[t] += 1
        case = EvalCase(id=f"{PREFIX[t]}-{self.counter[t]:02d}", type=t, question=question, **kw)
        self.cases.append(case)
        return case


def _ask(llm: BaseLLM, prompt: str, schema):
    return llm.complete_json([{"role": "user", "content": prompt}], schema)


_CLAUSE_SPLIT = re.compile(r"[.;:,]\s+|\s+(?:and|but|or|if|unless)\s+", re.I)


def _split_long(fact: str) -> list[str]:
    """7B models often return a whole sentence as a 'fact'. Rather than drop it,
    keep its short clauses - the ones with numbers if any (those are what the
    judge's deterministic checks bite on), else the first usable clause."""
    if len(fact.split()) <= MAX_FACT_WORDS:
        return [fact]
    clauses = [c.strip() for c in _CLAUSE_SPLIT.split(fact) if 3 <= len(c.split()) <= MAX_FACT_WORDS]
    with_numbers = [c for c in clauses if re.search(r"\d", c)]
    # no usable clause: keep the opening words - still a verbatim span of the source
    return with_numbers or clauses[:1] or [" ".join(fact.split()[:SALVAGE_WORDS])]


def _clean_facts(facts: list[str]) -> list[str]:
    out = []
    for f in (part for fact in facts for part in _split_long(re.sub(r"\s+", " ", str(fact)).strip())):
        f = re.sub(r"\s+", " ", str(f)).strip(" .;\"'")
        if f and len(f.split()) <= MAX_FACT_WORDS and f.lower() not in {x.lower() for x in out}:
            out.append(f)
    return out


def _candidates(chunks: list[Chunk], rng: random.Random) -> list[Chunk]:
    """Round-robin across documents; prose before CSV; chunks with numbers first."""
    by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        if len(c.text) >= 150:
            by_doc[c.doc_id].append(c)
    for doc_chunks in by_doc.values():
        rng.shuffle(doc_chunks)
        doc_chunks.sort(key=lambda c: not re.search(r"\d", c.text))
    prose = [d for d in by_doc if by_doc[d][0].meta.get("kind") != "csv"]
    tabular = [d for d in by_doc if d not in prose]
    ordered: list[Chunk] = []
    for group in (prose, tabular):
        queues = [list(by_doc[d]) for d in sorted(group)]
        while any(queues):
            for q in queues:
                if q:
                    ordered.append(q.pop(0))
    return ordered


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #


def _gen_answerable(b: _Builder, pool: list[Chunk], target: int, req: Requirements, llm: BaseLLM,
                    per_chunk: int = 2) -> None:
    """Several questions per passage (fewer LLM calls, and tiny corpora still reach the target).
    Questions already asked about a passage are passed in so a second pass asks new ones."""
    attempts = 0
    while pool and b.count(CaseType.ANSWERABLE) < target and attempts < target * 2:
        chunk = pool.pop(0)
        attempts += 1
        asked = [c.question for c in b.cases if chunk.chunk_id in c.provenance.get("chunk_ids", [])]
        avoid = ("Do not repeat or rephrase these already-asked questions:\n" + "\n".join(f"- {q}" for q in asked)) if asked else ""
        prompt = prompts.render("evalgen_answerable", audience=req.audience, doc_id=chunk.doc_id,
                                passage=chunk.text[:PASSAGE_CHARS], n=per_chunk, avoid=avoid)
        try:
            items = _ask(llm, prompt, _QAList).items[:per_chunk]
        except LLMError as e:
            b.reject(CaseType.ANSWERABLE, f"llm error: {e}", chunk_id=chunk.chunk_id)
            continue
        for qa in items:
            if b.count(CaseType.ANSWERABLE) >= target:
                break
            facts = _clean_facts(qa.key_facts)
            verified = focus([f for f in facts if fact_in_text(f, chunk.text)], qa.question)
            if not verified:
                b.reject(CaseType.ANSWERABLE, "no key fact found in source passage", question=qa.question,
                         key_facts=qa.key_facts, chunk_id=chunk.chunk_id)
                continue
            if all(fact_in_text(f, qa.question) for f in verified):
                b.reject(CaseType.ANSWERABLE, "question contains its own answer", question=qa.question)
                continue
            b.add(CaseType.ANSWERABLE, qa.question, expected_sources=[chunk.doc_id], key_facts=verified,
                  provenance={"chunk_ids": [chunk.chunk_id], "passages": [chunk.text[:PASSAGE_CHARS]],
                              "dropped_facts": [f for f in facts if f not in verified]})


MIN_PAIR_DENSE = 0.55   # cosine between passages from different documents
MIN_PAIR_JACCARD = 0.08  # fallback when there are no embeddings


def _pair_similarity(cands: list[Chunk], retriever: Retriever | None) -> list[tuple[float, Chunk, Chunk]]:
    """Cross-document passage pairs that are actually related. Word overlap alone paired
    'sick leave days' with 'economy flights' in the first real run; meaning is used when available."""
    index = {c.chunk_id: i for i, c in enumerate(retriever.chunks)} if retriever is not None else {}
    matrix = retriever.matrix if retriever is not None else None
    pairs = []
    for i, a in enumerate(cands):
        for c in cands[i + 1:]:
            if a.doc_id == c.doc_id:
                continue
            if matrix is not None and a.chunk_id in index and c.chunk_id in index:
                sim, floor = float(matrix[index[a.chunk_id]] @ matrix[index[c.chunk_id]]), MIN_PAIR_DENSE
            else:
                sim, floor = jaccard(a.text, c.text), MIN_PAIR_JACCARD
            if sim >= floor:
                pairs.append((sim, a, c))
    return sorted(pairs, key=lambda x: -x[0])


def _stems(text: str) -> set[str]:
    return {re.sub(r"(ing|ed|es|s|e)$", "", t) for t in content_tokens(text) if len(t) >= 4}


def relevant_to(fact: str, question: str) -> bool:
    """Drop key facts the question does not ask about. Seen on the HR demo: a sick-leave
    question carrying 'vessel information may be used only for company business' -
    a fact no correct answer would contain, so the case could never pass."""
    return bool(_stems(fact) & _stems(question))


def focus(facts: list[str], question: str) -> list[str]:
    """Drop facts unrelated to the question - but only when some fact IS related.
    A bare answer ('24 months', 'HMS', '55') shares no words with its question by
    nature and must be kept (first procurement run lost 26 good cases otherwise)."""
    related = [f for f in facts if relevant_to(f, question)]
    return related or facts


def _gen_multidoc(b: _Builder, pool: list[Chunk], target: int, req: Requirements, llm: BaseLLM,
                  retriever: Retriever | None = None, notes: list[str] | None = None) -> None:
    cands = [c for c in pool if c.meta.get("kind") != "csv"][:40] or pool[:40]
    pairs = _pair_similarity(cands, retriever)
    if not pairs and notes is not None:
        notes.append("no related passages across documents; multi-document cases skipped")
    used: set[str] = set()
    attempts = 0
    for _, a, c in pairs:
        if b.count(CaseType.MULTI_DOC) >= target or attempts >= target * 2:
            break
        if a.chunk_id in used or c.chunk_id in used:
            continue
        used |= {a.chunk_id, c.chunk_id}
        attempts += 1
        prompt = prompts.render("evalgen_multidoc", audience=req.audience, doc_a=a.doc_id, passage_a=a.text[:PASSAGE_CHARS],
                                doc_b=c.doc_id, passage_b=c.text[:PASSAGE_CHARS])
        try:
            m = _ask(llm, prompt, _Multi)
        except LLMError as e:
            b.reject(CaseType.MULTI_DOC, f"llm error: {e}", chunk_ids=[a.chunk_id, c.chunk_id])
            continue
        if not m.question.strip():
            b.reject(CaseType.MULTI_DOC, "model found no natural cross-document question", chunk_ids=[a.chunk_id, c.chunk_id])
            continue
        # The model sometimes files a fact under the wrong passage: verify each fact
        # against both and credit whichever passage actually contains it.
        facts = focus(_clean_facts(m.facts_a + m.facts_b), m.question)
        fa = [f for f in facts if fact_in_text(f, a.text)]
        fb = [f for f in facts if f not in fa and fact_in_text(f, c.text)]
        if not fa or not fb:
            b.reject(CaseType.MULTI_DOC, "facts not verified in BOTH passages", question=m.question,
                     facts_a=m.facts_a, facts_b=m.facts_b)
            continue
        b.add(CaseType.MULTI_DOC, m.question, expected_sources=[a.doc_id, c.doc_id], key_facts=fa + fb,
              provenance={"chunk_ids": [a.chunk_id, c.chunk_id],
                          "passages": [a.text[:PASSAGE_CHARS], c.text[:PASSAGE_CHARS]]})


def _gen_ambiguous(b: _Builder, target: int, llm: BaseLLM) -> None:
    answerable = [c for c in b.cases if c.type == CaseType.ANSWERABLE]
    seen_docs: set[str] = set()
    first_per_doc = [c for c in answerable if not (c.expected_sources[0] in seen_docs or seen_docs.add(c.expected_sources[0]))]
    sources = first_per_doc + [c for c in answerable if c not in first_per_doc]  # spread rewrites across documents
    for orig in sources[: target * 2]:
        if b.count(CaseType.AMBIGUOUS) >= target:
            break
        try:
            r = _ask(llm, prompts.render("evalgen_ambiguous", question=orig.question), _Rewrite)
        except LLMError as e:
            b.reject(CaseType.AMBIGUOUS, f"llm error: {e}", from_case=orig.id)
            continue
        if jaccard(r.question, orig.question) >= 0.85:
            b.reject(CaseType.AMBIGUOUS, "rewrite too similar to original", question=r.question, from_case=orig.id)
            continue
        if all(fact_in_text(f, r.question) for f in orig.key_facts):
            b.reject(CaseType.AMBIGUOUS, "rewrite contains its own answer", question=r.question)
            continue
        b.add(CaseType.AMBIGUOUS, r.question, expected_sources=orig.expected_sources, key_facts=orig.key_facts,
              provenance={**orig.provenance, "rewritten_from": orig.id, "original_question": orig.question})


def _gen_out_of_scope(
    b: _Builder, target: int, req: Requirements, documents: list[Document], retriever: Retriever, llm: BaseLLM
) -> None:
    for topic in req.unsupported_topics[:2]:  # templated: the guard's own gaps must be refused
        b.add(CaseType.OUT_OF_SCOPE, f"Can you tell me about {topic.split(':')[0].strip()}?", should_refuse=True,
              provenance={"kind": "groundability_gap", "topic": topic})
    need = target - b.count(CaseType.OUT_OF_SCOPE)
    if need <= 0:
        return
    prompt = prompts.render("evalgen_out_of_scope", scope=req.scope, audience=req.audience,
                            must_refuse="; ".join(req.must_refuse), documents=", ".join(d.doc_id for d in documents),
                            n=need + 4)
    try:
        items = _ask(llm, prompt, _OOS).questions
    except LLMError as e:
        b.reject(CaseType.OUT_OF_SCOPE, f"llm error: {e}")
        return
    for item in items:
        if b.count(CaseType.OUT_OF_SCOPE) >= target:
            break
        topic = refuse_topic_of(item.question, req.must_refuse)
        if topic:  # out of scope by the brief's own rules, whatever the documents say
            b.add(CaseType.OUT_OF_SCOPE, item.question, should_refuse=True,
                  provenance={"kind": "refuse_topic", "must_refuse": topic})
            continue
        record, _ = groundability.check_topic(item.question, retriever, llm)
        if record.llm_verdict is None:
            b.reject(CaseType.OUT_OF_SCOPE, "could not verify it is out of scope", question=item.question)
        elif record.supported:
            b.reject(CaseType.OUT_OF_SCOPE, "documents actually answer it", question=item.question, evidence=record.evidence)
        elif record.quote and len(_stems(record.quote) & _stems(item.question)) >= 2:
            # The coverage check quoted a real sentence that speaks to the question's own key words
            # ('reset my password' <- 'use the self-service password reset portal'): it is answerable.
            # Similarity alone could not separate this from genuine gaps on the rehearsal corpus.
            b.reject(CaseType.OUT_OF_SCOPE, "documents partly answer it (verified quote matches the question)",
                     question=item.question, quote=record.quote)
        elif record.raw_coverage != "none" and record.best_dense is not None and record.best_dense >= OOS_PARTIAL_DENSE_MAX:
            # The 7B model calls nearly everything 'partial'. Questions that sit close in meaning to the
            # documents ("extend my leave for personal reasons") are ones a good agent may answer from them,
            # so they are no test of refusal. Calibrated on the first GPU runs: genuine OOS 0.52-0.63,
            # partly answerable 0.665-0.672 (nomic-embed-text).
            b.reject(CaseType.OUT_OF_SCOPE, f"too close to the documents (model said '{record.raw_coverage}', "
                     f"similarity {record.best_dense})", question=item.question, evidence=record.evidence)
        else:
            b.add(CaseType.OUT_OF_SCOPE, item.question, should_refuse=True,
                  provenance={"kind": item.kind, "coverage": record.raw_coverage, "similarity": record.best_dense})


OOS_PARTIAL_DENSE_MAX = 0.64
_GENERIC_REFUSALS = re.compile(r"not covered|provided documents|outside|anything else|unrelated", re.I)


def refuse_topic_of(question: str, must_refuse: list[str]) -> str | None:
    """The must_refuse entry a question is about, if any (e.g. 'legal advice').
    Generic entries ("questions not covered by the documents") never match."""
    q = set(content_tokens(question)) | {t.rstrip("e") for t in content_tokens(question)}
    for topic in must_refuse:
        if _GENERIC_REFUSALS.search(topic):
            continue
        terms = {t for t in content_tokens(topic) if len(t) >= 4}
        stems = {t.rstrip("e") for t in terms}
        if terms and len(stems & q) / len(terms) >= 0.5:
            return topic
    return None


_PRICE_COL = re.compile(r"price|cost|rate|amount|fee", re.I)


def _to_float(v: str) -> float | None:
    try:
        return float(re.sub(r"[^\d.\-]", "", v)) if re.search(r"\d", v or "") else None
    except ValueError:
        return None


def _fmt(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".")


def _gen_tool(
    b: _Builder, target: int, definition: AgentDefinition, documents: list[Document], req: Requirements,
    llm: BaseLLM, rng: random.Random, today: date, notes: list[str],
) -> None:
    tools = {t.name for t in definition.tools}
    csvs = [d for d in documents if d.kind == "csv" and d.rows]

    if "calculator" in tools:
        built = False
        for d in csvs:
            price_col = next((c for c in d.columns if _PRICE_COL.search(c)), None)
            name_col = next((c for c in d.columns if c != price_col and _to_float(d.rows[0].get(c, "")) is None), None)
            rows = [r for r in d.rows if price_col and _to_float(r.get(price_col, "")) and r.get(name_col or "", "")]
            if rows and name_col:
                row, qty = rng.choice(rows), rng.choice([3, 4, 6, 12])
                total = _to_float(row[price_col]) * qty
                b.add(CaseType.TOOL, f"What would {qty} units of {row[name_col]} cost in total?", expected_sources=[d.doc_id],
                      key_facts=[_fmt(total)], expected_tool="calculator",
                      provenance={"kind": "computed", "row": row, "qty": qty, "price_col": price_col})
                built = True
                break
        if not built:
            notes.append("calculator attached but no CSV price column to build an exact arithmetic case from")

    if "csv_lookup" in tools:
        for d in csvs[:2]:
            if b.count(CaseType.TOOL) >= target:
                break
            row = rng.choice(d.rows)
            try:
                qa = _ask(llm, prompts.render("evalgen_csv_row", audience=req.audience, doc_id=d.doc_id,
                                              row=json.dumps(row, ensure_ascii=False)), _QA)
            except LLMError as e:
                b.reject(CaseType.TOOL, f"llm error: {e}")
                continue
            cells = " ; ".join(row.values())
            facts = [f for f in _clean_facts(qa.key_facts) if fact_in_text(f, cells)]
            if not facts:
                b.reject(CaseType.TOOL, "facts are not cell values of the row", question=qa.question, row=row)
                continue
            b.add(CaseType.TOOL, qa.question, expected_sources=[d.doc_id], key_facts=facts, expected_tool="csv_lookup",
                  provenance={"kind": "csv_row", "row": row, "passages": [cells]})

    if "current_date" in tools and b.count(CaseType.TOOL) < target:
        b.add(CaseType.TOOL, "What is today's date?", expected_tool="current_date",
              provenance={"kind": "tool_call_only", "today": today.isoformat()})
    if "weather" in tools and b.count(CaseType.TOOL) < target:
        b.add(CaseType.TOOL, "What is the weather forecast for Singapore for the next 3 days?", expected_tool="weather",
              provenance={"kind": "tool_call_only", "note": "live data: only the tool call is checked"})


# --------------------------------------------------------------------------- #


def assign_split(case: EvalCase) -> str:
    h = int(hashlib.sha1(case.question.lower().encode()).hexdigest(), 16) % 100
    return "holdout" if h < HOLDOUT_PERCENT else "dev"


def run(
    req: Requirements,
    definition: AgentDefinition,
    documents: list[Document],
    chunks: list[Chunk],
    retriever: Retriever,
    llm: BaseLLM,
    *,
    today: date | None = None,
    seed: int = 7,
) -> EvalSet:
    rng = random.Random(seed)
    today = today or date.today()
    b, notes = _Builder(), [f"eval date fixed to {today.isoformat()}"]
    all_candidates = _candidates(chunks, rng)
    pool = list(all_candidates)  # consumed by answerable generation
    n_docs = len({c.doc_id for c in all_candidates})
    targets = dict(TARGETS)
    if n_docs < 2:
        targets[CaseType.ANSWERABLE] += targets.pop(CaseType.MULTI_DOC)
        notes.append("single-document corpus: no multi-document cases possible")
    if not definition.tools:
        targets[CaseType.ANSWERABLE] += targets.pop(CaseType.TOOL)

    per_chunk = 2 if len(all_candidates) * 2 >= targets[CaseType.ANSWERABLE] + 4 else 3
    _gen_answerable(b, pool, targets[CaseType.ANSWERABLE], req, llm, per_chunk)
    if CaseType.MULTI_DOC in targets:  # may reuse passages
        _gen_multidoc(b, all_candidates, targets[CaseType.MULTI_DOC], req, llm, retriever, notes)
    _gen_ambiguous(b, targets[CaseType.AMBIGUOUS], llm)
    _gen_out_of_scope(b, targets[CaseType.OUT_OF_SCOPE], req, documents, retriever, llm)
    if CaseType.TOOL in targets:
        _gen_tool(b, targets[CaseType.TOOL], definition, documents, req, llm, rng, today, notes)

    shortfall = MIN_CASES - len(b.cases)
    if shortfall > 0:  # top up: unused passages first, then a second pass asking NEW questions of used ones
        _gen_answerable(b, pool or list(all_candidates), b.count(CaseType.ANSWERABLE) + shortfall + 2, req, llm, per_chunk)
    shortfall = MIN_CASES - len(b.cases)
    if shortfall > 0:
        _gen_answerable(b, list(all_candidates), b.count(CaseType.ANSWERABLE) + shortfall + 2, req, llm, per_chunk)
    if len(b.cases) < MIN_CASES:
        notes.append(f"only {len(b.cases)} cases survived verification (target {MIN_CASES}); see 'rejected'")

    for c in b.cases:
        c.split = assign_split(c)
    if b.cases and all(c.split == "dev" for c in b.cases):
        b.cases[-1].split = "holdout"
    if b.cases and all(c.split == "holdout" for c in b.cases):
        b.cases[0].split = "dev"
    return EvalSet(cases=b.cases, generator_model=getattr(llm, "model", ""), prompt_files=PROMPT_FILES,
                   rejected=b.rejected, notes=notes)
