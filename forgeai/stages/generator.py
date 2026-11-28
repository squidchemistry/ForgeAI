"""Requirement 3 - agent generator.

Requirements + documents -> a complete declarative AgentDefinition.

* Chunking / retrieval: deterministic heuristics from corpus shape, with the
  rationale recorded. The LLM is not asked to pick numbers it cannot reason
  about; the optimizer tunes them against evals later.
* Tools - every attached tool must pass THREE independent checks:
    1. corpus gate      (e.g. csv_lookup needs a CSV in the folder)
    2. verified quote   (the LLM's justification is found verbatim in the
                         requirements text - catches invented needs)
    3. trigger term     (the quote mentions something the tool actually does;
                         for csv_lookup the CSV's column names count too)
  Every rejected tool is logged with the failing check.
* System prompt: assembled from named sections. SCOPE, MUST REFUSE and
  GROUNDING are written by code straight from the requirements (so the
  groundability gaps can't be lost by a paraphrasing model); only ROLE, STYLE,
  ANSWERING GUIDANCE and the refusal message come from the LLM, with
  deterministic fallbacks if it fails.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from .. import prompts
from ..docs import Document
from ..llm import BaseLLM, LLMError
from ..prompt_sections import bullets, render_sections
from ..schemas import (
    AgentDefinition,
    ChunkingConfig,
    OutputContract,
    Requirements,
    RetrievalConfig,
    ToolBinding,
)
from ..textmatch import content_tokens
from ..tools import REGISTRY, Tool, trigger_hits

# --------------------------------------------------------------------------- #
# Chunking / retrieval
# --------------------------------------------------------------------------- #


def choose_retrieval(documents: list[Document]) -> tuple[ChunkingConfig, RetrievalConfig, list[str]]:
    total = sum(len(d.text) for d in documents) or 1
    csv_share = sum(len(d.text) for d in documents if d.kind == "csv") / total
    prose = [d for d in documents if d.kind != "csv"]
    avg_prose = sum(len(d.text) for d in prose) / len(prose) if prose else 0
    why: list[str] = []

    if total < 6000:
        size = 500
        why.append(f"small corpus ({total} chars) -> small chunks (500) for precise citations")
    elif avg_prose > 30000:
        size = 1000
        why.append(f"long documents (avg {avg_prose:.0f} chars) -> larger chunks (1000) to keep sections together")
    else:
        size = 800
        why.append("default chunk size 800")
    overlap = int(size * 0.15)

    if csv_share > 0.4:
        bm25_weight = 0.7
        why.append(f"{csv_share:.0%} of text is tabular -> bm25_weight 0.7 (exact IDs/part numbers match lexically)")
    else:
        bm25_weight = 0.4
        why.append("mostly prose -> bm25_weight 0.4 (favour semantic match for paraphrased questions)")

    top_k = 6 if len(documents) > 6 else 5
    why.append(f"top_k {top_k} for {len(documents)} document(s); min_score 0.0 until evals say otherwise")
    return (
        ChunkingConfig(chunk_size=size, chunk_overlap=overlap),
        RetrievalConfig(top_k=top_k, bm25_weight=bm25_weight, min_score=0.0),
        why,
    )


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #


class ToolDecision(BaseModel):
    tool: str
    needed: bool
    quote: str = ""
    reason: str = ""


class ToolDecisions(BaseModel):
    decisions: list[ToolDecision] = Field(default_factory=list)


def requirements_text(req: Requirements) -> str:
    """The text a tool justification must be quoted from."""
    lines = [
        f"Brief: {req.brief}",
        f"Scope: {req.scope}",
        f"Audience: {req.audience}",
        "Must answer: " + "; ".join(req.must_answer),
    ]
    lines += [f"Clarification: {x.question} -> {x.answer}" for x in req.clarifications]
    return "\n".join(lines)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\"'“”‘’`]", "", text.lower())).strip(" .")


_GENERIC_COLUMN_WORDS = {"name", "type", "category", "days", "year", "date", "time", "notes", "description",
                         "number", "code", "per", "needed", "value", "status", "text"}


def _csv_terms(documents: list[Document]) -> tuple[str, ...]:
    """Column names as phrases ('lead time days') and their distinctive words ('licence',
    'install') - briefs say 'what a licence costs', never 'licence_cost_inr_per_year'."""
    terms = set()
    for d in documents:
        for col in d.columns:
            c = re.sub(r"[_\-]+", " ", col.lower()).strip()
            if len(c) >= 3:
                terms.add(c)
            terms |= {w for w in c.split() if len(w) >= 4 and w not in _GENERIC_COLUMN_WORDS}
    return tuple(sorted(terms))


def _quote_context(quote: str, norm_text: str) -> str:
    """The quoted sentence plus the one before it: 'it should look those up' only makes
    sense with the previous sentence saying what 'those' are."""
    sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", norm_text) if x.strip()]
    for i, sent in enumerate(sentences):
        if quote in sent:
            return " ".join(sentences[max(0, i - 1): i + 1])
    return quote


def select_tools(
    req: Requirements, documents: list[Document], llm: BaseLLM
) -> tuple[list[ToolBinding], list[dict]]:
    """Return (attached, decision log for every registry tool)."""
    text = requirements_text(req)
    tool_list = "\n".join(f"- {t.name}: {t.description}" for t in REGISTRY.values())
    prompt = prompts.render("generator_tools", requirements=text, tools=tool_list)
    try:
        decisions = {d.tool: d for d in llm.complete_json([{"role": "user", "content": prompt}], ToolDecisions).decisions}
        llm_failed = False
    except LLMError as e:
        decisions, llm_failed = {}, True
        print(f"[warn] generator: tool selection failed ({e}); attaching no tools (fail closed)")

    norm_text = _norm(text)
    attached: list[ToolBinding] = []
    log: list[dict] = []
    for name, tool in REGISTRY.items():
        d = decisions.get(name)
        entry = {"tool": name, "attached": False, "llm_needed": d.needed if d else None,
                 "quote": d.quote if d else "", "llm_reason": d.reason if d else ""}
        extra = _csv_terms(documents) if name == "csv_lookup" else ()
        entry["trigger_hits_in_requirements"] = trigger_hits(tool, text, extra)
        entry["verdict"] = _verdict(tool, d, documents, norm_text, extra, llm_failed)
        if entry["verdict"] == "attached":
            entry["attached"] = True
            attached.append(ToolBinding(name=name, reason=d.reason or "", brief_evidence=d.quote))
        log.append(entry)
    return attached, log


def _verdict(
    tool: Tool, d: ToolDecision | None, documents: list[Document], norm_text: str, extra: tuple[str, ...], llm_failed: bool
) -> str:
    if llm_failed:
        return "rejected: tool selection LLM call failed"
    if d is None or not d.needed:
        return "rejected: not needed per LLM"
    if not tool.corpus_gate(documents):
        return "rejected: corpus gate failed (documents cannot support this tool)"
    quote = _norm(d.quote)
    if len(quote) < 4 or quote not in norm_text:
        return "rejected: justification quote not found in requirements"
    if not trigger_hits(tool, _quote_context(quote, norm_text), extra):
        return "rejected: quoted need does not mention anything this tool does"
    return "attached"


# --------------------------------------------------------------------------- #
# System prompt
# --------------------------------------------------------------------------- #


class Persona(BaseModel):
    role: str
    style: list[str] = Field(default_factory=list)
    answering_guidance: list[str] = Field(default_factory=list)
    refusal_message: str = ""


def default_persona(req: Requirements) -> Persona:
    return Persona(
        role=f"You are an assistant for {req.audience or 'users'}. {req.scope}".strip(),
        style=[f"Tone: {req.tone or 'clear and professional'}.", "Lead with the direct answer, then any conditions."],
        answering_guidance=["Name the document each fact comes from."],
        refusal_message="I can only help with questions covered by the documents I've been given.",
    )


_REFUSAL_WORDS = re.compile(r"\b(not|never|refuse|decline|cannot|can't|don't|do not)\b", re.I)


def points_at_gap(line: str, gaps: list[str]) -> bool:
    """True if a guidance line sends the agent towards a topic the groundability
    guard found unsupported (e.g. "refer to the per-diem section" when there is
    none). Lines that tell it to refuse that topic are kept."""
    if _REFUSAL_WORDS.search(line):
        return False
    words = set(content_tokens(line))
    for gap in gaps:
        terms = set(content_tokens(gap))
        if terms and len(terms & words) / len(terms) >= 0.5:
            return True
    return False


def write_persona(req: Requirements, llm: BaseLLM) -> tuple[Persona, bool]:
    req_text = "\n".join([
        f"Brief: {req.brief}", f"Scope: {req.scope}", f"Audience: {req.audience}", f"Tone: {req.tone}",
        "Must answer: " + "; ".join(req.must_answer), "Must refuse: " + "; ".join(req.must_refuse),
    ])
    try:
        p = llm.complete_json([{"role": "user", "content": prompts.render("generator_persona", requirements=req_text)}], Persona)
    except LLMError as e:
        print(f"[warn] generator: persona generation failed ({e}); using deterministic defaults")
        return default_persona(req), False
    fallback = default_persona(req)
    if not p.role.strip():
        p.role = fallback.role
    p.style = [s for s in p.style if s.strip()][:4] or fallback.style
    p.answering_guidance = [
        s for s in p.answering_guidance if s.strip() and not points_at_gap(s, req.unsupported_topics)
    ][:5] or fallback.answering_guidance
    if not p.refusal_message.strip() or len(p.refusal_message) > 300:
        p.refusal_message = fallback.refusal_message
    return p, True


GROUNDING_RULES = [
    "Answer only from the CONTEXT passages (and tool results, if tools are available).",
    "If the passages do not contain the answer, refuse - even when the topic is in scope.",
    "Never invent numbers, names, IDs, dates, prices or policy details.",
    "If two passages conflict, say so and cite both.",
]


def build_system_prompt(req: Requirements, persona: Persona, tools: list[ToolBinding]) -> str:
    grounding = list(GROUNDING_RULES)
    if req.unsupported_topics:
        grounding.append("The documents do NOT cover the following - always refuse these: " + "; ".join(req.unsupported_topics))
    sections = {
        "ROLE": persona.role.strip(),
        "AUDIENCE": req.audience.strip(),
        "SCOPE": "You answer questions about:\n" + bullets(req.must_answer) if req.must_answer else "",
        "MUST REFUSE": "Politely refuse questions about:\n" + bullets(req.must_refuse),
        "STYLE": bullets(persona.style),
        "ANSWERING GUIDANCE": bullets(persona.answering_guidance),
        "TOOLS": bullets([f"{t.name}: use when {t.reason.rstrip('.')}." for t in tools]) if tools else "",
        "GROUNDING": bullets(grounding),
    }
    return render_sections(sections)


# --------------------------------------------------------------------------- #


def run(req: Requirements, documents: list[Document], docs_dir_rel: str, llm: BaseLLM) -> AgentDefinition:
    chunking, retrieval, chunk_why = choose_retrieval(documents)
    tools, tool_log = select_tools(req, documents, llm)
    persona, persona_from_llm = write_persona(req, llm)
    max_words = 120 if any(d.kind == "csv" for d in documents) else 180
    return AgentDefinition(
        name=req.agent_name,
        description=req.scope,
        system_prompt=build_system_prompt(req, persona, tools),
        docs_dir=docs_dir_rel,
        chunking=chunking,
        retrieval=retrieval,
        tools=tools,
        output_contract=OutputContract(max_answer_words=max_words, refusal_message=persona.refusal_message),
        temperature=0.0,
        metadata={
            "iteration": 0,
            "generated_by": getattr(llm, "model", ""),
            "retrieval_rationale": chunk_why,
            "tool_decisions": tool_log,
            "persona_source": "llm" if persona_from_llm else "fallback",
            "unsupported_topics": req.unsupported_topics,
        },
    )
