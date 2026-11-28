"""Generic agent runtime: loads ANY AgentDefinition and answers questions.

The eval harness calls exactly this code path, so what is evaluated is what
ships. Contract enforcement happens here, deterministically, after the model
responds (bad citations are dropped and logged as violations).
"""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from . import prompts
from .docs import Document, chunk_documents, load_documents
from .llm import BaseLLM, Embedder, LLMError
from .retrieval import Hit, Retriever
from .schemas import AgentDefinition, AgentResponse, AgentStep, Citation, RetrievedRef, RunTrace, ToolCall
from .tools import ToolContext, ToolError, get_tool

MAX_TOOL_CALLS = 3


class _Query(BaseModel):
    query: str


def load_definition(path: str | Path) -> tuple[AgentDefinition, Path]:
    path = Path(path)
    definition = AgentDefinition.model_validate_json(path.read_text(encoding="utf-8"))
    return definition, (path.parent / definition.docs_dir).resolve()


class Agent:
    def __init__(
        self,
        definition: AgentDefinition,
        docs_dir: Path,
        llm: BaseLLM,
        embedder: Embedder | None = None,
        *,
        documents: list[Document] | None = None,
        today: date | None = None,
    ):
        self.d = definition
        self.llm = llm
        self.documents = documents if documents is not None else load_documents(docs_dir)
        self.chunks = chunk_documents(self.documents, definition.chunking.chunk_size, definition.chunking.chunk_overlap)
        self.retriever = Retriever(self.chunks, embedder, definition.retrieval.bm25_weight)
        self.tools = {t.name: get_tool(t.name) for t in definition.tools}
        self.tool_ctx = ToolContext(documents=self.documents, today=today)
        self.system = self._system_prompt()

    # ------------------------------------------------------------------ #

    def _system_prompt(self) -> str:
        c = self.d.output_contract
        parts = [
            self.d.system_prompt.strip(),
            prompts.render(
                "runtime_contract",
                tool_clause=" and tool results" if self.tools else "",
                refusal_message=c.refusal_message,
                max_words=c.max_answer_words,
            ),
        ]
        if self.tools:
            specs = "\n".join(json.dumps(t.spec()) for t in self.tools.values())
            parts.append(prompts.render("runtime_tools", max_calls=MAX_TOOL_CALLS, tool_specs=specs))
        return "\n\n".join(parts)

    @staticmethod
    def _context_block(hits: list[Hit]) -> str:
        if not hits:
            return "CONTEXT:\n(no relevant passages found)"
        return "CONTEXT:\n" + "\n\n".join(f"({i}) [{h.chunk.doc_id}]\n{h.chunk.text}" for i, h in enumerate(hits, 1))

    def retrieve(self, question: str) -> list[Hit]:
        r = self.d.retrieval
        hits = self.retriever.search(question, r.top_k, r.min_score)
        if not r.query_rewrite:
            return hits
        try:
            query = self.llm.complete_json(
                [{"role": "user", "content": prompts.render("runtime_query_rewrite", question=question)}], _Query
            ).query
        except LLMError:
            return hits
        best: dict[str, Hit] = {h.chunk.chunk_id: h for h in hits}
        for h in self.retriever.search(query, r.top_k, r.min_score):
            if h.chunk.chunk_id not in best or h.score > best[h.chunk.chunk_id].score:
                best[h.chunk.chunk_id] = h
        return sorted(best.values(), key=lambda h: -h.score)[: r.top_k]

    # ------------------------------------------------------------------ #

    def answer(self, question: str) -> RunTrace:
        t0 = time.perf_counter()
        hits = self.retrieve(question)
        retrieved = [RetrievedRef(chunk_id=h.chunk.chunk_id, doc_id=h.chunk.doc_id, score=round(h.score, 4)) for h in hits]
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": f"{self._context_block(hits)}\n\nQUESTION: {question}"},
        ]
        calls: list[ToolCall] = []
        try:
            response = self._run_tools(messages, calls) if self.tools else self.llm.complete_json(
                messages, AgentResponse, temperature=self.d.temperature
            )
            error = None
        except LLMError as e:
            response = AgentResponse(answer="", refused=True, refusal_reason="runtime error")
            error = str(e)
        response, violations = self._enforce_contract(response, hits, calls)
        return RunTrace(
            question=question,
            response=response,
            retrieved=retrieved,
            tool_calls=calls,
            contract_violations=violations,
            latency_s=round(time.perf_counter() - t0, 3),
            error=error,
        )

    def _run_tools(self, messages: list[dict[str, str]], calls: list[ToolCall]) -> AgentResponse:
        msgs = list(messages)
        for _ in range(MAX_TOOL_CALLS + 1):
            step = self.llm.complete_json(msgs, AgentStep, temperature=self.d.temperature)
            if step.action == "answer" or len(calls) >= MAX_TOOL_CALLS:
                return AgentResponse(
                    answer=step.answer, citations=step.citations, refused=step.refused, refusal_reason=step.refusal_reason
                )
            name, args = step.tool or "", step.args or {}
            if name not in self.tools:
                result, err = f"Tool {name!r} is not available. Available: {sorted(self.tools)}", True
            else:
                try:
                    result, err = self.tools[name].run(args, self.tool_ctx), False
                except (ToolError, ValueError, TypeError) as e:
                    result, err = f"Tool error: {e}", True
            calls.append(ToolCall(tool=name, args=args, result=result[:4000], error=err))
            msgs += [
                {"role": "assistant", "content": step.model_dump_json()},
                {"role": "user", "content": f"TOOL RESULT ({name}):\n{result[:4000]}\n\nContinue."},
            ]
        raise LLMError("tool loop did not terminate")

    def _enforce_contract(
        self, r: AgentResponse, hits: list[Hit], calls: list[ToolCall]
    ) -> tuple[AgentResponse, list[str]]:
        c = self.d.output_contract
        violations: list[str] = []
        allowed = {h.chunk.doc_id for h in hits} | {f"tool:{tc.tool}" for tc in calls if not tc.error}
        kept: list[Citation] = []
        for cit in r.citations:
            doc_id = resolve_citation(cit.doc_id, allowed, hits)
            if doc_id is None:
                violations.append(f"dropped citation to non-retrieved source {cit.doc_id!r}")
            elif doc_id not in {k.doc_id for k in kept}:
                kept.append(Citation(doc_id=doc_id, quote=cit.quote))
        r.citations = kept
        if r.refused:
            if not r.answer.strip():
                r.answer = c.refusal_message
        else:
            if c.require_citations and not kept:
                violations.append("answer has no valid citation")
            if len(r.answer.split()) > c.max_answer_words * 1.5:
                violations.append("answer exceeds length limit")
        return r, violations


def resolve_citation(raw: str, allowed: set[str], hits: list[Hit]) -> str | None:
    """Map what the model wrote to a retrieved doc_id. Models copy the context's
    labels ("[leave_policy.md]", "(2)"), change case or add a folder; none of
    that makes the citation wrong. Anything not retrieved is still rejected."""
    s = raw.strip().strip("[]()\"'` ").strip()
    if s in allowed:
        return s
    if s.isdigit() and 1 <= int(s) <= len(hits):
        return hits[int(s) - 1].chunk.doc_id
    s = s.replace("\\", "/").rsplit("/", 1)[-1].lower()
    s = s.split("#", 1)[0]  # a chunk id was cited
    matches = {a for a in allowed if a.lower() == s or a.lower().rsplit(".", 1)[0] == s}
    return matches.pop() if len(matches) == 1 else None


def build_agent(definition_path: str | Path, llm: BaseLLM, embedder: Embedder | None = None, **kw) -> Agent:
    definition, docs_dir = load_definition(definition_path)
    return Agent(definition, docs_dir, llm, embedder, **kw)
