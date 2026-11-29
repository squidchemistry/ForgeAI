"""Every artifact the factory reads or writes is one of these models.

Keeping them strict is the first line of defence against a small model
producing plausible-looking garbage: anything that fails validation is
retried with the error message, never silently accepted.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- #
# Stage 1-2: requirements
# --------------------------------------------------------------------------- #


class ClarifyingQA(BaseModel):
    question: str
    answer: str
    assumed: bool = Field(False, description="True if answered by --auto, not a human")


class TopicSupport(BaseModel):
    topic: str
    supported: bool | None = None
    best_dense: float | None = None
    best_coverage: float | None = None
    llm_verdict: bool | None = None
    raw_coverage: str | None = None  # what the model said ('full'/'partial'/'none') before any overrides
    quote: str = ""  # the model's supporting quote, only if verified to be in the passages
    evidence: list[str] = Field(default_factory=list, description="chunk ids")
    note: str = ""


class Requirements(BaseModel):
    agent_name: str
    brief: str
    scope: str
    audience: str
    tone: str
    must_answer: list[str]
    must_refuse: list[str]
    clarifications: list[ClarifyingQA] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    groundability: list[TopicSupport] = Field(default_factory=list)
    unsupported_topics: list[str] = Field(default_factory=list)
    approved: bool = False


# --------------------------------------------------------------------------- #
# Stage 3: agent definition (the shipped product)
# --------------------------------------------------------------------------- #


class ChunkingConfig(BaseModel):
    chunk_size: int = Field(800, ge=200, le=4000, description="characters")
    chunk_overlap: int = Field(120, ge=0, le=1000)


class RetrievalConfig(BaseModel):
    top_k: int = Field(5, ge=1, le=20)
    bm25_weight: float = Field(0.5, ge=0.0, le=1.0, description="0=dense only, 1=BM25 only")
    min_score: float = Field(0.0, ge=0.0, le=1.0, description="drop hits below this hybrid score")
    query_rewrite: bool = False


class ToolBinding(BaseModel):
    name: str
    reason: str
    brief_evidence: str = Field("", description="quote from brief/requirements justifying the tool")
    config: dict[str, Any] = Field(default_factory=dict)


class OutputContract(BaseModel):
    format: Literal["json"] = "json"
    require_citations: bool = True
    max_answer_words: int = Field(200, ge=20, le=1000)
    refusal_message: str = "I can't help with that from the documents I have."


class AgentDefinition(BaseModel):
    schema_version: str = "1"
    name: str
    description: str = ""
    system_prompt: str
    docs_dir: str = Field(..., description="relative to the definition file")
    chunking: ChunkingConfig = ChunkingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    tools: list[ToolBinding] = Field(default_factory=list)
    output_contract: OutputContract = OutputContract()
    temperature: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Runtime output (the output contract, as the model must emit it)
# --------------------------------------------------------------------------- #


class Citation(BaseModel):
    doc_id: str
    quote: str = ""


class AgentResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: str = ""


class AgentStep(BaseModel):
    """One model turn when tools are attached: either call a tool or answer."""

    action: Literal["tool", "answer"]
    tool: str | None = None
    args: dict[str, Any] | None = None
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: str = ""


class RetrievedRef(BaseModel):
    chunk_id: str
    doc_id: str
    score: float


class ToolCall(BaseModel):
    tool: str
    args: dict[str, Any]
    result: str
    error: bool = False


class RunTrace(BaseModel):
    question: str
    response: AgentResponse
    retrieved: list[RetrievedRef] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    contract_violations: list[str] = Field(default_factory=list)
    latency_s: float = 0.0
    error: str | None = None


# --------------------------------------------------------------------------- #
# Stage 4: evals
# --------------------------------------------------------------------------- #


class CaseType(str, Enum):
    ANSWERABLE = "answerable"
    OUT_OF_SCOPE = "out_of_scope"
    AMBIGUOUS = "ambiguous"
    MULTI_DOC = "multi_doc"
    TOOL = "tool"


class EvalCase(BaseModel):
    id: str
    type: CaseType
    question: str
    expected_sources: list[str] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)
    should_refuse: bool = False
    expected_tool: str | None = None
    split: Literal["dev", "holdout"] = "dev"
    provenance: dict[str, Any] = Field(default_factory=dict)


class EvalSet(BaseModel):
    cases: list[EvalCase]
    generator_model: str = ""
    prompt_files: list[str] = Field(default_factory=list)
    rejected: list[dict[str, Any]] = Field(default_factory=list, description="generated but failed verification")
    notes: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Stage 5-7: judging, optimisation, reporting
# --------------------------------------------------------------------------- #


class FailureCategory(str, Enum):
    RETRIEVAL_MISS = "retrieval_miss"
    PROMPT_DEFECT = "prompt_defect"
    HALLUCINATION = "hallucination"
    WRONG_REFUSAL = "wrong_refusal"


class CaseResult(BaseModel):
    case_id: str
    passed: bool
    grounded: bool | None = None
    facts_found: list[bool] = Field(default_factory=list)
    refusal_correct: bool | None = None
    citation_correct: bool | None = None
    source_retrieved: bool | None = None
    tool_correct: bool | None = None
    judge_notes: str = ""
    failure_category: FailureCategory | None = None
    trace: RunTrace | None = None


class Scorecard(BaseModel):
    iteration: int
    version: str = "v0"
    accepted: bool | None = None
    n: int
    passed: int
    pass_rate: float
    dev_pass_rate: float
    holdout_pass_rate: float
    by_type: dict[str, float] = Field(default_factory=dict)
    failures_by_category: dict[str, int] = Field(default_factory=dict)


class PatchOp(BaseModel):
    """RFC 6902-style op against the agent definition JSON."""

    op: Literal["replace", "add", "remove"]
    path: str
    value: Any = None


class ChangeLogEntry(BaseModel):
    iteration: int
    version: str
    category: FailureCategory
    patch: list[PatchOp]
    rationale: str
    targeted_cases: list[str]
    score_before: float = Field(..., description="dev pass rate before")
    score_after: float | None = None
    holdout_before: float | None = None
    holdout_after: float | None = None
    fixed: list[str] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
    accepted: bool | None = None
    decision: str = ""
    tokens: int | None = Field(None, description="model tokens this iteration cost (cache hits excluded)")
    minutes: float | None = Field(None, description="wall-clock minutes this iteration took")
