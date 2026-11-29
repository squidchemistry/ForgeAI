"""Requirement 1 - intake interviewer.

1. The factory LLM proposes <= 5 clarifying questions given brief + corpus
   profile, each with a conservative ``default_answer``.
2. Answers come from (per question, first that yields something):
     answer_fn(question, index)   interactive CLI or --answers YAML
     default_answer               when answer_fn is None (--auto) or returns
                                  nothing; logged as ``assumed=True`` and
                                  copied into ``Requirements.assumptions``
3. The LLM drafts the requirements; deterministic post-checks then clean the
   topic lists (dedupe, length caps, conflict resolution, generic refusal).
"""

from __future__ import annotations

import json
import re
from typing import Callable

from pydantic import BaseModel, Field

from .. import prompts
from ..docs import Document, corpus_digest
from ..llm import BaseLLM, LLMError
from ..schemas import ClarifyingQA, Requirements

MAX_QUESTIONS = 5
MAX_TOPICS = 12
GENERIC_REFUSAL = "questions not covered by the provided documents"

AnswerFn = Callable[[str, int], "str | None"]  # (question, index) -> answer, or None to use the default


class ProposedQuestion(BaseModel):
    question: str
    why: str = ""
    default_answer: str


class ProposedQuestions(BaseModel):
    questions: list[ProposedQuestion] = Field(default_factory=list)


class RequirementsDraft(BaseModel):
    agent_name: str
    scope: str
    audience: str
    tone: str
    must_answer: list[str]
    must_refuse: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #


def ask_questions(brief: str, documents: list[Document], llm: BaseLLM) -> list[ProposedQuestion]:
    prompt = prompts.render("intake_questions", max_questions=MAX_QUESTIONS, brief=brief, corpus=corpus_digest(documents))
    try:
        proposed = llm.complete_json([{"role": "user", "content": prompt}], ProposedQuestions)
    except LLMError as e:
        print(f"[warn] intake: question generation failed, continuing without questions: {e}")
        return []
    out, seen = [], set()
    for q in proposed.questions:
        key = _norm(q.question)
        if key and key not in seen:
            seen.add(key)
            out.append(q)
    return out[:MAX_QUESTIONS]  # hard cap, whatever the model returned


def collect_answers(questions: list[ProposedQuestion], answer_fn: AnswerFn | None) -> list[ClarifyingQA]:
    qa = []
    for i, q in enumerate(questions):
        answer = None
        if answer_fn is not None:
            try:
                answer = answer_fn(q.question, i)
            except (EOFError, KeyboardInterrupt):
                answer = None
        answer = (answer or "").strip()
        if answer:
            qa.append(ClarifyingQA(question=q.question, answer=answer, assumed=False))
        else:
            qa.append(ClarifyingQA(question=q.question, answer=q.default_answer.strip(), assumed=True))
    return qa


def write_requirements(brief: str, qa: list[ClarifyingQA], documents: list[Document], llm: BaseLLM) -> Requirements:
    qa_text = "\n".join(f"- {x.question} -> {x.answer}" + (" (assumed)" if x.assumed else "") for x in qa) or "(none)"
    prompt = prompts.render("intake_requirements", brief=brief, qa=qa_text, corpus=corpus_digest(documents))
    draft = llm.complete_json([{"role": "user", "content": prompt}], RequirementsDraft)
    return finalize(brief, draft, qa)


def _stems(text: str) -> set[str]:
    return {re.sub(r"(ing|ed|es|s|e)$", "", w) for w in re.findall(r"[a-z]{3,}", text.lower())}


def _as_action_if_conflicting(refuse: str, must_answer: list[str], assumptions: list[str]) -> str:
    """'never reveal anyone's password' tends to come back as refuse topic 'passwords' while
    'password policy' is a must-answer topic, so the agent would refuse legitimate questions
    (seen in the unseen-brief rehearsal). Turn such an entry into the action it really bans."""
    terms = _stems(refuse)
    clash = next((a for a in must_answer if terms and terms <= _stems(a)), None)
    if not clash:
        return refuse
    action = f"requests to share, reveal or collect anyone's {refuse}"
    assumptions.append(f"Refuse topic '{refuse}' overlaps answer topic '{clash}'; narrowed to '{action}'.")
    return action


_LIST_STOP = {"and", "or", "the", "a", "an", "of", "for", "from", "to", "in", "on", "our", "their", "with", "about"}
_NOT_A_TOPIC = re.compile(
    r"^(it|they|we|you|i|should|must|always|never|be|keep|tell|give|say|explain|work|find|make|use|answer|"
    r"help|provide|do|don't|not|please|also|so|but|then|given|build|need|want)\b")
_LEAD_IN = re.compile(r".*\b(?:about|regarding|covering|including|such as|like|on)\s+")


def brief_topics(brief: str) -> list[str]:
    """Topics the brief itself enumerates ('... - leave, travel and expense claims, health
    insurance cover, and the code of conduct'). Deterministic on purpose: on a real HR
    build the model listed the documents' section headings instead and lost 'health
    insurance cover' - the one topic the documents cannot answer - so the guard never
    checked it. Only comma lists count; items must be short noun phrases."""
    from ..textmatch import sentences

    out: list[str] = []
    for sent in sentences(brief):
        body = re.split(r"\s+-\s+|:\s+", sent, maxsplit=1)[-1]
        items = [x for x in re.split(r",\s*|\(|\)|\s+including\s+", body) if x.strip()]
        if len(items) < 3 and not re.search(r",\s*(and|or)\s", body):
            continue
        for i, item in enumerate(items):
            t = re.sub(r"^(and|or)\s+", "", item.strip(" .;").lower())
            if i == 0 and len(t.split()) > 4:
                t = _LEAD_IN.sub("", t) if _LEAD_IN.match(t) else t
            t = re.sub(r"^(the|our|their)\s+", "", t)
            content = [w for w in re.findall(r"[a-z][a-z-]*", t) if w not in _LIST_STOP]
            if not content or len(content) > 4 or _NOT_A_TOPIC.match(t) or re.search(r"\b(never|not|no|don't)\b", t):
                continue
            if t not in out:
                out.append(t)
    return out


def _covered(topic: str, topics: list[str]) -> bool:
    """At least half of the brief topic's words appear among the requirement topics."""
    want = {s for s in _stems(topic) if s not in _LIST_STOP}
    have = set().union(*(_stems(t) for t in topics)) if topics else set()
    return bool(want) and len(want & have) * 2 >= len(want)


def ensure_brief_topics(brief: str, must_answer: list[str], must_refuse: list[str], assumptions: list[str]) -> list[str]:
    """Put every topic the brief lists into must_answer (so the groundability guard checks
    it), and order brief-related topics first so the topic cap never cuts them."""
    listed = brief_topics(brief)
    missing = [t for t in listed if not _covered(t, must_answer + must_refuse)]
    for t in missing:
        assumptions.append(f"The brief lists '{t}' but intake did not; added as a must-answer topic so the "
                           "groundability guard checks it.")
    brief_stems = set().union(*(_stems(t) for t in listed)) if listed else set()
    related = [t for t in must_answer if _stems(t) & brief_stems]
    return missing + related + [t for t in must_answer if t not in related]


def finalize(brief: str, draft: RequirementsDraft, qa: list[ClarifyingQA]) -> Requirements:
    """Deterministic clean-up; never trust the draft's lists as-is."""
    assumptions = [f"Assumed answer to '{x.question}': {x.answer}" for x in qa if x.assumed]

    must_refuse = _clean_topics(draft.must_refuse)
    refuse_keys = {_norm(t) for t in must_refuse}
    must_answer = []
    for t in _clean_topics(draft.must_answer):
        if _norm(t) in refuse_keys:  # listed in both -> fail closed
            assumptions.append(f"Topic '{t}' was listed as both answer and refuse; kept as refuse.")
        else:
            must_answer.append(t)
    must_refuse = [_as_action_if_conflicting(t, must_answer, assumptions) for t in must_refuse]
    must_answer = ensure_brief_topics(brief, must_answer, must_refuse, assumptions)
    if GENERIC_REFUSAL not in refuse_keys:
        must_refuse.append(GENERIC_REFUSAL)
    if not must_answer:
        must_answer = [_shorten(brief)]
        assumptions.append("Intake produced no must-answer topics; using the brief itself as the single topic.")

    return Requirements(
        agent_name=_slug(draft.agent_name) or "generated-assistant",
        brief=brief,
        scope=draft.scope.strip(),
        audience=draft.audience.strip(),
        tone=draft.tone.strip(),
        must_answer=must_answer[:MAX_TOPICS],
        must_refuse=must_refuse[:MAX_TOPICS],
        clarifications=qa,
        assumptions=assumptions,
    )


def run(brief: str, documents: list[Document], llm: BaseLLM, answer_fn: AnswerFn | None) -> Requirements:
    questions = ask_questions(brief, documents, llm)
    qa = collect_answers(questions, answer_fn)
    return write_requirements(brief, qa, documents, llm)


# --------------------------------------------------------------------------- #


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", text.lower())).strip()


def _clean_topics(topics: list[str]) -> list[str]:
    out, seen = [], set()
    for t in topics:
        t = re.sub(r"\s+", " ", str(t)).strip(" .;-*\"'")
        if not t or len(t) > 120:
            continue
        key = _norm(t)
        if key and key not in seen:
            seen.add(key)
            out.append(t)
    return out


def _slug(name: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", name.lower())).strip("-")[:60]


def _shorten(text: str, n: int = 100) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0]


def questions_to_json(questions: list[ProposedQuestion]) -> str:
    return json.dumps([q.model_dump() for q in questions], indent=2)
