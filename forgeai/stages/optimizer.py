"""Requirement 6 - critic-optimizer loop (max 3 iterations).

Iteration = one targeted patch, evaluated, then kept or reverted:
  1. classify every failing DEV case (deterministic decision tree below)
  2. take the largest failure category, pick its next untried patch from a
     fixed menu (cheap config changes first, LLM-written section rewrite last)
  3. apply it as JSON-patch ops to a copy of the definition - never a full
     regeneration
  4. re-run the eval set; accept iff the dev pass count rises and
     regressions stay below half the fixes; otherwise revert
  5. log everything: ops, rationale, targeted cases, fixed, regressed,
     dev + holdout before/after, decision

Distrust built in:
  * the optimizer only sees DEV failures; holdout is measured, never used
  * LLM-rewritten prompt sections are rejected if they quote or closely
    paraphrase any eval question (teaching to the test)
  * stops early when all dev cases pass or no untried patch remains
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel

from .. import prompts
from ..llm import BaseLLM, LLMError
from ..prompt_sections import parse_sections, render_sections
from ..schemas import (
    AgentDefinition, CaseResult, CaseType, ChangeLogEntry, EvalCase, FailureCategory, PatchOp, Scorecard,
)
from ..textmatch import jaccard
from .judge import scorecard

MAX_ITERATIONS = 3
MAX_TOP_K = 12
OVERFIT_JACCARD = 0.6

CATEGORY_HELP = {
    FailureCategory.RETRIEVAL_MISS: "the passage with the answer was not retrieved",
    FailureCategory.HALLUCINATION: "the assistant stated things not supported by the passages, or answered a question it had to refuse",
    FailureCategory.WRONG_REFUSAL: "the assistant refused although the retrieved passages contained the answer",
    FailureCategory.PROMPT_DEFECT: "the answer was grounded but missed key facts, citations, tool use or format",
}


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #


def classify(case: EvalCase, result: CaseResult) -> FailureCategory:
    """Deterministic decision tree over the judge's check results."""
    if case.should_refuse:
        return FailureCategory.HALLUCINATION  # answered something it had to refuse
    refused = result.refusal_correct is False  # answerable case + wrong refusal state => it refused
    if refused:
        return FailureCategory.WRONG_REFUSAL if result.source_retrieved else FailureCategory.RETRIEVAL_MISS
    if result.source_retrieved is False:
        return FailureCategory.RETRIEVAL_MISS
    if result.grounded is False:
        return FailureCategory.HALLUCINATION
    return FailureCategory.PROMPT_DEFECT  # grounded but facts/citation/tool use wrong


def classify_all(cases: list[EvalCase], results: list[CaseResult]) -> None:
    by_id = {c.id: c for c in cases}
    for r in results:
        r.failure_category = None if r.passed else classify(by_id[r.case_id], r)


# --------------------------------------------------------------------------- #
# Patches
# --------------------------------------------------------------------------- #


def _get(d: dict, path: str) -> Any:
    for p in path.strip("/").split("/"):
        d = d[p]
    return d


def apply_patch(definition: AgentDefinition, ops: list[PatchOp]) -> AgentDefinition:
    """JSON-pointer ops on the definition, plus '/prompt/<SECTION>' ops on the
    system prompt ('add' appends a bullet, 'replace' swaps the body)."""
    data = definition.model_dump(mode="json")
    sections = parse_sections(data["system_prompt"])
    for op in ops:
        if op.path.startswith("/prompt/"):
            name = op.path.split("/", 2)[2].upper()
            if op.op == "add":
                sections[name] = (sections.get(name, "") + f"\n- {op.value}").strip()
            elif op.op == "replace":
                sections[name] = str(op.value)
            else:
                sections.pop(name, None)
            continue
        *parent, key = op.path.strip("/").split("/")
        target = _get(data, "/".join(parent)) if parent else data
        if op.op == "remove":
            target.pop(key, None)
        else:
            target[key] = op.value
    data["system_prompt"] = render_sections(sections)
    return AgentDefinition.model_validate(data)


@dataclass
class Proposal:
    key: str
    ops: list[PatchOp]
    rationale: str


def _add_bullet(section: str, text: str, key: str, rationale: str, definition: AgentDefinition) -> Proposal | None:
    if text.lower() in definition.system_prompt.lower():
        return None
    return Proposal(key, [PatchOp(op="add", path=f"/prompt/{section}", value=text)], rationale)


def _menu(category: FailureCategory, failures: list[tuple[EvalCase, CaseResult]], d: AgentDefinition,
          has_embeddings: bool) -> list[Proposal | None]:
    r, c = d.retrieval, d.chunking
    notes = " ".join(res.judge_notes for _, res in failures)
    types = Counter(case.type for case, _ in failures)
    menu: list[Proposal | None] = []

    if category == FailureCategory.RETRIEVAL_MISS:
        if r.min_score > 0:
            menu.append(Proposal("min_score_zero", [PatchOp(op="replace", path="/retrieval/min_score", value=0.0)],
                                 "a min_score cut-off is discarding relevant passages"))
        if r.top_k < MAX_TOP_K:
            k = min(MAX_TOP_K, r.top_k + 3)
            menu.append(Proposal(f"top_k_{k}", [PatchOp(op="replace", path="/retrieval/top_k", value=k)],
                                 f"expected source not in top {r.top_k}; widen to {k}"))
        if not r.query_rewrite:
            menu.append(Proposal("query_rewrite", [PatchOp(op="replace", path="/retrieval/query_rewrite", value=True)],
                                 "user wording differs from document wording; add an LLM search-query rewrite"))
        if has_embeddings:
            semantic = types[CaseType.AMBIGUOUS] >= types[CaseType.ANSWERABLE]
            w = round(max(0.1, r.bm25_weight - 0.25) if semantic else min(0.9, r.bm25_weight + 0.25), 2)
            menu.append(Proposal(f"bm25_{w}", [PatchOp(op="replace", path="/retrieval/bm25_weight", value=w)],
                                 ("paraphrased questions miss: favour dense retrieval" if semantic
                                  else "specific terms miss: favour keyword retrieval") + f" (bm25_weight {r.bm25_weight} -> {w})"))
        if types[CaseType.MULTI_DOC] and c.chunk_size < 1200:
            size = c.chunk_size + 300
            menu.append(Proposal(f"chunk_{size}", [PatchOp(op="replace", path="/chunking/chunk_size", value=size),
                                                   PatchOp(op="replace", path="/chunking/chunk_overlap", value=int(size * 0.15))],
                                 "multi-document answers miss context: larger chunks"))

    elif category == FailureCategory.HALLUCINATION:
        answered_oos = any(case.should_refuse for case, _ in failures)
        if answered_oos:
            menu.append(_add_bullet("GROUNDING", "Before answering, check that a CONTEXT passage explicitly answers the question. "
                                    "If the passages only mention related topics, refuse.", "strict_scope_check",
                                    "answered questions it had to refuse", d))
        menu.append(_add_bullet("GROUNDING", "Every sentence of the answer must be supported by a CONTEXT passage or tool result. "
                                "Do not add background knowledge, advice, assumptions or typical values.", "no_background",
                                "answers contain claims not in the sources", d))
        menu.append("llm:GROUNDING")  # type: ignore[arg-type]

    elif category == FailureCategory.WRONG_REFUSAL:
        menu.append(_add_bullet("GROUNDING", "If the CONTEXT answers the question only partly, give that part (with its citation) "
                                "and say what is not covered, instead of refusing.", "partial_answers",
                                "refused although the answer was in the retrieved passages", d))
        menu.append(_add_bullet("GROUNDING", "Questions may use different words than the documents (synonyms, casual phrasing). "
                                "Match on meaning, not exact wording, before deciding to refuse.", "match_meaning",
                                "refused paraphrased questions", d))
        if r.top_k < MAX_TOP_K:
            k = min(MAX_TOP_K, r.top_k + 2)
            menu.append(Proposal(f"top_k_{k}", [PatchOp(op="replace", path="/retrieval/top_k", value=k)],
                                 "more context may let it see the full answer"))

    else:  # PROMPT_DEFECT
        if "expected tool" in notes:
            names = sorted({case.expected_tool for case, _ in failures if case.expected_tool})
            menu.append(_add_bullet("TOOLS", f"Always call the matching tool ({', '.join(names)}) for exact lookups, arithmetic "
                                    "or dates instead of answering from memory.", "force_tools", "expected tools were not called", d))
        if "expected citation" in notes:
            menu.append(_add_bullet("ANSWERING GUIDANCE", "List in citations the exact doc_id of EVERY passage you used.",
                                    "cite_all", "answers missed citations", d))
        if "missing fact" in notes:
            menu.append(_add_bullet("ANSWERING GUIDANCE", "Include the exact figures, limits, dates, durations and conditions "
                                    "from the passage, written as in the document.", "exact_figures",
                                    "answers omitted key facts", d))
        if types[CaseType.AMBIGUOUS]:
            menu.append(_add_bullet("ANSWERING GUIDANCE", "If the question is vague, answer the most likely reading and state "
                                    "that assumption in one short sentence.", "ambiguity", "vague questions answered poorly", d))
        menu.append("llm:ANSWERING GUIDANCE")  # type: ignore[arg-type]
    return menu


class _Section(BaseModel):
    section: str


def llm_section_rewrite(section: str, category: FailureCategory, failures: list[tuple[EvalCase, CaseResult]],
                        d: AgentDefinition, all_cases: list[EvalCase], llm: BaseLLM) -> tuple[Proposal | None, str]:
    current = parse_sections(d.system_prompt).get(section, "")
    examples = "\n".join(
        f"- Q: {case.question}\n  did: {'refused' if res.trace and res.trace.response.refused else (res.trace.response.answer[:200] if res.trace else '')}\n"
        f"  grader: {res.judge_notes[:200]}" for case, res in failures[:5])
    prompt = prompts.render("optimizer_section", category=category.value, category_help=CATEGORY_HELP[category],
                            section=section, current=current or "(empty)", examples=examples)
    try:
        new = llm.complete_json([{"role": "user", "content": prompt}], _Section).section.strip()
    except LLMError as e:
        return None, f"LLM rewrite failed: {e}"
    if not new or new == current:
        return None, "LLM rewrite produced no change"
    # anti-overfitting: the section must not encode eval questions
    for line in new.splitlines():
        for case in all_cases:
            if jaccard(line, case.question) >= OVERFIT_JACCARD:
                return None, f"LLM rewrite rejected: line '{line[:80]}' paraphrases eval question {case.id}"
    return Proposal(f"llm_{section}_{hash(new) & 0xffff}", [PatchOp(op="replace", path=f"/prompt/{section}", value=new)],
                    f"LLM rewrite of {section} for {category.value} failures"), ""


# --------------------------------------------------------------------------- #
# Loop
# --------------------------------------------------------------------------- #

Evaluate = Callable[[AgentDefinition], list[CaseResult]]


def _rate(ids: list[str], passed: set[str]) -> float:
    return round(sum(i in passed for i in ids) / len(ids), 3) if ids else 0.0


def run(
    definition: AgentDefinition,
    cases: list[EvalCase],
    baseline: list[CaseResult],
    evaluate: Evaluate,
    llm: BaseLLM,
    *,
    has_embeddings: bool = True,
    max_iters: int = MAX_ITERATIONS,
    log: Callable[[str], None] = print,
    on_version: Callable[[str, AgentDefinition, list[CaseResult], Scorecard], None] | None = None,
    budget_stop: Callable[[], str | None] | None = None,
    payoff_stop: Callable[[list[ChangeLogEntry]], str | None] | None = None,
    cost_meter: Callable[[], tuple[int, float]] | None = None,
) -> tuple[AgentDefinition, list[ChangeLogEntry], list[Scorecard], list[CaseResult]]:
    by_id = {c.id: c for c in cases}
    dev_ids = [c.id for c in cases if c.split == "dev"]
    hold_ids = [c.id for c in cases if c.split == "holdout"]
    current, current_results = definition, baseline
    classify_all(cases, current_results)
    tried: set[str] = set()
    stalled: set[FailureCategory] = set()  # a generic fix here fixed nothing -> try the failure-aware rewrite next
    changelog: list[ChangeLogEntry] = []
    cards: list[Scorecard] = []

    for it in range(1, max(0, min(max_iters, MAX_ITERATIONS)) + 1):
        passed = {r.case_id for r in current_results if r.passed}
        dev_fail = [(by_id[r.case_id], r) for r in current_results if not r.passed and by_id[r.case_id].split == "dev"]
        if not dev_fail:
            log("optimizer: all dev cases pass - stopping early")
            break
        if budget_stop and (reason := budget_stop()):
            log(f"optimizer: stopping before iteration {it} - {reason}")
            break
        if payoff_stop and (reason := payoff_stop(changelog)):
            log(f"optimizer: stopping before iteration {it} - {reason}")
            break
        start_cost = cost_meter() if cost_meter else None
        counts = Counter(r.failure_category for _, r in dev_fail)
        proposal, category, skipped = None, None, []
        for cat, _ in counts.most_common():
            fails = [(c, r) for c, r in dev_fail if r.failure_category == cat]
            menu = _menu(cat, fails, current, has_embeddings)
            if cat in stalled:  # generic bullets did not move these cases; let the LLM see the actual failures
                menu = [i for i in menu if isinstance(i, str)] + [i for i in menu if not isinstance(i, str)]
            for item in menu:
                if item is None:
                    continue
                if isinstance(item, str):  # LLM rewrite, only when cheap fixes are used up
                    section = item.split(":", 1)[1]
                    if f"llm_{section}_{cat.value}" in tried:
                        continue
                    tried.add(f"llm_{section}_{cat.value}")
                    item, why = llm_section_rewrite(section, cat, fails, current, cases, llm)
                    if item is None:
                        skipped.append(why)
                        log(f"optimizer: {why}")
                        continue
                if item.key not in tried:
                    proposal, category = item, cat
                    break
            if proposal:
                break
        if proposal is None:
            log("optimizer: no untried targeted patch left - stopping")
            break
        tried.add(proposal.key)
        targeted = [c.id for c, r in dev_fail if r.failure_category == category]
        version = f"v{it}"
        log(f"optimizer: iteration {it} - {category.value} x{len(targeted)}: {proposal.rationale}")
        candidate = apply_patch(current, proposal.ops)
        candidate.metadata = {**candidate.metadata, "iteration": it, "parent": current.metadata.get("version", "v0"),
                              "version": version}
        new_results = evaluate(candidate)
        classify_all(cases, new_results)
        new_passed = {r.case_id for r in new_results if r.passed}
        before, after = _rate(dev_ids, passed), _rate(dev_ids, new_passed)
        fixed = [i for i in dev_ids if i in new_passed and i not in passed]
        regressed = [i for i in dev_ids if i in passed and i not in new_passed]
        accept = after > before and len(regressed) <= len(fixed) / 2
        decision = (f"accepted: dev {before:.0%} -> {after:.0%}" if accept else
                    f"reverted: dev {before:.0%} -> {after:.0%}, {len(fixed)} fixed / {len(regressed)} regressed")
        log(f"optimizer: {decision}")
        changelog.append(ChangeLogEntry(
            iteration=it, version=version, category=category, patch=proposal.ops, rationale=proposal.rationale,
            targeted_cases=targeted, score_before=before, score_after=after,
            holdout_before=_rate(hold_ids, passed), holdout_after=_rate(hold_ids, new_passed),
            fixed=fixed, regressions=regressed, accepted=accept, decision=decision,
        ))
        if start_cost is not None:
            end_cost = cost_meter()
            changelog[-1].tokens = end_cost[0] - start_cost[0]
            changelog[-1].minutes = round(end_cost[1] - start_cost[1], 2)
        card = scorecard(it, cases, new_results)
        card.version, card.accepted = version, accept
        cards.append(card)
        if on_version:
            on_version(version, candidate, new_results, card)
        if accept:
            current, current_results = candidate, new_results
        elif not fixed:
            stalled.add(category)
    return current, changelog, cards, current_results


def changelog_json(entries: list[ChangeLogEntry]) -> str:
    return json.dumps([e.model_dump(mode="json") for e in entries], indent=2)
