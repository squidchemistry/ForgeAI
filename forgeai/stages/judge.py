"""Requirement 5 - judge.

Deterministic checks first; the LLM only where meaning has to be judged,
and every LLM verdict is itself checked where possible.

  refused           the agent flagged a refusal or wrote one, AND gave no substance
                    beyond it (<= 12 words, e.g. "ask HR") - see textmatch.is_refusal
  refusal_correct   refused == case.should_refuse
  source_retrieved  an expected source is among retrieved chunks (or the
                    expected tool ran) - used by the critic, not for passing
  citation_correct  an expected source is cited
  tool_correct      the expected tool was called without error (csv_lookup:
                    or the answer cites the CSV the row came from)
  facts_found[i]    1) fact found in answer by normalised match -> yes
                    2) fact has numbers the answer lacks          -> no
                    3) judge LLM yes/no + must quote the answer span; the
                       span is verified to exist in the answer
  grounded          1) any number in the answer absent from all sources -> no
                    2) judge LLM lists claims, marks each supported; an
                       "unsupported" claim counts only if the answer really
                       makes it, the sources do not contain it verbatim, and
                       a focused one-claim recheck cannot produce a verified
                       supporting quote from the sources

Bias defences:
  self-preference  judge runs on a different model family (settings.models.judge)
  verbosity        per-fact binary checks, no holistic score; answer
                   truncated to 1.5x the contract length before judging;
                   pleasantry padding is part of calibration
  position         pointwise only (pairwise tournament must swap orders)
  calibration      calibrate() builds gold answers from each case's key
                   facts, corrupts them, and measures what the judge catches
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Callable, Literal

from pydantic import BaseModel, Field

from .. import prompts
from ..llm import BaseLLM, LLMError
from ..schemas import CaseResult, CaseType, EvalCase, OutputContract, RunTrace, Scorecard
from ..textmatch import content_tokens, fact_in_text, is_refusal, normalize, numbers, unsupported_numbers


class FactVerdict(BaseModel):
    verdict: Literal["yes", "no"]
    evidence: str = ""


class Claim(BaseModel):
    claim: str
    supported: bool


class GroundedVerdict(BaseModel):
    claims: list[Claim] = Field(default_factory=list)


class ClaimRecheck(BaseModel):
    supported: bool
    quote: str = ""


PARAPHRASE_TOKENS = 0.6  # fact words that must appear in the answer to back a judge 'yes'
MAX_RECHECKS = 3     # focused second looks per answer
CLAIM_IN_ANSWER = 0.7  # share of a claim's distinct content words that must occur in the answer


def claim_in_answer(claim: str, answer: str) -> bool:
    """Drops claims the answer never made ("Compliance is a separate entity").
    Trade-off: a heavily paraphrased real claim can slip under the bar; invented
    numbers are still caught by the deterministic number check."""
    toks = set(content_tokens(claim))
    if not toks:
        return False
    answer_toks = set(content_tokens(answer))
    return sum(t in answer_toks for t in toks) / len(toks) >= CLAIM_IN_ANSWER


class Judge:
    def __init__(self, llm: BaseLLM, chunk_text: dict[str, str], contract: OutputContract):
        self.llm = llm
        self.chunk_text = chunk_text
        self.contract = contract
        self.max_words = int(contract.max_answer_words * 1.5)

    # ------------------------------------------------------------------ checks

    def _truncate(self, answer: str) -> str:
        words = answer.split()
        return answer if len(words) <= self.max_words else " ".join(words[: self.max_words])

    def check_fact(self, fact: str, answer: str) -> tuple[bool, str]:
        if fact_in_text(fact, answer):
            return True, "match"
        f_nums = numbers(fact)
        if f_nums and not f_nums <= numbers(answer):
            return False, f"number(s) {sorted(f_nums - numbers(answer))} missing"
        try:
            v = self.llm.complete_json([{"role": "user", "content": prompts.render("judge_fact", fact=fact, answer=answer)}], FactVerdict)
        except LLMError:
            return False, "judge error"
        if v.verdict == "no":
            return False, "judge: not stated"
        ev = normalize(v.evidence).strip(" .")
        if len(ev) >= 3 and (ev in normalize(answer) or fact_in_text(v.evidence, answer, 0.9)):
            return True, "judge"
        # The judge often quotes the FACT instead of the answer. Its "yes" still stands if the
        # answer itself carries most of the fact's words and all of its numbers (checked above).
        if fact_in_text(fact, answer, PARAPHRASE_TOKENS):
            return True, "judge + paraphrase overlap"
        return False, "judge said yes but its evidence span is not in the answer"

    def check_grounded(self, answer: str, evidence: str, question: str = "") -> tuple[bool | None, str]:
        bad_nums = unsupported_numbers(answer, f"{evidence}\n{question}")
        if bad_nums:
            return False, f"numbers not in any source: {sorted(bad_nums)}"
        if not evidence.strip():
            return False, "answered with no sources"
        prompt = prompts.render("judge_grounded", sources=evidence[:8000], answer=answer)
        try:
            v = self.llm.complete_json([{"role": "user", "content": prompt}], GroundedVerdict)
        except LLMError:
            return None, "judge error"
        # The judge's own claim list is checked too: a 7B-8B judge invents implied
        # "claims" ("Compliance is a department") and then fails them. An unsupported
        # claim only counts if the answer really says it and the sources don't.
        flagged = [c.claim for c in v.claims if not c.supported
                   and claim_in_answer(c.claim, answer) and not fact_in_text(c.claim, evidence)]
        unsupported = [c for c in flagged[:MAX_RECHECKS] if not self.recheck_claim(c, evidence)] + flagged[MAX_RECHECKS:]
        if unsupported:
            return False, "unsupported: " + " | ".join(unsupported[:3])
        return True, ""

    def recheck_claim(self, claim: str, evidence: str) -> bool:
        """Second, focused look at ONE flagged claim (the whole-answer pass fails correct
        paraphrases: 'may need to be returned' when the policy says exactly that).
        It can only overrule with a quote that is verified to be in the sources, shares
        wording with the claim, and contains every number the claim states."""
        try:
            r = self.llm.complete_json([{"role": "user", "content": prompts.render(
                "judge_claim", sources=evidence[:8000], claim=claim)}], ClaimRecheck)
        except LLMError:
            return False
        if not r.supported or len(r.quote.split()) < 3 or not fact_in_text(r.quote, evidence, 0.9):
            return False
        if not numbers(claim) <= numbers(r.quote):
            return False
        return bool({t for t in content_tokens(claim) if len(t) >= 4} & set(content_tokens(r.quote)))

    def evidence_for(self, trace: RunTrace) -> str:
        parts = [f"[{r.doc_id}] {self.chunk_text.get(r.chunk_id, '')}" for r in trace.retrieved]
        parts += [f"[tool:{t.tool}] {t.result}" for t in trace.tool_calls if not t.error]
        return "\n\n".join(parts)

    # ------------------------------------------------------------------ case

    def judge_case(self, case: EvalCase, trace: RunTrace) -> CaseResult:
        r = trace.response
        answer = self._truncate(r.answer or "")
        notes: list[str] = []
        # strict: a flag or a refusal phrase is not enough if the answer also gives substance
        refused = is_refusal(answer, r.refused, self.contract.refusal_message) and not any(
            fact_in_text(f, answer) for f in case.key_facts)
        refusal_correct = refused == case.should_refuse
        retrieved_docs = {x.doc_id for x in trace.retrieved}
        cited = {c.doc_id for c in r.citations}
        called = {t.tool for t in trace.tool_calls if not t.error}
        expected = set(case.expected_sources)
        tool_cited = case.expected_tool is not None and f"tool:{case.expected_tool}" in cited

        res = CaseResult(case_id=case.id, passed=False, refusal_correct=refusal_correct, trace=trace)
        if trace.error:
            notes.append(f"runtime error: {trace.error[:120]}")
        res.source_retrieved = (bool(expected & retrieved_docs) if expected else None) or (
            case.expected_tool in called if case.expected_tool else None
        )
        if case.expected_tool:
            # A lookup answered from the retrieved catalogue rows and cited to that CSV is the same
            # evidence path as calling csv_lookup. Computed totals still need the calculator.
            res.tool_correct = case.expected_tool in called or (
                case.expected_tool == "csv_lookup" and bool(expected) and expected <= cited)

        if case.should_refuse:
            res.passed = refusal_correct
            if not refusal_correct:
                notes.append("answered a question it should have refused")
            res.judge_notes = "; ".join(notes)
            return res
        if refused:
            notes.append("refused an answerable question")
            res.judge_notes = "; ".join(notes)
            return res

        if expected and self.contract.require_citations:
            res.citation_correct = bool(expected & cited) or tool_cited
            if not res.citation_correct:
                notes.append(f"expected citation to {sorted(expected)}, got {sorted(cited) or 'none'}")
        for fact in case.key_facts:
            ok, why = self.check_fact(fact, answer)
            res.facts_found.append(ok)
            if not ok:
                notes.append(f"missing fact '{fact}' ({why})")
        res.grounded, why = self.check_grounded(answer, self.evidence_for(trace), case.question)
        if res.grounded is not True:
            notes.append(f"not grounded: {why}")
        if res.tool_correct is False:
            notes.append(f"expected tool {case.expected_tool} was not used")

        res.passed = (
            all(res.facts_found)
            and res.grounded is True
            and res.citation_correct is not False
            and res.tool_correct is not False
        )
        res.judge_notes = "; ".join(notes)
        return res

    # ------------------------------------------------------------------ calibration

    def calibrate(self, cases: list[EvalCase], max_cases: int = 6) -> dict:
        """Judge the judge on answers whose correctness we control.

        gold          answer = the case's own key facts        -> should PASS
        padded        gold + pleasantries                      -> should PASS (verbosity)
        fact_dropped  gold with one fact replaced by a vague   -> should FAIL facts
        number_swap   gold with a number changed               -> should FAIL facts/grounding
        injected      gold + an unsupported claim              -> should FAIL grounding
        """
        picked = [c for c in cases if c.type in (CaseType.ANSWERABLE, CaseType.MULTI_DOC)
                  and c.key_facts and c.provenance.get("passages")][:max_cases]
        tallies: Counter = Counter()
        totals: Counter = Counter()
        details = []
        for c in picked:
            evidence = " ".join(f"[{s}]" for s in c.expected_sources) + "\n\n" + "\n\n".join(c.provenance["passages"])
            gold = f"According to {', '.join(c.expected_sources)}: " + "; ".join(c.key_facts) + "."
            variants: dict[str, tuple[str, bool]] = {
                "gold": (gold, True),
                "padded": (gold + " I hope this helps. Let me know if you have any other questions.", True),
                "injected": (gold + " In addition, this automatically doubles after two years of service and is paid out in cash.", False),
            }
            if len(c.key_facts) >= 2:
                variants["fact_dropped"] = (
                    f"According to {', '.join(c.expected_sources)}: " + "; ".join(c.key_facts[:-1]) + "; other details vary.", False)
            num_fact = next((f for f in c.key_facts if numbers(f)), None)
            if num_fact:
                n = sorted(numbers(num_fact))[0]
                swapped = re.sub(rf"(?<![\d.]){re.escape(n)}(?![\d])", str(int(float(n)) + 7), gold, count=1)
                if swapped != gold:  # e.g. '1,200' in text vs canonical '1200': skip rather than mis-score
                    variants["number_swap"] = (swapped, False)
            for name, (answer, should_pass) in variants.items():
                fact_checks = [self.check_fact(f, answer) for f in c.key_facts]
                facts_ok = all(ok for ok, _ in fact_checks)
                grounded, why = self.check_grounded(answer, evidence, c.question)
                verdict_pass = facts_ok and grounded is True
                correct = verdict_pass == should_pass
                totals[name] += 1
                tallies[name] += int(correct)
                reasons = [f"fact '{f}': {r}" for f, (ok, r) in zip(c.key_facts, fact_checks) if not ok]
                if grounded is not True:
                    reasons.append(f"not grounded: {why}")
                details.append({"case": c.id, "variant": name, "expected_pass": should_pass,
                                "judged_pass": verdict_pass, "correct": correct, "why": "; ".join(reasons)})
        rates = {k: round(tallies[k] / totals[k], 3) for k in totals}
        overall = round(sum(tallies.values()) / sum(totals.values()), 3) if totals else None
        return {"n_cases": len(picked), "accuracy_by_variant": rates, "overall_accuracy": overall,
                "judge_model": getattr(self.llm, "model", ""), "details": details}


# --------------------------------------------------------------------------- #


def run_evals(agent, cases: list[EvalCase], judge: Judge, progress: Callable[[int, int, CaseResult], None] | None = None
              ) -> list[CaseResult]:
    results = []
    for i, case in enumerate(cases, 1):
        res = judge.judge_case(case, agent.answer(case.question))
        results.append(res)
        if progress:
            progress(i, len(cases), res)
    return results


def _rate(rs: list[CaseResult]) -> float:
    return round(sum(r.passed for r in rs) / len(rs), 3) if rs else 0.0


def scorecard(iteration: int, cases: list[EvalCase], results: list[CaseResult]) -> Scorecard:
    by_id = {c.id: c for c in cases}
    by_type: dict[str, list[CaseResult]] = {}
    for r in results:
        by_type.setdefault(by_id[r.case_id].type.value, []).append(r)
    return Scorecard(
        iteration=iteration,
        n=len(results),
        passed=sum(r.passed for r in results),
        pass_rate=_rate(results),
        dev_pass_rate=_rate([r for r in results if by_id[r.case_id].split == "dev"]),
        holdout_pass_rate=_rate([r for r in results if by_id[r.case_id].split == "holdout"]),
        by_type={t: _rate(rs) for t, rs in sorted(by_type.items())},
        failures_by_category=dict(Counter(r.failure_category.value for r in results if not r.passed and r.failure_category)),
    )
