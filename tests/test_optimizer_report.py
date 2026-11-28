import pytest
from conftest import RouterLLM
from pydantic import ValidationError

from forgeai.prompt_sections import parse_sections
from forgeai.schemas import (
    AgentDefinition, AgentResponse, CaseResult, CaseType, EvalCase, EvalSet, FailureCategory, PatchOp,
    Requirements, RunTrace, TopicSupport,
)
from forgeai.stages import optimizer, report
from forgeai.stages.judge import scorecard

PROMPT = "### ROLE\nYou help.\n\n### GROUNDING\n- Use only CONTEXT."
DEFN = AgentDefinition(name="a", system_prompt=PROMPT, docs_dir=".", metadata={"version": "v0"})


def case(i, split="dev", **kw):
    return EvalCase(id=f"c{i}", type=kw.pop("type", CaseType.ANSWERABLE), question=f"question number {i} about topic {i}?",
                    expected_sources=["d.md"], key_facts=["x"], split=split, **kw)


def res(c, passed, *, retrieved=True, grounded=True, refused=False):
    return CaseResult(
        case_id=c.id, passed=passed, source_retrieved=retrieved, grounded=grounded if not refused else None,
        refusal_correct=(refused == c.should_refuse), judge_notes="" if passed else "missing fact 'x' (judge: not stated)",
        trace=RunTrace(question=c.question, response=AgentResponse(answer="ans", refused=refused)),
    )


# ---------------------------------------------------------------- patches


def test_apply_patch_config_and_prompt():
    d = optimizer.apply_patch(DEFN, [
        PatchOp(op="replace", path="/retrieval/top_k", value=9),
        PatchOp(op="add", path="/prompt/GROUNDING", value="Never guess."),
        PatchOp(op="replace", path="/prompt/ROLE", value="You are new."),
    ])
    s = parse_sections(d.system_prompt)
    assert d.retrieval.top_k == 9 and s["GROUNDING"].endswith("- Never guess.") and s["ROLE"] == "You are new."
    assert DEFN.retrieval.top_k == 5  # original untouched


def test_apply_patch_validates():
    with pytest.raises(ValidationError):
        optimizer.apply_patch(DEFN, [PatchOp(op="replace", path="/retrieval/top_k", value=99)])


# ---------------------------------------------------------------- loop


def test_loop_accepts_real_fix_and_reverts_regression():
    cases = [case(i) for i in range(6)] + [case(9, split="holdout")]
    # baseline: c0-c2 retrieval misses, c3 hallucinated, c4,c5,c9 pass
    base = [res(c, False, retrieved=False) for c in cases[:3]] + [res(cases[3], False, grounded=False)] + \
           [res(c, True) for c in cases[4:]]
    calls = []

    def evaluate(d):
        calls.append(d)
        if d.retrieval.top_k >= 8 and "Every sentence" not in d.system_prompt:
            return [res(c, True) for c in cases[:3]] + [res(cases[3], False, grounded=False)] + [res(c, True) for c in cases[4:]]
        # the grounding patch fixes c3 but breaks three others
        return [res(c, False, retrieved=False) for c in cases[:3]] + [res(cases[3], True)] + \
               [res(c, False) for c in cases[4:6]] + [res(cases[6], True)]

    final, log, cards, final_res = optimizer.run(DEFN, cases, base, evaluate, RouterLLM([]), log=lambda m: None)
    assert [e.accepted for e in log][:2] == [True, False]
    assert log[0].category == FailureCategory.RETRIEVAL_MISS and set(log[0].fixed) == {"c0", "c1", "c2"}
    assert log[1].category == FailureCategory.HALLUCINATION and log[1].regressions
    assert final.retrieval.top_k == 8 and "Every sentence" not in final.system_prompt
    assert final.metadata["version"] == "v1"
    assert len(calls) <= optimizer.MAX_ITERATIONS
    assert [c.accepted for c in cards][:2] == [True, False]


def test_loop_ignores_holdout_failures():
    cases = [case(0), case(1, split="holdout")]
    base = [res(cases[0], True), res(cases[1], False, retrieved=False)]
    final, log, cards, _ = optimizer.run(DEFN, cases, base, lambda d: pytest.fail("should not evaluate"),
                                         RouterLLM([]), log=lambda m: None)
    assert log == [] and cards == [] and final is DEFN


def test_llm_rewrite_rejected_when_it_quotes_evals():
    cases = [case(0)]
    fails = [(cases[0], res(cases[0], False, grounded=False))]
    leaky = RouterLLM([("improving one section", {"section": "- Use only CONTEXT.\n- question number 0 about topic 0"})])
    prop, why = optimizer.llm_section_rewrite("GROUNDING", FailureCategory.HALLUCINATION, fails, DEFN, cases, leaky)
    assert prop is None and "paraphrases eval question c0" in why
    clean = RouterLLM([("improving one section", {"section": "- Use only CONTEXT.\n- Do not add outside knowledge."})])
    prop, _ = optimizer.llm_section_rewrite("GROUNDING", FailureCategory.HALLUCINATION, fails, DEFN, cases, clean)
    assert prop and prop.ops[0].path == "/prompt/GROUNDING"


def test_refused_answerable_is_wrong_refusal_with_partial_answer_patch():
    cases = [case(0), case(1)]
    base = [res(cases[0], False, refused=True), res(cases[1], True)]
    seen = []

    def evaluate(d):
        seen.append(d.system_prompt)
        return [res(cases[0], True), res(cases[1], True)]

    final, log, _, _ = optimizer.run(DEFN, cases, base, evaluate, RouterLLM([]), log=lambda m: None)
    assert log[0].category == FailureCategory.WRONG_REFUSAL and log[0].accepted
    assert "partly" in seen[0]


# ---------------------------------------------------------------- report


def test_wilson_interval():
    lo, hi = report.wilson(6, 8)
    assert 0.4 < lo < 0.75 < hi < 0.97


def test_report_is_honest():
    cases = [case(0), case(1), case(2, split="holdout"), case(3, split="holdout")]
    results = [res(cases[0], True), res(cases[1], False, retrieved=False), res(cases[2], True), res(cases[3], False, grounded=False)]
    optimizer.classify_all(cases, results)
    card = scorecard(0, cases, results)
    req = Requirements(agent_name="a", brief="brief", scope="s", audience="a", tone="t", must_answer=["x"],
                       must_refuse=["y"], unsupported_topics=["per-diem rates"], assumptions=["Assumed answer to 'q': a"],
                       groundability=[TopicSupport(topic="per-diem rates", supported=False, best_coverage=0.2, note="not covered")])
    md = report.render(req=req, v0=DEFN, final=DEFN, evalset=EvalSet(cases=cases, rejected=[{"reason": "no key fact found"}]),
                       cards=[card], changelog=[], final_results=results,
                       calibration={"overall_accuracy": 0.9, "accuracy_by_variant": {"gold": 1.0}, "n_cases": 2, "judge_model": "j"},
                       usage={"factory": {"calls": 3, "cache_hits": 1, "prompt_tokens": 10, "completion_tokens": 5, "seconds": 2.0}},
                       notes=["judge and agent are the same model family"])
    assert "Holdout pass rate: 1/2 = 50%" in md
    assert "retrieval_miss" in md and "hallucination" in md and "per-diem rates" in md
    assert "Assumed answer" in md and "same model family" in md and "1 rejected" in md


def test_stalled_category_goes_to_failure_aware_rewrite_next():
    cases = [case(0), case(1)]
    base = [res(cases[0], False), res(cases[1], True)]  # c0: prompt_defect (missing fact, grounded)
    llm = RouterLLM([("improving one section", {"section": "- When rules differ by supplier, give each one."})])
    seen = []

    def evaluate(d):  # nothing fixes c0
        seen.append(d.system_prompt)
        return [res(cases[0], False), res(cases[1], True)]

    _, log, _, _ = optimizer.run(DEFN, cases, base, evaluate, llm, log=lambda m: None)
    assert "llm_" not in log[0].patch[0].path and log[0].fixed == []
    assert log[1].rationale.startswith("LLM rewrite")  # second try sees the actual failures


def test_budget_tracker_projects_one_more_iteration():
    from forgeai.budget import BudgetTracker
    from forgeai.config import Budget
    from forgeai.llm import Usage
    now = [0.0]
    usage = Usage()
    t = BudgetTracker(Budget(max_tokens=1000, max_minutes=10), usage, clock=lambda: now[0])
    usage.record("agent", prompt=500, completion=100, seconds=1, cached=False)
    assert t.would_exceed((300, 1.0)) is None               # 600 + 300 <= 1000
    assert "token budget" in t.would_exceed((500, 1.0))     # 600 + 500 > 1000
    now[0] = 9.5 * 60
    assert "time budget" in t.would_exceed((0, 1.0))        # 9.5 + 1 > 10 min
    usage.record("judge", prompt=0, completion=0, seconds=0, cached=True)  # cache hits cost nothing
    assert t.used()[0] == 600
    assert not BudgetTracker(Budget(), usage).limited


def test_optimizer_stops_when_budget_says_so():
    cases = [case(0), case(1)]
    base = [res(cases[0], False), res(cases[1], True)]
    calls = []
    _, log, cards, _ = optimizer.run(DEFN, cases, base, lambda d: calls.append(d) or base, RouterLLM([]),
                                     log=lambda m: None, budget_stop=lambda: "token budget: 900 used > 1000")
    assert calls == [] and log == [] and cards == []
