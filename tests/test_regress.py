from datetime import date

from forgeai import regress
from forgeai.schemas import CaseResult, CaseType, EvalCase, EvalSet


def _case(i, split="dev"):
    return EvalCase(id=f"c{i}", type=CaseType.ANSWERABLE, question=f"question {i}?", split=split)


def _r(i, passed):
    return CaseResult(case_id=f"c{i}", passed=passed, refusal_correct=True,
                      judge_notes="" if passed else "missing fact 'x'")


ES = EvalSet(cases=[_case(0), _case(1), _case(2), _case(3, "holdout")], notes=["eval date fixed to 2026-11-28"])


def test_compare_reports_fixed_regressed_and_holdout_regressions():
    before = [_r(0, True), _r(1, False), _r(2, False), _r(3, True)]
    after = [_r(0, True), _r(1, True), _r(2, False), _r(3, False)]
    s = regress.compare(ES, before, after)
    assert s["fixed"] == ["c1"] and s["regressed"] == ["c3"] and s["regressed_holdout"] == ["c3"]
    assert s["still_failing"] == ["c2"]
    assert s["before"]["holdout"] == 1.0 and s["after"]["holdout"] == 0.0


def test_render_and_eval_date():
    before = [_r(0, True), _r(1, False), _r(2, True), _r(3, True)]
    after = [_r(0, True), _r(1, False), _r(2, False), _r(3, True)]
    s = regress.compare(ES, before, after)
    md = regress.render(s, ES, after, __import__("pathlib").Path("agent.json"), __import__("pathlib").Path("final.json"))
    assert md.startswith("# Regression check: REGRESSIONS FOUND") and "| c2 | REGRESSED |" in md
    assert regress.eval_date(ES) == date(2026, 11, 28)
