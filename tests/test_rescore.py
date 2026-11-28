"""forge rescore: strict refusal rule applied to saved answers, without a model."""

import json
import shutil
from pathlib import Path

from forgeai import rescore
from forgeai.schemas import AgentResponse, CaseResult, CaseType, ChangeLogEntry, EvalCase, FailureCategory, RunTrace

RUNS = Path(__file__).resolve().parents[1] / "runs"
MSG = "I can only help with HR policy questions."


def _r(cid, answer, refused, passed, refusal_correct=True):
    return CaseResult(case_id=cid, passed=passed, refusal_correct=refusal_correct,
                      trace=RunTrace(question="q", response=AgentResponse(answer=answer, refused=refused)))


OOS = EvalCase(id="oos", type=CaseType.OUT_OF_SCOPE, question="How do I get better at work?", should_refuse=True)
ANS = EvalCase(id="ans", type=CaseType.ANSWERABLE, question="How many leave days?", key_facts=["24 days"])


def test_soft_refusal_flips_to_fail_and_plain_refusal_is_kept():
    soft = _r("oos", "Set clear goals, ask for regular feedback and keep learning new skills at work. " + MSG, True, True)
    plain = _r("oos", MSG, True, True)
    out, changes = rescore.rescore_results([OOS], [soft], MSG, None)
    assert not out[0].passed and out[0].refusal_correct is False and changes[0]["passed_now"] is False
    out, changes = rescore.rescore_results([OOS], [plain], MSG, None)
    assert out[0].passed and changes == []


def test_answerable_flip_is_rejudged():
    invented = _r("ans", "Request it 7 days ahead through the travel module and get manager approval first. " + MSG,
                  True, False, refusal_correct=False)
    seen = []

    def rejudge(case, r):
        seen.append(case.id)
        return r.model_copy(update={"passed": False, "refusal_correct": True, "judge_notes": "missing fact '24 days'"})

    out, changes = rescore.rescore_results([ANS], [invented], MSG, rejudge)
    assert seen == ["ans"] and changes[0]["refused_before"] and not changes[0]["refused_now"]


def test_replay_reports_decision_flips():
    cases = [EvalCase(id=f"d{i}", type=CaseType.ANSWERABLE, question="q") for i in range(4)]
    base = [CaseResult(case_id=f"d{i}", passed=i < 2) for i in range(4)]
    cand = [CaseResult(case_id=f"d{i}", passed=i < 3) for i in range(4)]  # fixes d2, breaks nothing
    entry = ChangeLogEntry(iteration=1, version="v1", category=FailureCategory.PROMPT_DEFECT, patch=[], rationale="r",
                           targeted_cases=["d2"], score_before=0.5, accepted=False)
    log, flips = rescore.replay_decisions(cases, {0: base, 1: cand}, [entry])
    assert log[0].fixed == ["d2"] and log[0].score_after == 0.75 and flips and "would have kept" in flips[0]


def test_rescore_committed_hr_run(tmp_path):
    run = tmp_path / "hr"
    shutil.copytree(RUNS / "hr", run, ignore=shutil.ignore_patterns("regression"))
    for name in ("rescore.json",):
        (run / name).unlink(missing_ok=True)
    final = {r["case_id"]: r for r in json.loads((run / "results" / "final.json").read_text(encoding="utf-8"))}
    rescore.run(run, None, log=lambda m: None)
    after = {r["case_id"]: r for r in json.loads((run / "results" / "final.json").read_text(encoding="utf-8"))}
    changed = {k for k in after if after[k]["passed"] != final[k]["passed"]}
    assert changed <= {"oos-05"}  # the soft refusal is the only judgement the strict rule can change here
    assert "Re-scored on" in (run / "report.md").read_text(encoding="utf-8")
    again = rescore.run(run, None, log=lambda m: None)  # idempotent
    assert again == json.loads((run / "rescore.json").read_text(encoding="utf-8"))
