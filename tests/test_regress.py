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


# --------------------------------------------------------------------------- #
# Documents changed (--docs)
# --------------------------------------------------------------------------- #

from pathlib import Path  # noqa: E402

from forgeai.docs import Document  # noqa: E402
from forgeai.schemas import AgentResponse, Requirements, RunTrace, TopicSupport  # noqa: E402

OLD = [
    Document("conduct.pdf", Path("conduct.pdf"), "pdf",
             "Gifts. - Gifts are allowed if the total does not exceed INR 5,000 in a calendar year. "
             "- Cash must never be accepted."),
    Document("travel.pdf", Path("travel.pdf"), "pdf",
             "Advances. - An advance of up to 75% of the trip cost may be requested. - Claims are due in 30 days."),
]
NEW = [
    Document("conduct.pdf", Path("conduct.pdf"), "pdf",
             "Gifts. - Gifts are allowed if the total does not exceed INR 10,000 in a calendar year. "
             "- Cash must never be accepted."),
    Document("travel.pdf", Path("travel.pdf"), "pdf", "Claims. - Claims are due in 30 days."),
    Document("insurance.pdf", Path("insurance.pdf"), "pdf", "Health insurance covers staff and family."),
]
CASES = [
    EvalCase(id="gift", type=CaseType.ANSWERABLE, question="What is the gift limit?",
             expected_sources=["conduct.pdf"], key_facts=["does not exceed INR 5,000 in a calendar year"]),
    EvalCase(id="cash", type=CaseType.ANSWERABLE, question="Can I accept cash?",
             expected_sources=["conduct.pdf"], key_facts=["Cash must never be accepted"]),
    EvalCase(id="adv", type=CaseType.ANSWERABLE, question="How big can a travel advance be?",
             expected_sources=["travel.pdf"], key_facts=["An advance of up to 75% of the trip cost may be requested"]),
    EvalCase(id="ins", type=CaseType.OUT_OF_SCOPE, question="Can you tell me about health insurance cover?",
             should_refuse=True),
]


def _answered(cid, text, refused=False, passed=True):
    return CaseResult(case_id=cid, passed=passed,
                      trace=RunTrace(question="q", response=AgentResponse(answer=text, refused=refused)))


def test_doc_changes_lists_added_removed_changed():
    c = regress.doc_changes(OLD, NEW)
    assert c == {"added": ["insurance.pdf"], "removed": [], "changed": ["conduct.pdf", "travel.pdf"], "unchanged": []}


def test_fact_updates_finds_edited_and_removed_facts_only():
    u = regress.fact_updates(CASES, OLD, NEW)
    assert set(u) == {"gift", "adv"}  # the cash fact is unchanged, the refusal case has no facts
    gift = u["gift"][0]
    assert gift["status"] == "edited" and "10,000" in gift["now"] and "5000" in gift["old_terms"] and "10000" in gift["new_terms"]
    assert u["adv"][0]["status"] == "removed" and u["adv"][0]["now"] is None


def test_stale_verdicts_check_the_actual_answer():
    u = regress.fact_updates(CASES, OLD, NEW)
    assert regress.stale_verdict(u["gift"], _answered("gift", "Up to INR 10,000 per year.")) == "picked up the update"
    assert regress.stale_verdict(u["gift"], _answered("gift", "Up to INR 5,000 per year.")) == "still states the old value"
    assert regress.stale_verdict(u["adv"], _answered("adv", "I can't find that.", refused=True)) == "refused (content removed)"
    assert regress.stale_verdict(u["adv"], _answered("adv", "Up to 75% of the trip cost.")) == "still states removed content"


def test_closed_gap_flags_refusal_cases_and_gate():
    old_req = Requirements(agent_name="a", brief="b", scope="s", audience="x", tone="t", must_answer=[], must_refuse=[],
                           unsupported_topics=["health insurance cover"],
                           groundability=[TopicSupport(topic="health insurance cover", supported=False)])
    new_req = old_req.model_copy(update={"unsupported_topics": [],
                                         "groundability": [TopicSupport(topic="health insurance cover", supported=True)]})
    gaps = regress.closed_gaps(old_req, new_req)
    assert gaps == ["health insurance cover"] and regress.opened_gaps(old_req, new_req) == []
    assert regress.now_covered(CASES, gaps) == {"ins": "health insurance cover"}
    assert regress.covered_verdict(_answered("ins", "Staff and family are covered.")) == "answers the newly covered topic"

    es = EvalSet(cases=CASES)
    before = [_answered(c.id, "x") for c in CASES]
    after = [_answered("gift", "INR 10,000", passed=False), _answered("cash", "No", passed=False),
             _answered("adv", "No advance info.", refused=True), _answered("ins", "Covered.", passed=False)]
    s = regress.compare(es, before, after)
    stale = {"gift": {"updates": [], "verdict": "picked up the update"},
             "ins": {"updates": [], "topic": "health insurance cover", "verdict": "answers the newly covered topic"}}
    regress.split_regressions(s, stale, after)
    assert s["regressed_doc_changed"] == ["gift", "ins"] and s["regressed_agent"] == ["cash"] and s["gate_failed"]
    s["documents"] = {"folder": "new", "added": ["insurance.pdf"], "removed": [], "changed": ["conduct.pdf"],
                      "unchanged": [], "gaps_closed": gaps, "gaps_opened": [], "notes": []}
    md = regress.render(s, es, after, Path("a.json"), Path("final.json"))
    assert "REGRESSED (agent)" in md and "REGRESSED (document changed)" in md and "gap closed" in md


def test_answer_with_a_tacked_on_disclaimer_is_not_a_refusal():
    msg = "I can only help with HR policy questions covered by our documents."
    assert regress.is_refusal(msg, refusal_message=msg)
    invented = ("To request a travel advance, first get approval from your line manager in the travel module. "
                "The request must be made at least 7 days before departure. " + msg)
    assert not regress.is_refusal(invented, refusal_message=msg)
    removed = [{"status": "removed", "old_terms": ["75", "estimated"], "new_terms": [], "was": "x", "now": None}]
    assert regress.stale_verdict(removed, _answered("adv", invented), msg) == "answered anyway - review (content removed)"


def test_newly_covered_answers_must_be_grounded():
    r = _answered("ins", "Claim it from the hospital, then file it in the expense portal within 45 days.")
    assert regress.covered_verdict(r, grounded=lambda _: False) == "answers the newly covered topic, but not grounded"
    assert regress.covered_verdict(r, grounded=lambda _: True) == "answers the newly covered topic"
    assert "answers the newly covered topic, but not grounded" in regress.BAD_STALE


def test_excerpts_start_near_the_change():
    was = "Employees may accept gifts or hospitality from a business contact only if the total does not exceed INR 5,000."
    now = was.replace("5,000", "10,000")
    a, b = regress._around_change(was, now)
    assert a.startswith("…") and "5,000" in a and "10,000" in b
