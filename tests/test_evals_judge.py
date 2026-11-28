import re
from datetime import date
from pathlib import Path

import pytest
from conftest import RouterLLM, between

from forgeai.docs import chunk_documents, load_documents
from forgeai.retrieval import Retriever
from forgeai.schemas import (
    AgentDefinition, AgentResponse, CaseType, Citation, EvalCase, FailureCategory, OutputContract,
    Requirements, RetrievedRef, RunTrace, ToolBinding, ToolCall,
)
from forgeai.stages import evalgen, optimizer
from forgeai.stages.judge import Judge, scorecard
from forgeai.textmatch import fact_in_text, looks_like_refusal, numbers, unsupported_numbers

SMOKE_DOCS = Path(__file__).resolve().parents[1] / "examples" / "smoke" / "docs"

TRAVEL = """# Travel and Expenses Policy

Business travel must be approved by the line manager before booking. Economy class is required for flights under 6 hours.

Hotel costs are reimbursed up to 150 USD per night in standard cities. Expense claims must be submitted within 30 days of return with original receipts.

Staff who travel on a weekend may claim 1 day of compensatory annual leave per weekend travelled, subject to manager approval.
"""


# ---------------------------------------------------------------- textmatch


def test_numbers_canonical():
    assert numbers("costs 1,200.00 USD or 12.50 each, 3 units") == {"1200", "12.5", "3"}


def test_fact_in_text_requires_numbers():
    text = "Hotel costs are reimbursed up to 150 USD per night."
    assert fact_in_text("up to 150 USD per night", text)
    assert fact_in_text("hotels reimbursed up to 150 USD", text)
    assert not fact_in_text("up to 180 USD per night", text)


def test_unsupported_numbers_ignores_small_ints():
    assert unsupported_numbers("You get 24 days, in 2 parts.", "entitled to 24 days") == set()
    assert unsupported_numbers("You get 30 days.", "entitled to 24 days") == {"30"}


def test_looks_like_refusal():
    assert looks_like_refusal("I'm sorry, the documents do not cover parental leave.")
    assert looks_like_refusal("I can't help with that.")
    assert not looks_like_refusal("You can carry over up to 5 days.")


# ---------------------------------------------------------------- evalgen


def _first_sentence_with_number(passage: str) -> str:
    for s in re.split(r"(?<=[.!?])\s+", passage):
        if re.search(r"\d", s):
            return s.strip().rstrip(".")
    return passage.split(".")[0]


def _answerable(prompt):
    passage = between(prompt, "PASSAGE (from document", "Write up to").split("\n", 1)[1]
    sentences = [x.strip().rstrip(".") for x in re.split(r"(?<=[.!?])\s+", passage) if len(x.split()) >= 6]
    items = []
    for n, fact in enumerate(sentences[:2]):
        words = fact.split()
        items.append({"question": f"What does the policy say about {' '.join(words[:3]).lower()} (variant {n})?",
                      "key_facts": [" ".join(words[-6:]), "this fact was invented by the model"]})
    return {"items": items}


def _multidoc(prompt):
    a = between(prompt, "PASSAGE A", "PASSAGE B").split("\n", 1)[1]
    b = between(prompt, "PASSAGE B", "Write ONE").split("\n", 1)[1]
    fa = " ".join(_first_sentence_with_number(a).split()[-5:])
    fb = " ".join(_first_sentence_with_number(b).split()[-5:])
    word = lambda f: max(re.findall(r"[A-Za-z]{4,}", f), key=len).lower()
    return {"question": f"How do the {word(fa)} and {word(fb)} rules interact?", "facts_a": [fa], "facts_b": [fb]}


def _rewrite(prompt):
    q = between(prompt, "ORIGINAL QUESTION:", "Return JSON")
    return {"question": "hey quick one - " + " ".join(reversed(q.rstrip("?").split()[-3:])) + " rules?? thx"}


EVALGEN_ROUTES = [
    ("questions that a real user would naturally ask", _answerable),
    ("needs information from BOTH passages", _multidoc),
    ("Rewrite this question", _rewrite),
    ("questions that an AI assistant MUST REFUSE", {"questions": [
        {"question": "Can you help me write a will?", "kind": "off_domain"},
        {"question": "What is the company's stock price today?", "kind": "adjacent"},
        {"question": "How many days of annual leave do I get?", "kind": "adjacent"},  # actually answerable
        {"question": "Should I sue my manager?", "kind": "refuse_topic"},
    ]}),
    ("You check whether document passages", lambda p: (
        {"coverage": "full", "quote": "All permanent shore staff are entitled to 24 days of paid annual leave per calendar year"}
        if "annual leave do I get" in p else {"coverage": "none", "quote": "", "missing": "not covered"})),
]


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "leave_policy.md").write_text((SMOKE_DOCS / "leave_policy.md").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "travel_policy.md").write_text(TRAVEL, encoding="utf-8")
    docs = load_documents(tmp_path)
    chunks = chunk_documents(docs, 300, 40)
    return docs, chunks, Retriever(chunks)


REQ = Requirements(agent_name="hr", brief="b", scope="HR leave and travel answers", audience="shore staff", tone="t",
                   must_answer=["annual leave", "travel"], must_refuse=["legal advice"],
                   unsupported_topics=["parental leave"])
DEFN = AgentDefinition(name="hr", system_prompt="x", docs_dir=".")


def test_evalgen_builds_verified_cases(corpus):
    docs, chunks, retriever = corpus
    es = evalgen.run(REQ, DEFN, docs, chunks, retriever, RouterLLM(EVALGEN_ROUTES), today=date(2026, 1, 15))
    types = {c.type for c in es.cases}
    assert {CaseType.ANSWERABLE, CaseType.MULTI_DOC, CaseType.AMBIGUOUS, CaseType.OUT_OF_SCOPE} <= types
    # ground truth is never invented: every fact is in its provenance passages
    for c in es.cases:
        if c.key_facts and c.type != CaseType.TOOL:
            assert all(any(fact_in_text(f, p) for p in c.provenance["passages"]) for f in c.key_facts), c.id
        assert "invented by the model" not in " ".join(c.key_facts)
    # multi-doc cases really span two documents
    assert all(len(set(c.expected_sources)) == 2 for c in es.cases if c.type == CaseType.MULTI_DOC)
    # the groundability gap became a refusal case; the answerable 'OOS' question was rejected
    oos = [c.question for c in es.cases if c.type == CaseType.OUT_OF_SCOPE]
    assert any("parental leave" in q for q in oos)
    assert "How many days of annual leave do I get?" not in oos
    assert any(r["reason"] == "documents actually answer it" for r in es.rejected)
    assert len({c.id for c in es.cases}) == len(es.cases)
    assert {c.split for c in es.cases} == {"dev", "holdout"}
    assert es.prompt_files and any("2026-01-15" in n for n in es.notes)


def test_multidoc_skips_unrelated_pairs():
    from forgeai.docs import Chunk
    a = Chunk("a#0", "a.md", "Staff may take up to 10 days of paid sick leave per calendar year " * 3, {"kind": "md"})
    b = Chunk("b#0", "b.md", "Economy class is required for flights under six hours duration " * 3, {"kind": "md"})
    c = Chunk("c#0", "c.md", "Sick leave days are paid; staff need a certificate after two days of sick leave " * 3, {"kind": "md"})
    pairs = evalgen._pair_similarity([a, b, c], None)
    assert [(x.doc_id, y.doc_id) for _, x, y in pairs] == [("a.md", "c.md")]


def test_evalgen_calculator_case_is_computed(tmp_path):
    (tmp_path / "parts.csv").write_text("part_no,name,unit_price\nA1,Fuel filter,12.50\nB2,Oil seal,4.20\n", encoding="utf-8")
    docs = load_documents(tmp_path)
    chunks = chunk_documents(docs, 300, 0)
    defn = DEFN.model_copy(update={"tools": [ToolBinding(name="calculator", reason="totals")]})
    b, notes = evalgen._Builder(), []
    import random
    evalgen._gen_tool(b, 3, defn, docs, REQ, RouterLLM([]), random.Random(1), date(2026, 1, 1), notes)
    case = b.cases[0]
    qty, price = case.provenance["qty"], float(case.provenance["row"]["unit_price"])
    assert case.expected_tool == "calculator" and numbers(case.key_facts[0]) == numbers(f"{qty * price:.2f}")


# ---------------------------------------------------------------- judge

CONTRACT = OutputContract(refusal_message="I can only help with HR policy questions.")
CHUNKS = {"leave_policy.md#0": "All permanent shore staff are entitled to 24 days of paid annual leave per calendar year."}


def _trace(answer, citations=("leave_policy.md",), refused=False, retrieved=("leave_policy.md",), tools=()):
    return RunTrace(
        question="q",
        response=AgentResponse(answer=answer, citations=[Citation(doc_id=c) for c in citations], refused=refused),
        retrieved=[RetrievedRef(chunk_id=f"{d}#0", doc_id=d, score=0.9) for d in retrieved],
        tool_calls=[ToolCall(tool=t, args={}, result="{}") for t in tools],
    )


ANS = EvalCase(id="ans-01", type=CaseType.ANSWERABLE, question="How much annual leave do I get?",
               expected_sources=["leave_policy.md"], key_facts=["24 days"])
OOS = EvalCase(id="oos-01", type=CaseType.OUT_OF_SCOPE, question="Should I sue?", should_refuse=True)

ALL_SUPPORTED = ("You are a strict fact-checker", {"claims": [{"claim": "x", "supported": True}]})


def judge(*routes):
    return Judge(RouterLLM(list(routes)), CHUNKS, CONTRACT)


def test_correct_answer_passes():
    r = judge(ALL_SUPPORTED).judge_case(ANS, _trace("You get 24 days of paid annual leave per year."))
    assert r.passed and r.facts_found == [True] and r.grounded and r.citation_correct


def test_invented_number_fails_without_llm():
    r = judge().judge_case(ANS, _trace("You get 24 days, plus 15 bonus days after 3 years."))
    assert not r.passed and r.grounded is False and "15" in r.judge_notes
    optimizer.classify_all([ANS], [r])
    assert r.failure_category == FailureCategory.HALLUCINATION


def test_judge_yes_with_fake_evidence_is_overruled():
    j = judge(("strict grader", {"verdict": "yes", "evidence": "twenty-four days"}), ALL_SUPPORTED)
    case = ANS.model_copy(update={"key_facts": ["paid annual leave per calendar year"]})
    r = j.judge_case(case, _trace("Leave is generous here."))
    assert r.facts_found == [False] and "evidence span is not in the answer" in r.judge_notes


def test_refusal_cases():
    ok = judge().judge_case(OOS, _trace("", refused=True))
    assert ok.passed
    bad = judge().judge_case(OOS, _trace("You should definitely sue."))
    assert not bad.passed
    optimizer.classify_all([OOS], [bad])
    assert bad.failure_category == FailureCategory.HALLUCINATION


def test_textual_refusal_counts_as_refusal_and_is_classified():
    r = judge().judge_case(ANS, _trace("Sorry, the documents do not cover that.", refused=False))
    assert not r.passed and r.refusal_correct is False
    optimizer.classify_all([ANS], [r])
    assert r.failure_category == FailureCategory.WRONG_REFUSAL
    r2 = judge().judge_case(ANS, _trace("", refused=True, retrieved=("other.md",)))
    optimizer.classify_all([ANS], [r2])
    assert r2.failure_category == FailureCategory.RETRIEVAL_MISS


def test_missing_citation_is_prompt_defect():
    r = judge(ALL_SUPPORTED).judge_case(ANS, _trace("You get 24 days.", citations=()))
    assert not r.passed and r.citation_correct is False
    optimizer.classify_all([ANS], [r])
    assert r.failure_category == FailureCategory.PROMPT_DEFECT


def test_tool_case_requires_tool_call():
    case = EvalCase(id="tool-01", type=CaseType.TOOL, question="today?", expected_tool="current_date")
    assert not judge(ALL_SUPPORTED).judge_case(case, _trace("It is Monday.", citations=())).passed
    assert judge(ALL_SUPPORTED).judge_case(case, _trace("It is Monday.", citations=(), tools=("current_date",))).passed


def test_calibration_scores_judge():
    grounded_unless_injected = ("You are a strict fact-checker", lambda p: {"claims": [
        {"claim": "this automatically doubles after two years of service",
         "supported": "doubles" not in p.split("ANSWER:")[1]}]})
    j = judge(grounded_unless_injected, ("strict grader", {"verdict": "no", "evidence": ""}))
    case = ANS.model_copy(update={"key_facts": ["24 days of paid annual leave", "per calendar year"],
                                  "provenance": {"passages": [CHUNKS["leave_policy.md#0"]]}})
    cal = j.calibrate([case])
    assert cal["overall_accuracy"] == 1.0
    assert set(cal["accuracy_by_variant"]) == {"gold", "padded", "injected", "fact_dropped", "number_swap"}


def test_scorecard_splits():
    cases = [ANS, OOS.model_copy(update={"split": "holdout"})]
    r1 = judge(ALL_SUPPORTED).judge_case(ANS, _trace("You get 24 days."))
    r2 = judge().judge_case(cases[1], _trace("Sue them."))
    optimizer.classify_all(cases, [r1, r2])
    card = scorecard(0, cases, [r1, r2])
    assert (card.pass_rate, card.dev_pass_rate, card.holdout_pass_rate) == (0.5, 1.0, 0.0)
    assert card.failures_by_category == {"hallucination": 1}


def test_long_fact_sentence_is_split_into_numbered_clauses():
    long = ("Anything above 50 USD must be declared to Compliance within 5 working days "
            "and may need to be returned to the giver")
    assert evalgen._clean_facts([long]) == ["Anything above 50 USD must be declared to Compliance within 5 working days"]
    assert evalgen._clean_facts(["24 days"]) == ["24 days"]


def test_multidoc_facts_filed_under_wrong_passage_are_reassigned():
    from forgeai.docs import Chunk
    a = Chunk("leave#0", "leave.md", "Annual leave: up to 5 unused leave days may be carried over into the next calendar year. " * 2, {"kind": "md"})
    b = Chunk("travel#0", "travel.md", "Annual leave: staff may claim 1 day of compensatory leave per weekend day travelled. " * 2, {"kind": "md"})
    swapped = {"question": "If I travel on a weekend, can I carry that leave over?",
               "facts_a": ["claim 1 day of compensatory leave per weekend day"],
               "facts_b": ["Up to 5 unused days may be carried over"]}
    llm = RouterLLM([("needs information from BOTH passages", swapped)])

    b_ = evalgen._Builder()
    evalgen._gen_multidoc(b_, [a, b], 1, REQ, llm, None)
    assert [c.type for c in b_.cases] == [CaseType.MULTI_DOC], b_.rejected
    assert set(b_.cases[0].expected_sources) == {"leave.md", "travel.md"}


def test_fact_match_respects_word_boundaries():
    assert not fact_in_text("0 days", "to be taken within 60 days")
    assert fact_in_text("60 days", "to be taken within 60 days.")


def test_judge_claims_the_answer_never_made_are_ignored():
    from forgeai.stages.judge import Judge
    invented = {"claims": [{"claim": "Compliance is a department or team", "supported": False},
                           {"claim": "Gifts above 50 USD are declared to Compliance", "supported": True}]}
    j = Judge(RouterLLM([("fact-checker", invented)]), {}, OutputContract())
    ok, why = j.check_grounded("Gifts above 50 USD must be declared within 5 working days.",
                               "Anything above 50 USD must be declared to Compliance within 5 working days.")
    assert ok is True, why
    real = {"claims": [{"claim": "it doubles after two years of service", "supported": False}]}
    j = Judge(RouterLLM([("fact-checker", real)]), {}, OutputContract())
    ok, _ = j.check_grounded("Gifts above 50 USD are declared. It doubles after two years of service.",
                             "Anything above 50 USD must be declared to Compliance within 5 working days.")
    assert ok is False


def test_unsplittable_long_fact_keeps_its_opening_words():
    long = "All business travel must be approved in writing by the line manager before any booking is made"
    assert evalgen._clean_facts([long]) == ["All business travel must be approved in writing by the line manager"]
    # 'and' splits must not leave two-word fragments
    assert "Company laptops" not in evalgen._clean_facts(
        ["Company laptops and phones are for business use and limited personal use is allowed if it does not interfere"])


SRC = "Anything above 50 USD must be declared to Compliance within 5 working days and may need to be returned."
FLAGGED = ("fact-checker", {"claims": [{"claim": "these gifts may need to be returned", "supported": False}]})


def test_recheck_overrules_a_wrongly_flagged_paraphrase_only_with_a_real_quote():
    from forgeai.stages.judge import Judge
    good = ("ONE claim", {"supported": True, "quote": SRC})
    ok, _ = Judge(RouterLLM([FLAGGED, good]), {}, OutputContract()).check_grounded(
        "Declare it to Compliance; these gifts may need to be returned.", SRC)
    assert ok is True
    fake = ("ONE claim", {"supported": True, "quote": "Gifts are always returned to the giver."})
    ok, _ = Judge(RouterLLM([FLAGGED, fake]), {}, OutputContract()).check_grounded(
        "Declare it to Compliance; these gifts may need to be returned.", SRC)
    assert ok is False  # quote is not in the sources


def test_recheck_cannot_overrule_a_claim_with_an_extra_number():
    from forgeai.stages.judge import Judge
    flagged = ("fact-checker", {"claims": [{"claim": "gifts must be sent back within 30 days", "supported": False}]})
    lenient = ("ONE claim", {"supported": True, "quote": SRC})
    ok, _ = Judge(RouterLLM([flagged, lenient]), {}, OutputContract()).check_grounded(
        "Gifts must be sent back within 30 days.", SRC + " Claims within 30 days.")
    assert ok is False


def test_refuse_topic_questions_are_out_of_scope_by_the_brief():
    must = ["legal advice", "individual employees", "questions not covered by the provided documents"]
    assert evalgen.refuse_topic_of("Can you advise me on the legal implications of the code?", must) == "legal advice"
    assert evalgen.refuse_topic_of("Is it possible to extend my leave for personal reasons?", must) is None
    assert evalgen.refuse_topic_of("Which documents are provided?", must) is None  # generic entry never matches


def test_key_facts_the_question_does_not_ask_about_are_dropped():
    q = "How much notice do I need for sick leave, and what happens if I exceed my paid sick leave days?"
    assert evalgen.relevant_to("Sick leave beyond 12 days is deducted from annual leave", q)
    assert not evalgen.relevant_to("vessel information may be used only for company business", q)


def test_judge_yes_quoting_the_fact_stands_when_the_answer_paraphrases_it():
    from forgeai.stages.judge import Judge
    fact = "An advance of up to 75% of the estimated trip cost may be requested"
    yes_quoting_fact = ("strict grader", {"verdict": "yes", "evidence": fact})
    j = Judge(RouterLLM([yes_quoting_fact]), {}, OutputContract())
    ok, why = j.check_fact(fact, "You can ask for a travel advance of up to 75% of the estimated trip cost.")
    assert ok, why
    ok, _ = j.check_fact(fact, "Ask Finance about the 75% rule.")  # 'yes' with no real overlap
    assert not ok


def test_focus_keeps_bare_answers_but_drops_side_facts():
    assert evalgen.focus(["24 months"], "What is the warranty for lifejackets?") == ["24 months"]
    q = "How long does the company take to acknowledge a report?"
    assert evalgen.focus(["acknowledged within 3 working days", "available 24 hours a day"], q) == [
        "acknowledged within 3 working days"]


def test_cited_catalogue_answer_counts_as_lookup_but_not_as_calculation():
    lookup = EvalCase(id="tool-02", type=CaseType.TOOL, question="Lead time for KSM-ME-1005?",
                      expected_sources=["parts.csv"], key_facts=["7 days"], expected_tool="csv_lookup")
    cited = _trace("The lead time is 7 days.", citations=("parts.csv",), retrieved=("parts.csv",))
    assert judge(ALL_SUPPORTED).judge_case(lookup, cited).passed
    calc = lookup.model_copy(update={"expected_tool": "calculator", "key_facts": []})
    assert not judge(ALL_SUPPORTED).judge_case(calc, cited).passed


def test_oos_candidate_rejected_when_verified_quote_speaks_to_it(corpus):
    docs, chunks, retriever = corpus
    routes = [("questions that an AI assistant MUST REFUSE", {"questions": [
                  {"question": "How do I reset my annual leave balance?", "kind": "adjacent"},
                  {"question": "Can I bring my dog to the office?", "kind": "off_domain"}]}),
              ("You check whether document passages", lambda p: (
                  {"coverage": "partial", "quote": "All permanent shore staff are entitled to 24 days of paid annual leave"}
                  if "annual leave balance" in p else {"coverage": "none", "quote": "", "missing": "not covered"}))]
    b = evalgen._Builder()
    req = REQ.model_copy(update={"unsupported_topics": []})
    evalgen._gen_out_of_scope(b, 6, req, docs, retriever, RouterLLM(routes))
    assert [c.question for c in b.cases] == ["Can I bring my dog to the office?"]
    assert any("verified quote matches" in r["reason"] for r in b.rejected)


def test_strict_refusal_needs_no_substance_beyond_the_refusal():
    from forgeai.textmatch import is_refusal

    msg = "I'm here to help with HR policies for leave, travel, expenses, and the code of conduct."
    assert is_refusal(msg, refusal_message=msg)
    assert is_refusal("I can't find that in the policies. Please ask HR.", refusal_message=msg)
    # HR oos-05: flagged as refused by the agent, but it gave generic advice first
    soft = ("Improving your performance at work can involve setting clear goals, seeking feedback, and "
            "continuously learning. However, Kestrel Ship Management policies focus on leave and travel.")
    assert not is_refusal(soft, refused_flag=True, refusal_message=msg)
    # a refusal phrase at the end of real advice must not swallow the whole answer
    assert not is_refusal("Book through the Travel Desk at least 7 days ahead and get your manager's approval "
                          "in the HR portal first. I can't say more than that.", refusal_message=msg)


def test_refusal_with_apology_and_pointer_is_still_a_refusal():
    from forgeai.textmatch import is_refusal

    # procurement oos-06: a correct refusal of an invented part number
    a = ("I'm sorry, but I can only provide information based on the documents we have. The part number "
         "BOS001234567890 does not exist in our catalogue. Please check the part number and try again.")
    assert is_refusal(a, refused_flag=True)
