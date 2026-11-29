from pathlib import Path

from forgeai.docs import Chunk, corpus_digest, extract_headings, load_documents
from forgeai.llm import ScriptedLLM
from forgeai.retrieval import Retriever
from forgeai.schemas import ClarifyingQA, Requirements
from forgeai.stages import groundability, intake

SMOKE_DOCS = Path(__file__).resolve().parents[1] / "examples" / "smoke" / "docs"


# ---------------------------------------------------------------- intake


def test_ask_questions_capped_and_deduped():
    qs = [{"question": f"Question {i}?", "default_answer": "x"} for i in range(8)]
    qs.insert(1, {"question": "question 0?", "default_answer": "dup"})
    llm = ScriptedLLM([{"questions": qs}])
    out = intake.ask_questions("brief", load_documents(SMOKE_DOCS), llm)
    assert len(out) == intake.MAX_QUESTIONS
    assert len({q.question.lower() for q in out}) == len(out)


def test_ask_questions_survives_llm_failure():
    llm = ScriptedLLM(["junk", "junk", "junk"])
    assert intake.ask_questions("brief", load_documents(SMOKE_DOCS), llm) == []


def test_collect_answers_auto_vs_human():
    qs = [intake.ProposedQuestion(question="Who?", default_answer="shore staff"),
          intake.ProposedQuestion(question="Tone?", default_answer="formal")]
    auto = intake.collect_answers(qs, None)
    assert all(a.assumed for a in auto) and auto[0].answer == "shore staff"
    mixed = intake.collect_answers(qs, lambda q, i: "managers" if i == 0 else "")
    assert (mixed[0].answer, mixed[0].assumed) == ("managers", False)
    assert (mixed[1].answer, mixed[1].assumed) == ("formal", True)


def test_finalize_cleans_and_fails_closed():
    draft = intake.RequirementsDraft(
        agent_name="HR Policy Assistant!",
        scope="s", audience="a", tone="t",
        must_answer=["Annual leave", "annual leave.", "Legal advice", "  "],
        must_refuse=["legal advice"],
    )
    req = intake.finalize("brief", draft, [ClarifyingQA(question="q", answer="a", assumed=True)])
    assert req.agent_name == "hr-policy-assistant"
    assert req.must_answer == ["Annual leave"]
    assert "legal advice" in req.must_refuse and intake.GENERIC_REFUSAL in req.must_refuse
    assert any("both answer and refuse" in a for a in req.assumptions)
    assert any("Assumed answer" in a for a in req.assumptions)


def test_corpus_digest_respects_budget(tmp_path):
    for i in range(30):
        (tmp_path / f"doc{i}.md").write_text("# Title\n\n" + "text " * 500, encoding="utf-8")
    assert len(corpus_digest(load_documents(tmp_path), max_chars=3000)) <= 3000 + 20


def test_extract_headings():
    text = "# Leave Policy\nbody text here.\n2.1 Carry Over Rules\nSICK LEAVE\nnormal sentence."
    assert extract_headings(text) == ["Leave Policy", "2.1 Carry Over Rules", "SICK LEAVE"]


# ---------------------------------------------------------------- groundability


def _req(topics):
    return Requirements(agent_name="x", brief="b", scope="s", audience="a", tone="t",
                        must_answer=topics, must_refuse=["legal advice"])


def _retriever():
    return Retriever(load_documents_chunks())


def load_documents_chunks():
    from forgeai.docs import chunk_documents
    return chunk_documents(load_documents(SMOKE_DOCS), 300, 0)


def test_quote_verification_catches_fabricated_quote():
    hits = _retriever().search("sick leave medical certificate", 3)
    assert groundability.quote_in_passages("A medical certificate is required for absences longer than 2 consecutive days", hits)
    assert not groundability.quote_in_passages("Employees receive 30 days of paid parental leave", hits)


def test_groundability_moves_gaps_to_refuse():
    llm = ScriptedLLM([
        # sick leave: genuinely covered
        {"coverage": "full", "quote": "Staff may take up to 10 days of paid sick leave per year."},
        # parental leave: model LIES that it's covered with a fake quote
        {"coverage": "full", "quote": "Parents receive 16 weeks of paid parental leave."},
        # carry-over: pedantic 'partial' on a covered topic -> keep it, no refusal rule
        {"coverage": "partial", "quote": "Up to 5 unused days may be carried over into the next calendar year.",
         "missing": "The passages do not cover all aspects of carry-over"},
        # per-diem: 'partial' with a real but neighbouring quote; topic terms absent -> gap
        {"coverage": "partial", "quote": "Up to 5 unused days may be carried over into the next calendar year.",
         "missing": "Information about per-diem allowances is missing."},
    ])
    req = groundability.run(_req(["sick leave", "parental leave", "leave carry-over", "per-diem allowances"]),
                            _retriever(), llm)
    assert req.must_answer == ["sick leave", "leave carry-over"]
    assert req.unsupported_topics == ["parental leave", "per-diem allowances"]
    assert any(r.topic == "parental leave" and "quote was not found" in r.note for r in req.groundability)
    assert any(r.topic == "per-diem allowances" and "barely appear" in r.note for r in req.groundability)
    assert not any("carry-over" in t for t in req.must_refuse)
    assert any(t.startswith("parental leave") for t in req.must_refuse)


def test_groundability_llm_failure_fails_closed():
    llm = ScriptedLLM(["bad", "bad", "bad"])
    req = groundability.run(_req(["sick leave"]), _retriever(), llm)
    assert req.must_answer == [] and req.unsupported_topics == ["sick leave"]
    assert any("WARNING" in a for a in req.assumptions)


def test_groundability_unrelated_topic_is_unsupported():
    r = Retriever([Chunk("a#0", "a", "zebra crossings are striped")])
    llm = ScriptedLLM([{"coverage": "none", "quote": "", "missing": "everything"}])
    record, missing = groundability.check_topic("quantum chromodynamics", r, llm)
    assert record.supported is False and record.llm_verdict is False and missing == ""
    assert record.best_coverage == 0.0


def test_refuse_entry_inside_an_answer_topic_becomes_the_banned_action():
    draft = intake.RequirementsDraft(agent_name="it", scope="s", audience="a", tone="t",
                                     must_answer=["password policy", "VPN setup"], must_refuse=["passwords", "legal advice"])
    req = intake.finalize("brief", draft, [])
    assert "password policy" in req.must_answer
    assert "passwords" not in req.must_refuse
    assert "requests to share, reveal or collect anyone's passwords" in req.must_refuse
    assert "legal advice" in req.must_refuse
    assert any("overlaps answer topic 'password policy'" in a for a in req.assumptions)


HR_BRIEF = ("I need an assistant that answers HR policy questions for our shore staff - leave, travel and expense "
            "claims, health insurance cover, and the code of conduct. It should be friendly but precise, always say "
            "which policy the answer comes from, and never give legal advice or discuss individual employees.")


def test_brief_topics_reads_the_enumerated_topics_only():
    from forgeai.stages.intake import brief_topics

    assert brief_topics(HR_BRIEF) == ["leave", "travel and expense claims", "health insurance cover", "code of conduct"]
    it = ("Build a helpdesk assistant for Marlowe Freight employees. It should answer IT questions about passwords "
          "and account lockouts, VPN and working from home, requesting software, and getting laptops repaired. Keep "
          "answers short and practical, and never ask for or reveal anyone's password.")
    assert brief_topics(it) == ["passwords and account lockouts", "vpn and working from home", "requesting software",
                                "getting laptops repaired"]
    assert brief_topics("Answer questions about our leave policy. Be friendly.") == []


def test_topic_dropped_by_intake_is_restored_first():
    from forgeai.stages.intake import ensure_brief_topics

    # the real draft from a failed HR build: document headings, no health insurance
    draft = ["annual leave", "sick leave", "family leave", "public holidays", "leave encashment", "leave policy",
             "code of conduct", "travel approval", "travel class", "hotel limits", "meals allowance", "submitting claims",
             "non-reimbursable expenses", "confidentiality", "anti-harassment", "speaking up", "alcohol and drugs"]
    notes = []
    out = ensure_brief_topics(HR_BRIEF, draft, ["legal advice"], notes)
    assert out[0] == "health insurance cover" and "health insurance cover" in out[:12]
    assert any("health insurance cover" in n for n in notes) and sorted(out[1:]) == sorted(draft)
    assert out.index("travel approval") < out.index("confidentiality")  # brief-related topics before the rest
    # a topic already present, or already refused, is not added again
    assert ensure_brief_topics(HR_BRIEF, draft + ["health insurance"], ["legal advice"], []).count("health insurance cover") == 0
