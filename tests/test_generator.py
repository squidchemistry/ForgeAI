import json
from pathlib import Path

from forgeai import pipeline
from forgeai.config import Settings
from forgeai.docs import Document, load_documents
from forgeai.llm import ScriptedLLM
from forgeai.prompt_sections import parse_sections, render_sections
from forgeai.runtime import load_definition
from forgeai.schemas import ClarifyingQA, Requirements
from forgeai.stages import generator
from forgeai.tools import REGISTRY, trigger_hits

ROOT = Path(__file__).resolve().parents[1]
SMOKE_DOCS = ROOT / "examples" / "smoke" / "docs"


def _doc(doc_id, kind, text, rows=None):
    return Document(doc_id, Path(doc_id), kind, text, rows=rows)


CSV_DOC = _doc("catalogue.csv", "csv", "part_no: A1; name: Fuel filter\n" * 400,
               rows=[{"part_no": "A1", "name": "Fuel filter", "unit_price": "12.5"}])
PDF_DOC = _doc("supplier_terms.pdf", "pdf", "Minimum order value is 500 USD. " * 50)

PROCUREMENT = Requirements(
    agent_name="spares", brief="Given a part name it should find the part in our spares catalogue and work out order totals for a quantity.",
    scope="Spares procurement help for superintendents.", audience="superintendents", tone="precise",
    must_answer=["part price and stock", "order totals", "supplier terms"], must_refuse=["legal advice"],
    clarifications=[ClarifyingQA(question="Need live data?", answer="No", assumed=True)],
)
HR = Requirements(
    agent_name="hr", brief="I need an assistant that answers HR policy questions for shore staff.",
    scope="HR policy answers.", audience="shore staff", tone="friendly", must_answer=["annual leave"],
    must_refuse=["legal advice"], unsupported_topics=["per-diem rates"],
)


def _decisions(**needed):
    return {"decisions": [
        {"tool": n, "needed": n in needed, "quote": needed.get(n, ""), "reason": f"because {n}"} for n in REGISTRY
    ]}


# ---------------------------------------------------------------- retrieval heuristics


def test_choose_retrieval_tabular_vs_prose():
    _, r_csv, why = generator.choose_retrieval([CSV_DOC, PDF_DOC])
    assert r_csv.bm25_weight == 0.7 and any("tabular" in w for w in why)
    c, r_prose, _ = generator.choose_retrieval(load_documents(SMOKE_DOCS))
    assert r_prose.bm25_weight == 0.4 and c.chunk_size == 500


# ---------------------------------------------------------------- tool selection


def test_procurement_gets_csv_and_calculator_not_weather():
    llm = ScriptedLLM([_decisions(
        csv_lookup="find the part in our spares catalogue",
        calculator="work out order totals for a quantity",
        weather="check the sea weather before ordering",  # fabricated need
    )])
    attached, log = generator.select_tools(PROCUREMENT, [CSV_DOC, PDF_DOC], llm)
    assert sorted(t.name for t in attached) == ["calculator", "csv_lookup"]
    weather = next(e for e in log if e["tool"] == "weather")
    assert "quote not found" in weather["verdict"]


def test_hr_gets_no_weather_even_if_llm_insists():
    llm = ScriptedLLM([_decisions(
        weather="answers HR policy questions",       # real quote, irrelevant to the tool
        current_date="answers HR policy questions",
    )])
    attached, log = generator.select_tools(HR, load_documents(SMOKE_DOCS), llm)
    assert attached == []
    assert all("does not mention" in e["verdict"] for e in log if e["llm_needed"])


def test_csv_lookup_rejected_without_csv():
    llm = ScriptedLLM([_decisions(csv_lookup="find the part in our spares catalogue")])
    attached, log = generator.select_tools(PROCUREMENT, [PDF_DOC], llm)
    assert attached == []
    assert "corpus gate" in next(e for e in log if e["tool"] == "csv_lookup")["verdict"]


def test_tool_selection_failure_attaches_nothing():
    attached, log = generator.select_tools(PROCUREMENT, [CSV_DOC], ScriptedLLM(["x", "x", "x"]))
    assert attached == [] and all("failed" in e["verdict"] for e in log)


def test_trigger_hits_whole_words():
    cal = REGISTRY["current_date"]
    assert trigger_hits(cal, "please update the record") == []
    assert trigger_hits(cal, "what is the expiry date") == ["date", "expiry"]


# ---------------------------------------------------------------- prompt


def test_prompt_sections_roundtrip_and_gaps_present():
    persona = generator.default_persona(HR)
    prompt = generator.build_system_prompt(HR, persona, [])
    sections = parse_sections(prompt)
    assert list(sections)[:3] == ["ROLE", "AUDIENCE", "SCOPE"]
    assert "TOOLS" not in sections
    assert "per-diem rates" in sections["GROUNDING"]
    assert render_sections(sections) == prompt


def test_persona_fallback_on_bad_output():
    p, from_llm = generator.write_persona(HR, ScriptedLLM(["x", "x", "x"]))
    assert not from_llm and p.refusal_message


# ---------------------------------------------------------------- pipeline wiring


def test_pipeline_end_to_end_through_generator(tmp_path, monkeypatch):
    llm = ScriptedLLM([
        {"questions": [{"question": "Who uses it?", "default_answer": "all shore staff"}]},
        {"agent_name": "Leave Helper", "scope": "Answers leave questions.", "audience": "shore staff",
         "tone": "friendly", "must_answer": ["sick leave", "parental leave"], "must_refuse": ["legal advice"]},
        {"coverage": "full", "quote": "Staff may take up to 10 days of paid sick leave per year."},
        {"coverage": "none", "quote": "", "missing": "no parental leave policy"},
        _decisions(weather="Answers leave questions"),
        {"role": "You are a friendly HR helper.", "style": ["Be brief."], "answering_guidance": ["Name the policy."],
         "refusal_message": "I can only help with shore-staff leave policy questions."},
    ], role="factory")
    monkeypatch.setattr(pipeline, "make_llm", lambda s, role, usage=None: llm)
    monkeypatch.setattr(pipeline, "make_embedder", lambda s: None)
    monkeypatch.setattr(pipeline, "resolve_models", lambda s: [])
    brief = tmp_path / "brief.txt"
    brief.write_text("Assistant for leave questions, including parental leave.", encoding="utf-8")
    out = tmp_path / "run"

    pipeline.build(brief, SMOKE_DOCS, out, Settings(cache_dir=tmp_path / "cache"), auto=True)

    req = json.loads((out / "requirements.json").read_text(encoding="utf-8"))
    assert req["must_answer"] == ["sick leave"] and "parental leave" in req["unsupported_topics"]
    assert req["clarifications"][0]["assumed"] is True
    definition, docs_dir = load_definition(out / "agent.json")
    assert definition.name == "leave-helper" and definition.tools == []
    assert "parental leave" in parse_sections(definition.system_prompt)["GROUNDING"]
    assert docs_dir == SMOKE_DOCS.resolve()
    assert not llm.responses  # every scripted call consumed
    # later stages ran on an exhausted model and degraded gracefully instead of crashing
    for name in ("evals.json", "judge_calibration.json", "scorecards.json", "results/iter_0.json", "run_notes.json"):
        assert (out / name).exists(), name


def test_guidance_pointing_at_unsupported_topic_is_dropped():
    from forgeai.stages.generator import points_at_gap

    gaps = ["per-diem allowances"]
    assert points_at_gap("For travel claims, refer to the sections on per-diem allowances.", gaps)
    assert not points_at_gap("Do not answer questions on per-diem allowances.", gaps)
    assert not points_at_gap("State the policy name the answer comes from.", gaps)


def test_tool_quote_is_judged_with_the_sentence_before_it():
    row = {"software_id": "SW-1", "licence_cost_inr_per_year": "100", "install_lead_time_days": "2"}
    docs = [Document(doc_id="software.csv", path=Path("software.csv"), kind="csv", text="x", rows=[row])]
    extra = generator._csv_terms(docs)
    assert "licence" in extra and "install" in extra and "days" not in extra
    text = generator._norm("People ask what a software licence costs per year. So it should look those up.")
    ctx = generator._quote_context(generator._norm("it should look those up"), text)
    assert trigger_hits(REGISTRY["csv_lookup"], ctx, extra)
