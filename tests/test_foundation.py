import json
from pathlib import Path

import pytest

from forgeai.docs import Document, chunk_documents, chunk_text, load_documents
from forgeai.llm import LLMError, ScriptedLLM
from forgeai.retrieval import Retriever
from forgeai.runtime import build_agent
from forgeai.schemas import AgentDefinition, AgentResponse
from forgeai.tools import REGISTRY, ToolContext, ToolError, safe_eval

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "examples" / "smoke"


# ---------------------------------------------------------------- docs


def test_chunk_text_respects_size_and_overlap():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(10))
    chunks = chunk_text(text, size=400, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 400 + 60 + 2 for c in chunks)
    assert chunks[1][:20] in chunks[0]  # overlap carried from previous chunk


def test_csv_rows_never_split(tmp_path):
    (tmp_path / "parts.csv").write_text(
        "part_no,name,price\n" + "\n".join(f"P{i:03d},Gasket type {i},{i * 1.5}" for i in range(50)), encoding="utf-8"
    )
    docs = load_documents(tmp_path)
    chunks = chunk_documents(docs, 300, 0)
    body_lines = [ln for c in chunks for ln in c.text.splitlines()[1:]]
    assert len(body_lines) == 50
    assert all(ln.startswith("part_no: P") for ln in body_lines)


# ---------------------------------------------------------------- retrieval


def test_bm25_retrieval_finds_relevant_chunk():
    docs = load_documents(SMOKE / "docs")
    r = Retriever(chunk_documents(docs, 300, 0))
    hits = r.search("medical certificate sick leave", top_k=1)
    assert "medical certificate" in hits[0].chunk.text
    assert hits[0].coverage > 0.5


def test_bm25_works_on_two_chunk_corpus():
    from forgeai.docs import Chunk

    r = Retriever([Chunk("a#0", "a", "annual leave is 24 days"), Chunk("b#0", "b", "sick leave needs a certificate")])
    hits = r.search("sick leave certificate", top_k=2)
    assert hits and hits[0].chunk.doc_id == "b"
    assert all(h.score >= 0 for h in hits)


# ---------------------------------------------------------------- tools


def test_calculator():
    assert safe_eval("12 * 4.5 + 3") == 57.0
    assert safe_eval("round(10 / 3, 2)") == 3.33
    with pytest.raises(ToolError):
        safe_eval("__import__('os')")
    with pytest.raises(ToolError):
        safe_eval("1/0")


def test_csv_lookup_and_gate(tmp_path):
    (tmp_path / "c.csv").write_text("part_no,name\nA1,Fuel filter\nB2,Oil seal\n", encoding="utf-8")
    docs = load_documents(tmp_path)
    tool = REGISTRY["csv_lookup"]
    assert tool.corpus_gate(docs)
    assert not tool.corpus_gate([Document("x.md", tmp_path / "x.md", "md", "hi")])
    out = json.loads(tool.run({"query": "seal"}, ToolContext(documents=docs)))
    assert out["rows"][0]["part_no"] == "B2"


# ---------------------------------------------------------------- runtime


def test_smoke_definition_is_valid():
    AgentDefinition.model_validate_json((SMOKE / "agent.json").read_text(encoding="utf-8"))


def test_runtime_drops_hallucinated_citation():
    llm = ScriptedLLM(
        [
            {
                "answer": "You get 24 days.",
                "citations": [{"doc_id": "leave_policy.md", "quote": "24 days"}, {"doc_id": "made_up.pdf"}],
                "refused": False,
            }
        ]
    )
    agent = build_agent(SMOKE / "agent.json", llm)
    trace = agent.answer("How many days of annual leave do I get?")
    assert [c.doc_id for c in trace.response.citations] == ["leave_policy.md"]
    assert any("made_up.pdf" in v for v in trace.contract_violations)


def test_runtime_retries_invalid_json_then_succeeds():
    llm = ScriptedLLM(["not json", {"answer": "x", "refused": True, "refusal_reason": "out of scope"}])
    trace = build_agent(SMOKE / "agent.json", llm).answer("What's the weather?")
    assert trace.response.refused
    assert trace.response.answer  # filled with refusal message
    assert len(llm.calls) == 2


def test_runtime_tool_loop(tmp_path):
    d = json.loads((SMOKE / "agent.json").read_text(encoding="utf-8"))
    d["docs_dir"] = str((SMOKE / "docs").resolve())
    d["tools"] = [{"name": "calculator", "reason": "leave arithmetic"}]
    p = tmp_path / "agent.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    llm = ScriptedLLM(
        [
            {"action": "tool", "tool": "calculator", "args": {"expression": "2 * 7"}},
            {
                "action": "answer",
                "answer": "By end of July you have accrued 14 days.",
                "citations": [{"doc_id": "leave_policy.md"}, {"doc_id": "tool:calculator"}],
            },
        ]
    )
    trace = build_agent(p, llm).answer("How much leave have I accrued after 7 months?")
    assert trace.tool_calls[0].result and '"result": 14' in trace.tool_calls[0].result
    assert {c.doc_id for c in trace.response.citations} == {"leave_policy.md", "tool:calculator"}


def test_runtime_survives_llm_failure():
    llm = ScriptedLLM(["bad", "bad", "bad"])
    trace = build_agent(SMOKE / "agent.json", llm).answer("anything")
    assert trace.error and trace.response.refused


def test_post_retries_transient_tunnel_errors(monkeypatch):
    import httpx

    from forgeai import llm as llm_mod

    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    codes = iter([524, 502, 200])
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(next(codes), json={})))
    assert llm_mod._post_with_retry(client, "http://x/api/chat", {}).status_code == 200
    codes = iter([400])
    assert llm_mod._post_with_retry(client, "http://x/api/chat", {}).status_code == 400  # not retried


def test_scripted_llm_exhaustion_raises():
    with pytest.raises(LLMError):
        ScriptedLLM([]).complete_json([{"role": "user", "content": "x"}], AgentResponse)


def test_citation_ids_are_resolved_tolerantly():
    from forgeai.docs import Chunk
    from forgeai.retrieval import Hit
    from forgeai.runtime import resolve_citation

    hits = [Hit(Chunk("leave_policy.md#0", "leave_policy.md", "x", {}), 1.0, 1.0, 1.0, 1.0),
            Hit(Chunk("travel.md#2", "travel.md", "y", {}), 0.5, 0.5, 0.5, 0.5)]
    allowed = {"leave_policy.md", "travel.md"}
    assert resolve_citation("[leave_policy.md]", allowed, hits) == "leave_policy.md"
    assert resolve_citation("Leave_Policy", allowed, hits) == "leave_policy.md"
    assert resolve_citation("docs/travel.md#2", allowed, hits) == "travel.md"
    assert resolve_citation("(2)", allowed, hits) == "travel.md"
    assert resolve_citation("code_of_conduct.md", allowed, hits) is None


def test_stemming_matches_word_forms_consistently():
    from forgeai.retrieval import tokenize
    for a, b in [("installation", "install"), ("times", "time"), ("licences", "licence"), ("boxes", "box"), ("uses", "use")]:
        assert tokenize(a) == tokenize(b), (a, b)
    assert tokenize("2026 class") == ["2026", "class"]
