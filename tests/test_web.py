"""Web UI backend: read endpoints against the committed demo runs, safety checks, job handling."""

import shutil
import time
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from forgeai.config import Settings  # noqa: E402
from forgeai.web.app import create_app  # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / "runs"


@pytest.fixture
def client(tmp_path):
    root = tmp_path / "runs"
    shutil.copytree(RUNS / "hr", root / "hr")
    shutil.copytree(RUNS.parent / "demos" / "hr" / "docs", tmp_path / "demos" / "hr" / "docs")  # agent.json points here
    (root / "_scratch").mkdir()
    settings = Settings(ollama_url="http://127.0.0.1:9")  # nothing listens: model calls must fail cleanly
    return TestClient(create_app(root, settings)), root


def test_lists_and_details_a_run(client):
    c, _ = client
    runs = c.get("/api/runs").json()
    assert [r["id"] for r in runs] == ["hr"]
    r = runs[0]
    assert r["finished"] and r["holdout_total"] > 0 and "health insurance cover" in r["gaps"]
    d = c.get("/api/run", params={"id": "hr"}).json()
    assert d["cases"] and all("question" in x for x in d["cases"])
    assert d["report"].startswith("# ForgeAI report")
    assert d["scorecards"][0]["iteration"] == 0


def test_refuses_paths_outside_runs(client):
    c, _ = client
    for bad in ["../tests", "..\\tests", "/etc", "nope"]:
        assert c.get("/api/run", params={"id": bad}).status_code == 404
    assert c.get("/api/regression", params={"id": "hr", "name": "../report.md"}).status_code == 404


def test_health_and_chat_fail_cleanly_without_models(client):
    c, _ = client
    assert c.get("/api/health").json() == {"ok": False, "ollama": False, "models": {}, "read_only": False}
    assert c.post("/api/chat", json={"run": "hr", "question": "How many leave days?"}).status_code == 503


def test_chat_says_so_when_the_runs_documents_are_missing(tmp_path):
    root = tmp_path / "runs"
    shutil.copytree(RUNS / "hr", root / "hr")  # docs folder deliberately not copied
    c = TestClient(create_app(root, Settings(ollama_url="http://127.0.0.1:9")))
    r = c.post("/api/chat", json={"run": "hr", "question": "How many leave days?"})
    assert r.status_code == 409 and "Docs folder not found" in r.json()["detail"]


def test_build_validates_input_and_runs_one_job_at_a_time(client, monkeypatch):
    c, root = client
    files = [("files", ("notes.exe", b"x", "application/octet-stream"))]
    assert c.post("/api/build", data={"name": "../evil", "brief": "x" * 30}, files=files).status_code == 400
    assert c.post("/api/build", data={"name": "ok", "brief": "x" * 30}, files=files).status_code == 400  # unsupported type

    from forgeai import pipeline

    def slow_build(brief, docs, out, settings, **kw):
        pipeline.log("fake build started")
        time.sleep(0.5)

    monkeypatch.setattr(pipeline, "build", slow_build)
    ok = [("files", ("policy.md", b"# Policy\n\nStaff get 24 days.", "text/markdown"))]
    job = c.post("/api/build", data={"name": "demo1", "brief": "An assistant for leave questions."}, files=ok).json()
    assert job["status"] == "running"
    busy = c.post("/api/build", data={"name": "demo2", "brief": "An assistant for leave questions."}, files=ok)
    assert busy.status_code == 409
    for _ in range(50):
        view = c.get("/api/job", params={"id": job["id"]}).json()
        if view["status"] != "running":
            break
        time.sleep(0.05)
    assert view["status"] == "done" and any("fake build started" in line for line in view["lines"])
    assert (root / "_scratch" / "ui" / "demo1" / "inputs" / "docs" / "policy.md").exists()


def test_serves_the_page(client):
    c, _ = client
    page = c.get("/")
    assert page.status_code == 200 and "<title>ForgeAI</title>" in page.text
    assert c.get("/static/app.js").status_code == 200


def test_regress_accepts_changed_documents(client, monkeypatch):
    c, root = client
    bad = [("files", ("notes.exe", b"x", "application/octet-stream"))]
    assert c.post("/api/regress", data={"run": "hr"}, files=bad).status_code == 400
    assert c.post("/api/regress", data={"run": "../tests"}).status_code == 404

    from forgeai import regress

    seen = {}

    def fake_run(run_dir, settings, *, docs_dir=None, embedder=None, log=print, **kw):
        seen["docs"] = docs_dir
        log("fake regress")
        return run_dir / "regression" / "x.md", {"fixed": [], "regressed": ["ans-07"], "gate_failed": False}

    monkeypatch.setattr(regress, "run", fake_run)
    ok = [("files", ("leave_policy.md", b"# Leave\n\nStaff get 26 days.", "text/markdown"))]
    job = c.post("/api/regress", data={"run": "hr"}, files=ok).json()
    for _ in range(50):
        view = c.get("/api/job", params={"id": job["id"]}).json()
        if view["status"] != "running":
            break
        time.sleep(0.05)
    assert view["status"] == "done" and view["result"]["gate_failed"] is False
    assert seen["docs"].parent.parent == root / "_scratch" / "ui" / "regress"
    assert (seen["docs"] / "leave_policy.md").exists()


def test_read_only_mode_for_public_hosting(tmp_path):
    root = tmp_path / "runs"
    shutil.copytree(RUNS / "hr", root / "hr")
    shutil.copytree(RUNS / "hr", root / "_scratch" / "mine")
    c = TestClient(create_app(root, Settings(ollama_url="http://127.0.0.1:9"), read_only=True))
    assert c.get("/api/health").json()["read_only"] is True
    assert [r["id"] for r in c.get("/api/runs").json()] == ["hr"]  # scratch builds stay private
    ok = [("files", ("policy.md", b"# Policy", "text/markdown"))]
    assert c.post("/api/build", data={"name": "x", "brief": "An assistant for leave questions."}, files=ok).status_code == 403
    assert c.post("/api/regress", data={"run": "hr"}).status_code == 403
    assert c.post("/api/chat", json={"run": "hr", "question": "x" * 501}).status_code == 400
    r = c.post("/api/chat", json={"run": "hr", "question": "How many leave days?"})
    assert r.status_code in (409, 503) and "127.0.0.1" not in r.text  # never echo the model server's address


def test_chat_gate_limits_concurrency_and_rate():
    from forgeai.web.app import ChatGate

    now = [0.0]
    g = ChatGate(per_minute=2, clock=lambda: now[0])
    assert g.enter() is None and "another visitor" in g.enter()
    g.leave()
    assert g.enter() is None
    g.leave()
    assert "many questions" in g.enter()
    now[0] = 61
    assert g.enter() is None
