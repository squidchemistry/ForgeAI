"""FastAPI backend for the local UI.

Read side: every run directory under runs/ (committed demos and scratch runs)
is browsable - scorecards, optimizer change log, guard decisions, every eval
case with the agent's answer and the grader's notes, and the report.
Write side: chat with any produced agent, start a build from an uploaded brief
and documents, or run a regression check. Builds and regression checks are GPU
work, so one job runs at a time and its progress lines are streamed to the page.

Binds to 127.0.0.1 by default: the server can start model jobs and reads local files.

Read-only mode (`forge ui --read-only`, or FORGE_READ_ONLY=1) is for public hosting:
builds and regression checks are refused, chat runs one question at a time with a
rate limit, and error messages never echo the model server's address.
"""

from __future__ import annotations

import json
import re
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import pipeline, regress
from ..config import Settings, load_settings
from ..docs import SUPPORTED
from ..llm import LLMError, OllamaEmbedder, make_llm
from ..runtime import Agent, build_agent

STATIC = Path(__file__).with_name("static")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,48}$")


# --------------------------------------------------------------------------- #
# Run directory helpers (pure, unit-tested)
# --------------------------------------------------------------------------- #


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def list_runs(root: Path) -> list[dict]:
    """Every directory under `root` that holds a finished or partial build."""
    out = []
    for agent_file in sorted(root.rglob("agent.json")):
        d = agent_file.parent
        if "regression" in d.parts or "inputs" in d.parts:
            continue
        out.append(run_summary(root, d))
    out.sort(key=lambda r: (r["scratch"], r["id"]))
    return out


def run_summary(root: Path, d: Path) -> dict:
    run_id = d.relative_to(root).as_posix()
    agent = _read_json(d / "agent.json", {})
    cards = _read_json(d / "scorecards.json", []) or []
    req = _read_json(d / "requirements.json", {}) or {}
    evals = _read_json(d / "evals.json", {}) or {}
    first = cards[0] if cards else None
    final = next((c for c in reversed(cards) if c.get("accepted") is not False), first)
    final_results = _read_json(d / "results" / "final.json", []) or []
    split = {c["id"]: c.get("split") for c in evals.get("cases", [])}
    hold = [r for r in final_results if split.get(r["case_id"]) == "holdout"]
    return {
        "id": run_id,
        "scratch": run_id.startswith("_"),
        "name": agent.get("name", d.name),
        "description": agent.get("description", ""),
        "finished": (d / "report.md").exists(),
        "version": (agent.get("metadata") or {}).get("version", "v0"),
        "tools": [t["name"] for t in agent.get("tools", [])],
        "gaps": req.get("unsupported_topics", []),
        "n_cases": len(evals.get("cases", [])),
        "baseline": first["pass_rate"] if first else None,
        "final": final["pass_rate"] if final else None,
        "holdout_passed": sum(r["passed"] for r in hold),
        "holdout_total": len(hold),
        "modified": (d / "agent.json").stat().st_mtime,
    }


def run_detail(root: Path, d: Path) -> dict:
    evals = _read_json(d / "evals.json", {}) or {}
    final_results = {r["case_id"]: r for r in (_read_json(d / "results" / "final.json", []) or [])}
    cases = []
    for c in evals.get("cases", []):
        r = final_results.get(c["id"], {})
        trace = r.get("trace") or {}
        resp = trace.get("response") or {}
        cases.append({
            "id": c["id"], "type": c["type"], "split": c.get("split"), "question": c["question"],
            "key_facts": c.get("key_facts", []), "expected_sources": c.get("expected_sources", []),
            "should_refuse": c.get("should_refuse", False), "expected_tool": c.get("expected_tool"),
            "passed": r.get("passed"), "category": r.get("failure_category"), "judge_notes": r.get("judge_notes", ""),
            "answer": resp.get("answer", ""), "refused": resp.get("refused", False),
            "citations": [x.get("doc_id") for x in resp.get("citations", [])],
            "tools_called": [x.get("tool") for x in trace.get("tool_calls", [])],
        })
    agent = _read_json(d / "agent.json", {}) or {}
    return {
        "summary": run_summary(root, d),
        "requirements": _read_json(d / "requirements.json", {}),
        "agent": {k: agent.get(k) for k in ("name", "system_prompt", "chunking", "retrieval", "tools", "output_contract")}
                 | {"tool_decisions": (agent.get("metadata") or {}).get("tool_decisions", [])},
        "scorecards": _read_json(d / "scorecards.json", []),
        "changelog": _read_json(d / "changelog.json", []),
        "calibration": _read_json(d / "judge_calibration.json", {}),
        "usage": _read_json(d / "usage.json", {}),
        "notes": _read_json(d / "run_notes.json", []),
        "eval_notes": evals.get("notes", []),
        "rejected": evals.get("rejected", []),
        "cases": cases,
        "report": (d / "report.md").read_text(encoding="utf-8") if (d / "report.md").exists() else "",
        "regressions": sorted(p.name for p in (d / "regression").glob("*.md")) if (d / "regression").exists() else [],
    }


def resolve_run(root: Path, run_id: str) -> Path:
    """Map a run id from the browser to a directory, refusing anything outside `root`."""
    d = (root / run_id).resolve()
    if root.resolve() not in d.parents or not (d / "agent.json").exists():
        raise HTTPException(404, f"no run '{run_id}'")
    return d


# --------------------------------------------------------------------------- #
# Jobs (one GPU job at a time)
# --------------------------------------------------------------------------- #


@dataclass
class Job:
    id: str
    kind: str
    label: str
    status: str = "running"  # running | done | failed
    lines: list[str] = field(default_factory=list)
    result: dict = field(default_factory=dict)
    started: float = field(default_factory=time.time)
    finished: float | None = None

    def view(self, since: int = 0) -> dict:
        return {"id": self.id, "kind": self.kind, "label": self.label, "status": self.status,
                "lines": self.lines[since:], "next": len(self.lines), "result": self.result,
                "elapsed": round((self.finished or time.time()) - self.started, 1)}


class JobRunner:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()

    def active(self) -> Job | None:
        return next((j for j in self.jobs.values() if j.status == "running"), None)

    def start(self, kind: str, label: str, fn) -> Job:
        with self.lock:
            if (busy := self.active()) is not None:
                raise HTTPException(409, f"'{busy.label}' is still running - one GPU job at a time")
            job = Job(id=uuid.uuid4().hex[:10], kind=kind, label=label)
            self.jobs[job.id] = job

        def target() -> None:
            sink = job.lines.append
            pipeline.LOG_SINKS.append(sink)
            try:
                job.result = fn(sink) or {}
                job.status = "done"
            except Exception as e:  # report every failure to the page, never kill the server
                job.lines.append(f"ERROR: {e}")
                job.lines += traceback.format_exc().splitlines()[-6:]
                job.status = "failed"
            finally:
                if sink in pipeline.LOG_SINKS:
                    pipeline.LOG_SINKS.remove(sink)
                job.finished = time.time()

        threading.Thread(target=target, daemon=True).start()
        return job


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #


async def _save_uploads(files: list[UploadFile], folder: Path) -> list[str]:
    """Keep supported document types only; file names are reduced to their base name."""
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        fname = Path(f.filename or "").name
        if not fname or Path(fname).suffix.lower() not in SUPPORTED:
            continue
        (folder / fname).write_bytes(await f.read())
        saved.append(fname)
    return saved


class ChatIn(BaseModel):
    run: str
    question: str


CHAT_MAX_CHARS = 500
CHAT_PER_MINUTE = 20


class ChatGate:
    """Public mode: one chat at a time, at most `per_minute` per minute across all visitors."""

    def __init__(self, per_minute: int = CHAT_PER_MINUTE, clock=time.monotonic):
        self.lock = threading.Lock()
        self.per_minute, self.clock, self.stamps = per_minute, clock, []

    def enter(self) -> str | None:
        now = self.clock()
        self.stamps = [t for t in self.stamps if now - t < 60]
        if len(self.stamps) >= self.per_minute:
            return "the public demo is answering many questions right now - try again in a minute"
        if not self.lock.acquire(blocking=False):
            return "another visitor's question is being answered - try again in a few seconds"
        self.stamps.append(now)
        return None

    def leave(self) -> None:
        self.lock.release()


def create_app(runs_root: Path = Path("runs"), settings: Settings | None = None, read_only: bool = False) -> FastAPI:
    settings = settings or load_settings()
    root = Path(runs_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="ForgeAI", docs_url="/api/docs")
    jobs = JobRunner()
    agents: dict[str, tuple[float, Agent]] = {}
    gate = ChatGate()

    def refuse_in_public() -> None:
        if read_only:
            raise HTTPException(403, "This is a read-only public demo. Builds and regression checks run on a "
                                     "local install with a GPU model server - see HOSTING.md.")

    @app.get("/api/health")
    def health() -> dict:
        try:
            tags = httpx.get(f"{settings.ollama_url}/api/tags", timeout=5).json()
            have = {m["name"] for m in tags.get("models", [])}
            have |= {n.removesuffix(":latest") for n in have}
            models = {role: getattr(settings.models, role) in have for role in ("factory", "agent", "judge", "embed")}
            return {"ok": all(models.values()), "ollama": True, "models": models, "read_only": read_only}
        except (httpx.HTTPError, ValueError):
            return {"ok": False, "ollama": False, "models": {}, "read_only": read_only}

    @app.get("/api/runs")
    def runs() -> list[dict]:
        found = list_runs(root)
        return [r for r in found if not r["scratch"]] if read_only else found

    @app.get("/api/run")
    def run(id: str) -> dict:
        return run_detail(root, resolve_run(root, id))

    @app.get("/api/regression")
    def regression_report(id: str, name: str) -> dict:
        d = resolve_run(root, id)
        path = (d / "regression" / name).resolve()
        if path.parent != (d / "regression").resolve() or not path.exists():
            raise HTTPException(404, "no such regression report")
        return {"markdown": path.read_text(encoding="utf-8")}

    @app.post("/api/chat")
    def chat(body: ChatIn) -> dict:
        d = resolve_run(root, body.run)
        if not body.question.strip():
            raise HTTPException(400, "empty question")
        if read_only and len(body.question) > CHAT_MAX_CHARS:
            raise HTTPException(400, f"questions are limited to {CHAT_MAX_CHARS} characters in the public demo")
        if read_only and (busy := gate.enter()):
            raise HTTPException(429, busy)
        mtime = (d / "agent.json").stat().st_mtime
        cached = agents.get(body.run)
        try:
            if cached is None or cached[0] != mtime:
                agent = build_agent(d / "agent.json", make_llm(settings, "agent"), OllamaEmbedder(settings))
                agents[body.run] = (mtime, agent)
            trace = agents[body.run][1].answer(body.question.strip())
        except (LLMError, httpx.HTTPError) as e:
            detail = ("the model server is offline (the GPU server only runs during demos)" if read_only
                      else f"model server unavailable: {e}")
            raise HTTPException(503, detail) from e
        except (FileNotFoundError, ValueError) as e:  # e.g. the run's docs folder moved
            raise HTTPException(409, "cannot load this agent" if read_only else f"cannot load this agent: {e}") from e
        finally:
            if read_only:
                gate.leave()
        return trace.model_dump(mode="json")

    @app.post("/api/build")
    async def build(
        name: str = Form(...),
        brief: str = Form(...),
        max_minutes: float | None = Form(None),
        files: list[UploadFile] = File(...),
    ) -> dict:
        refuse_in_public()
        if not NAME_RE.match(name):
            raise HTTPException(400, "name: letters, digits, - and _ only (max 49)")
        if len(brief.strip()) < 20:
            raise HTTPException(400, "the brief is too short")
        base = root / "_scratch" / "ui" / name
        if base.exists():
            raise HTTPException(409, f"a build called '{name}' already exists")
        docs = base / "inputs" / "docs"
        saved = await _save_uploads(files, docs)
        if not saved:
            raise HTTPException(400, f"no supported documents ({', '.join(sorted(SUPPORTED))})")
        (base / "inputs" / "brief.txt").write_text(brief.strip(), encoding="utf-8")
        run_settings = settings.model_copy(deep=True)
        run_settings.budget.max_minutes = max_minutes

        def work(log) -> dict:
            log(f"[ui] {len(saved)} documents saved: {', '.join(saved)}")
            pipeline.build(base / "inputs" / "brief.txt", docs, base / "run", run_settings, auto=True)
            return {"run": (base / "run").relative_to(root).as_posix()}

        return jobs.start("build", f"build {name}", work).view()

    @app.post("/api/regress")
    async def run_regress(run: str = Form(...), files: list[UploadFile] | None = File(None)) -> dict:
        """Same documents: re-run the saved evals against the run's agent. With files: the
        documents changed - regenerate the agent from them and flag stale expectations."""
        refuse_in_public()
        d = resolve_run(root, run)
        docs = None
        if files:
            docs = root / "_scratch" / "ui" / "regress" / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}" / "docs"
            saved = await _save_uploads(files, docs)
            if not saved:
                raise HTTPException(400, f"no supported documents ({', '.join(sorted(SUPPORTED))})")

        def work(log) -> dict:
            if docs:
                log(f"[ui] documents changed: {', '.join(sorted(p.name for p in docs.iterdir()))}")
            md, summary = regress.run(d, settings, docs_dir=docs, embedder=OllamaEmbedder(settings), log=log)
            return {"run": run, "report": md.name, "fixed": summary["fixed"], "regressed": summary["regressed"],
                    "gate_failed": summary["gate_failed"]}

        return jobs.start("regress", f"regression check {run}" + (" (documents changed)" if docs else ""), work).view()

    @app.get("/api/job")
    def job(id: str, since: int = 0) -> dict:
        if id not in jobs.jobs:
            raise HTTPException(404, "no such job")
        return jobs.jobs[id].view(since)

    @app.get("/api/jobs")
    def all_jobs() -> list[dict]:
        return [j.view(len(j.lines)) | {"lines": []} for j in sorted(jobs.jobs.values(), key=lambda j: -j.started)]

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
