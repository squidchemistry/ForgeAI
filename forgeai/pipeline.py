"""End-to-end factory orchestration: brief + docs -> run directory.

Design rule for the unattended live review: every stage degrades gracefully.
A stage failure is logged and the run continues with safe defaults where
possible; a finished run with an honest 60% beats a traceback.
"""

from __future__ import annotations

import os
from collections import Counter
from datetime import date
from pathlib import Path

import httpx
import yaml
from pydantic import ValidationError

from .artifacts import RunDir
from .budget import BudgetTracker, payoff_stop
from .config import Settings
from .docs import Document, chunk_documents, load_documents
from .llm import Embedder, LLMError, OllamaEmbedder, Usage, make_llm
from .retrieval import Retriever
from .runtime import Agent
from .schemas import AgentDefinition, CaseResult, ChunkingConfig, Requirements, Scorecard
from .stages import evalgen, generator, groundability, intake, optimizer, report
from .stages.judge import Judge, run_evals, scorecard


LOG_SINKS: list = []  # extra receivers of progress lines (the web UI streams these)


def log(msg: str) -> None:
    line = f"[forge] {msg}"
    print(line, flush=True)
    for sink in list(LOG_SINKS):
        sink(line)


def answer_fn_for(answers_file: Path | None, auto: bool) -> intake.AnswerFn | None:
    """None -> every question gets its default answer (logged as an assumption)."""
    if auto:
        return None
    if answers_file:
        data = yaml.safe_load(answers_file.read_text(encoding="utf-8")) or {}
        values = data if isinstance(data, list) else list(data.values())
        return lambda q, i: str(values[i]) if i < len(values) and values[i] is not None else None
    return lambda q, i: input(f"\n[Q{i + 1}] {q}\n(enter = use default) > ").strip() or None


def make_embedder(settings: Settings) -> Embedder | None:
    """Dense embeddings if the embed model works, else BM25-only (logged)."""
    emb = OllamaEmbedder(settings)
    try:
        emb.embed(["connectivity check"])
        return emb
    except (LLMError, KeyError, ValueError) as e:
        log(f"WARNING: embeddings unavailable ({e}); falling back to BM25-only retrieval")
        return None


def resolve_models(settings: Settings) -> list[str]:
    """Fall back to the factory model for any role whose model isn't pulled,
    and say so - a same-family judge weakens the self-preference defence."""
    notes: list[str] = []
    try:
        tags = httpx.get(f"{settings.ollama_url}/api/tags", timeout=5).json()
    except (httpx.HTTPError, ValueError) as e:
        return [f"could not list Ollama models ({e}); using configured models as-is"]
    have = {m["name"] for m in tags.get("models", [])}
    have |= {n.removesuffix(":latest") for n in have}
    if settings.models.factory not in have:
        return [f"factory model {settings.models.factory} is not pulled; run `forge doctor`"]
    for role in ("agent", "judge"):
        model = getattr(settings.models, role)
        if model not in have:
            setattr(settings.models, role, settings.models.factory)
            notes.append(f"{role} model {model} not available; using {settings.models.factory} instead")
    if settings.models.judge.split(":")[0] == settings.models.agent.split(":")[0]:
        notes.append("judge and agent are the same model family: self-preference defence is weakened")
    return notes


def build_retriever(documents: list[Document], embedder: Embedder | None, chunking: ChunkingConfig) -> Retriever:
    return Retriever(chunk_documents(documents, chunking.chunk_size, chunking.chunk_overlap), embedder)


def human_checkpoint(run: RunDir, req: Requirements) -> Requirements:
    """Stretch goal: requester approves or edits requirements.json before generation."""
    path = run.save("requirements.json", req)
    log(f"Review {path} - edit it if needed, then press Enter to approve (Ctrl+C to abort).")
    while True:
        input()
        try:
            edited = Requirements.model_validate_json(path.read_text(encoding="utf-8"))
            edited.approved = True
            return edited
        except ValidationError as e:
            log(f"requirements.json is invalid, fix it and press Enter again:\n{e}")


def build(
    brief_path: Path,
    docs_dir: Path,
    out_dir: Path,
    settings: Settings,
    *,
    answers_file: Path | None = None,
    auto: bool = False,
    review: bool = False,
    max_iters: int = 3,
) -> Path:
    run = RunDir(out_dir)
    usage = Usage()
    budget = BudgetTracker(settings.budget, usage)
    notes = resolve_models(settings)
    for n in notes:
        log(f"WARNING: {n}")
    factory = make_llm(settings, "factory", usage)
    brief = brief_path.read_text(encoding="utf-8").strip()
    run.save("brief.txt", brief)
    if answers_file:
        run.save("answers.yaml", answers_file.read_text(encoding="utf-8"))
    documents = load_documents(docs_dir)
    if not documents:
        raise SystemExit(f"No supported documents in {docs_dir}")
    log(f"{len(documents)} documents loaded from {docs_dir}")
    docs_rel = Path(os.path.relpath(docs_dir.resolve(), run.root.resolve())).as_posix()
    embedder = make_embedder(settings)

    # 1. intake -------------------------------------------------------------
    log("intake: generating clarifying questions")
    questions = intake.ask_questions(brief, documents, factory)
    log(f"intake: {len(questions)} question(s)" + (" - auto-answering with conservative defaults" if auto else ""))
    qa = intake.collect_answers(questions, answer_fn_for(answers_file, auto))
    req = intake.write_requirements(brief, qa, documents, factory)
    run.save("requirements.draft.json", req)

    # 2. groundability guard ----------------------------------------------
    log(f"groundability: checking {len(req.must_answer)} topic(s)")
    retriever = build_retriever(documents, embedder, ChunkingConfig())
    req = groundability.run(req, retriever, factory)
    for t in req.groundability:
        mark = "ok " if t.supported else "GAP"
        log(f"  [{mark}] {t.topic}" + (f" - {t.note}" if t.note else ""))
    if req.unsupported_topics:
        log(f"groundability: flagged {len(req.unsupported_topics)} unsupported topic(s) -> moved to must_refuse")

    # human checkpoint (stretch) ------------------------------------------
    if review:
        req = human_checkpoint(run, req)
    run.save("requirements.json", req)

    # 3. agent generator ----------------------------------------------------
    log("generator: building agent definition")
    definition = generator.run(req, documents, docs_rel, factory)
    attached = [t.name for t in definition.tools] or ["none"]
    log(f"generator: tools attached: {', '.join(attached)}")
    for d in definition.metadata["tool_decisions"]:
        if not d["attached"] and d["llm_needed"]:
            log(f"  rejected {d['tool']}: {d['verdict']}")
    definition.metadata["version"] = "v0"
    run.save("agent.v0.json", definition)
    run.save("agent.json", definition)
    # Load through the real runtime: a definition that can't load is a factory bug.
    eval_today = date.today()
    agent_llm = make_llm(settings, "agent", usage)
    agent = Agent(definition, (run.root / definition.docs_dir).resolve(), agent_llm, embedder,
                  documents=documents, today=eval_today)

    # 4. eval generator -----------------------------------------------------
    log("evalgen: generating and verifying test cases")
    evalset = evalgen.run(req, definition, documents, agent.chunks, agent.retriever, factory, today=eval_today)
    run.save("evals.json", evalset)
    counts = Counter(c.type.value for c in evalset.cases)
    holdout = sum(c.split == "holdout" for c in evalset.cases)
    log(f"evalgen: {len(evalset.cases)} cases kept ({dict(counts)}), {holdout} holdout, "
        f"{len(evalset.rejected)} rejected by verification")
    for n in evalset.notes:
        log(f"  note: {n}")

    # 5. judge: calibration, then baseline ----------------------------------
    judge_llm = make_llm(settings, "judge", usage)
    judge = Judge(judge_llm, {c.chunk_id: c.text for c in agent.chunks}, definition.output_contract)
    log("judge: calibrating on gold/corrupted answers")
    calibration = judge.calibrate(evalset.cases)
    run.save("judge_calibration.json", calibration)
    log(f"judge: calibration accuracy {calibration['overall_accuracy']} {calibration['accuracy_by_variant']}")

    log(f"eval: running {len(evalset.cases)} cases against agent v0")
    before_eval = budget.mark()
    results = run_evals(agent, evalset.cases, judge, lambda i, n, r: log(f"  [{i}/{n}] {r.case_id} {'PASS' if r.passed else 'FAIL'}"))
    optimizer.classify_all(evalset.cases, results)
    card = scorecard(0, evalset.cases, results)
    run.save("results/iter_0.json", results)
    run.save("scorecards.json", [card])
    log(f"eval: v0 pass rate {card.pass_rate:.0%} (dev {card.dev_pass_rate:.0%}, holdout {card.holdout_pass_rate:.0%}) "
        f"failures {card.failures_by_category}")

    # 6. critic-optimizer loop ---------------------------------------------
    docs_abs = (run.root / definition.docs_dir).resolve()
    after_eval = budget.used()
    # one optimizer iteration = one full eval run (+ a small patch-writing call)
    iter_cost = (after_eval[0] - before_eval[0], after_eval[1] - before_eval[1])

    def budget_stop() -> str | None:
        if not budget.limited:
            return None
        reason = budget.would_exceed(iter_cost)
        if reason:
            budget.stop_reason = reason
        return reason

    def evaluate(candidate: AgentDefinition) -> list[CaseResult]:
        a = Agent(candidate, docs_abs, agent_llm, embedder, documents=documents, today=eval_today)
        j = Judge(judge_llm, {c.chunk_id: c.text for c in a.chunks}, candidate.output_contract)
        return run_evals(a, evalset.cases, j)

    def on_version(version: str, d: AgentDefinition, res: list[CaseResult], c: Scorecard) -> None:
        run.save(f"agent.{version}.json", d)
        run.save(f"results/iter_{c.iteration}.json", res)

    payoff_reason: list[str] = []

    def stop_when_not_paying(entries) -> str | None:
        reason = payoff_stop(entries, settings.budget.patience, settings.budget.min_gain)
        if reason:
            payoff_reason.append(reason)
        return reason

    final, changelog, iter_cards, final_results = optimizer.run(
        definition, evalset.cases, results, evaluate, factory,
        has_embeddings=embedder is not None, max_iters=max_iters, log=log, on_version=on_version,
        budget_stop=budget_stop, payoff_stop=stop_when_not_paying, cost_meter=budget.used,
    )
    cards = [card] + iter_cards
    run.save("agent.json", final)
    run.save("changelog.json", changelog)
    run.save("scorecards.json", cards)
    run.save("results/final.json", final_results)

    # 7. honest report --------------------------------------------------------
    if budget.limited:
        notes.append(budget.summary())
        log(budget.summary())
    if payoff_reason:
        notes.append(f"Optimizer stopped early: {payoff_reason[-1]}.")
    run.save("run_notes.json", notes)
    run.save("usage.json", usage.as_dict())
    path = report.write(run.root, req=req, v0=definition, final=final, evalset=evalset, cards=cards,
                        changelog=changelog, final_results=final_results, calibration=calibration,
                        usage=usage.as_dict(), notes=notes)
    by_id = {c.id: c for c in evalset.cases}
    hold = [r for r in final_results if by_id[r.case_id].split == "holdout"]
    log(f"done: final {final.metadata.get('version', 'v0')} - holdout {sum(r.passed for r in hold)}/{len(hold)}; "
        f"report at {path}")
    return run.root
