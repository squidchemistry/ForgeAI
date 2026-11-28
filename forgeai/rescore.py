"""`forge rescore <run>`: apply the current refusal rule to a finished run's saved answers.

The judge's refusal rule was made stricter after the demos were built (see
textmatch.is_refusal): an answer that gives substance and then redirects is an
answer, not a refusal. Rather than rebuilding - which would also pick up every
other code change since and make the hand review stale - this re-judges only
the saved cases whose refusal decision changes under the new rule, and leaves
every other judgement exactly as recorded.

* A should-refuse case that flips is decided deterministically (pass = refused).
* An answerable case that flips (it now counts as an answer) is re-judged in
  full by the judge model.

Then it recomputes the scorecards, replays the optimizer's keep/revert rule on
the new scores and reports any decision that would now flip (the shipped agent
is not changed - the report says so), rewrites report.md, and saves
rescore.json with every change.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Callable

from .config import Settings
from .schemas import (AgentDefinition, CaseResult, ChangeLogEntry, EvalCase, EvalSet, Requirements,
                      Scorecard)
from .stages import report
from .stages.judge import scorecard
from .stages.optimizer import classify_all
from .textmatch import fact_in_text, is_refusal

Rejudge = Callable[[EvalCase, CaseResult], CaseResult]


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def refused_now(case: EvalCase, r: CaseResult, refusal_message: str) -> bool:
    resp = r.trace.response if r.trace else None
    answer = resp.answer if resp else ""
    return is_refusal(answer, bool(resp and resp.refused), refusal_message) and not any(
        fact_in_text(f, answer) for f in case.key_facts)


def refused_then(case: EvalCase, r: CaseResult) -> bool:
    """What the recorded judgement decided (refusal_correct = refused == should_refuse)."""
    return bool(r.refusal_correct) == case.should_refuse


def rescore_results(cases: list[EvalCase], results: list[CaseResult], refusal_message: str,
                    rejudge: Rejudge | None) -> tuple[list[CaseResult], list[dict]]:
    by_id = {c.id: c for c in cases}
    out, changes = [], []
    for r in results:
        case = by_id[r.case_id]
        then, now = refused_then(case, r), refused_now(case, r, refusal_message)
        if then == now:
            out.append(r)
            continue
        if case.should_refuse:
            new = r.model_copy(update={"refusal_correct": now, "passed": now, "failure_category": None,
                                       "judge_notes": "" if now else "answered a question it should have refused "
                                                                     "(strict refusal rule: substance before the redirect)"})
        else:
            if rejudge is None:
                raise RuntimeError(f"{r.case_id} needs the judge model to be re-scored")
            new = rejudge(case, r)
        out.append(new)
        changes.append({"case": r.case_id, "refused_before": then, "refused_now": now,
                        "passed_before": r.passed, "passed_now": new.passed})
    classify_all(cases, out)
    return out, changes


def replay_decisions(cases: list[EvalCase], iter_results: dict[int, list[CaseResult]],
                     changelog: list[ChangeLogEntry]) -> tuple[list[ChangeLogEntry], list[str]]:
    """Recompute each logged optimizer step on the re-scored results, following the
    path the optimizer actually took, and report decisions the new scores would flip."""
    dev = [c.id for c in cases if c.split == "dev"]
    hold = [c.id for c in cases if c.split == "holdout"]
    rate = lambda ids, ok: round(sum(i in ok for i in ids) / len(ids), 3) if ids else 0.0  # noqa: E731  (as optimizer._rate)
    current = {r.case_id for r in iter_results[0] if r.passed}
    new_log, flips = [], []
    for e in changelog:
        cand = {r.case_id for r in iter_results[e.iteration] if r.passed}
        before, after = rate(dev, current), rate(dev, cand)
        fixed = [i for i in dev if i in cand and i not in current]
        regressed = [i for i in dev if i in current and i not in cand]
        would = after > before and len(regressed) <= len(fixed) / 2
        if would != e.accepted:
            flips.append(f"{e.version}: was {'kept' if e.accepted else 'reverted'}, the re-scored results "
                         f"would have {'kept' if would else 'reverted'} it (the shipped agent is unchanged)")
        new_log.append(e.model_copy(update={
            "score_before": before, "score_after": after, "holdout_before": rate(hold, current),
            "holdout_after": rate(hold, cand), "fixed": fixed, "regressions": regressed}))
        if e.accepted:  # follow the path that was actually taken
            current = cand
    return new_log, flips


def run(run_dir: Path, settings: Settings | None = None, *, log: Callable[[str], None] = print) -> dict:
    run_dir = Path(run_dir)
    evalset = EvalSet.model_validate_json((run_dir / "evals.json").read_text(encoding="utf-8"))
    cards = [Scorecard.model_validate(c) for c in _load(run_dir / "scorecards.json")]
    changelog = [ChangeLogEntry.model_validate(e) for e in _load(run_dir / "changelog.json")]
    version_of = {c.iteration: c.version for c in cards}

    judges: dict[str, object] = {}

    def rejudge_with(agent_file: Path) -> Rejudge:
        def rejudge(case: EvalCase, r: CaseResult) -> CaseResult:
            from .llm import make_llm
            from .runtime import build_agent
            from .stages.judge import Judge

            if settings is None:
                raise RuntimeError("settings needed to re-judge with the model")
            key = str(agent_file)
            if key not in judges:
                agent = build_agent(agent_file, make_llm(settings, "agent"), None)
                judges[key] = Judge(make_llm(settings, "judge"), {c.chunk_id: c.text for c in agent.chunks},
                                    agent.d.output_contract)
            log(f"  re-judging {case.id} with the judge model")
            return judges[key].judge_case(case, r.trace)
        return rejudge

    all_changes: dict[str, list[dict]] = {}
    iter_results: dict[int, list[CaseResult]] = {}
    files = sorted((run_dir / "results").glob("iter_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    for path in files + [run_dir / "results" / "final.json"]:
        k = path.stem
        agent_file = run_dir / ("agent.json" if k == "final" else f"agent.{version_of[int(k.split('_')[1])]}.json")
        definition = AgentDefinition.model_validate_json(agent_file.read_text(encoding="utf-8"))
        results = [CaseResult.model_validate(r) for r in _load(path)]
        new, changes = rescore_results(evalset.cases, results, definition.output_contract.refusal_message,
                                       rejudge_with(agent_file))
        if changes:
            all_changes[path.name] = changes
            path.write_text(json.dumps([r.model_dump(mode="json") for r in new], indent=2), encoding="utf-8")
            for c in changes:
                log(f"rescore: {path.name} {c['case']} pass {c['passed_before']} -> {c['passed_now']}")
        if k != "final":
            iter_results[int(k.split("_")[1])] = new
        else:
            final_results = new

    new_cards = []
    for c in cards:
        fresh = scorecard(c.iteration, evalset.cases, iter_results[c.iteration])
        new_cards.append(fresh.model_copy(update={"version": c.version, "accepted": c.accepted}))
    new_log, flips = replay_decisions(evalset.cases, iter_results, changelog)

    total = sum(len(v) for v in all_changes.values())
    if total == 0 and (run_dir / "rescore.json").exists():
        log("rescore: nothing changed since the last re-score; files left as they are")
        return _load(run_dir / "rescore.json")
    stamp = date.today().isoformat()
    note = (f"Re-scored on {stamp} with the strict refusal rule (an answer that gives substance and then "
            f"redirects is not a refusal): {total} saved judgement(s) changed"
            + (f" - {', '.join(sorted({c['case'] for v in all_changes.values() for c in v}))}" if total else "")
            + ". Every other judgement is as recorded at build time; judge calibration covers answerable "
            "cases only and is unchanged.")
    notes = [n for n in (_load(run_dir / "run_notes.json") or []) if not n.startswith("Re-scored on ")] + [note] + flips
    (run_dir / "scorecards.json").write_text(json.dumps([c.model_dump(mode="json") for c in new_cards], indent=2),
                                             encoding="utf-8")
    (run_dir / "changelog.json").write_text(json.dumps([e.model_dump(mode="json") for e in new_log], indent=2),
                                            encoding="utf-8")
    (run_dir / "run_notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    report.write(run_dir,
                 req=Requirements.model_validate_json((run_dir / "requirements.json").read_text(encoding="utf-8")),
                 v0=AgentDefinition.model_validate_json((run_dir / "agent.v0.json").read_text(encoding="utf-8")),
                 final=AgentDefinition.model_validate_json((run_dir / "agent.json").read_text(encoding="utf-8")),
                 evalset=evalset, cards=new_cards, changelog=new_log, final_results=final_results,
                 calibration=_load(run_dir / "judge_calibration.json"), usage=_load(run_dir / "usage.json"),
                 notes=notes)
    summary = {"date": stamp, "changes": all_changes, "decision_flips": flips, "note": note}
    (run_dir / "rescore.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"rescore: {total} judgement(s) changed, {len(flips)} optimizer decision(s) would flip; report rewritten")
    return summary
