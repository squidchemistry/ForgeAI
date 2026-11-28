"""Regression mode (stretch goal): `forge regress <run_dir> [--agent edited.json]`.

Re-runs a finished build's saved eval set against an agent definition (the
run's final agent by default, or a hand-edited copy, or the same agent after
the documents changed) and compares every case with the run's recorded
results. Writes regression/<timestamp>.{json,md} into the run directory and
returns the number of regressions so the CLI can exit non-zero (usable as a
CI gate).

The eval date recorded at build time is reused, so date-dependent tool cases
stay reproducible.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Callable

from .config import Settings
from .llm import Embedder, Usage, make_llm
from .runtime import build_agent
from .schemas import CaseResult, EvalSet
from .stages.judge import Judge, run_evals, scorecard
from .stages.optimizer import classify_all


def _load_results(path: Path) -> list[CaseResult]:
    data = json.loads(path.read_text(encoding="utf-8"))
    data = data["results"] if isinstance(data, dict) else data
    return [CaseResult.model_validate(r) for r in data]


def eval_date(evalset: EvalSet) -> date | None:
    for note in evalset.notes:
        if m := re.search(r"eval date fixed to (\d{4}-\d{2}-\d{2})", note):
            return date.fromisoformat(m.group(1))
    return None


def compare(evalset: EvalSet, before: list[CaseResult], after: list[CaseResult]) -> dict:
    """Pure comparison - no models involved (unit-tested on its own)."""
    split = {c.id: c.split for c in evalset.cases}
    old = {r.case_id: r for r in before}
    new = {r.case_id: r for r in after}
    ids = [c.id for c in evalset.cases if c.id in new]
    fixed = [i for i in ids if i in old and new[i].passed and not old[i].passed]
    regressed = [i for i in ids if i in old and old[i].passed and not new[i].passed]
    old_card, new_card = scorecard(0, evalset.cases, [old[i] for i in ids if i in old]), scorecard(1, evalset.cases, [new[i] for i in ids])
    return {
        "fixed": fixed,
        "regressed": regressed,
        "still_failing": [i for i in ids if i in old and not old[i].passed and not new[i].passed],
        "new_cases": [i for i in ids if i not in old],
        "before": {"overall": old_card.pass_rate, "dev": old_card.dev_pass_rate, "holdout": old_card.holdout_pass_rate},
        "after": {"overall": new_card.pass_rate, "dev": new_card.dev_pass_rate, "holdout": new_card.holdout_pass_rate},
        "regressed_holdout": [i for i in regressed if split[i] == "holdout"],
    }


def render(summary: dict, evalset: EvalSet, after: list[CaseResult], agent_path: Path, baseline_path: Path) -> str:
    q = {c.id: c.question for c in evalset.cases}
    new = {r.case_id: r for r in after}
    b, a = summary["before"], summary["after"]
    verdict = "REGRESSIONS FOUND" if summary["regressed"] else "no regressions"
    L = [
        f"# Regression check: {verdict}", "",
        f"- Agent: `{agent_path.as_posix()}`",
        f"- Baseline results: `{baseline_path.as_posix()}`",
        f"- Overall {b['overall']:.0%} -> {a['overall']:.0%}; dev {b['dev']:.0%} -> {a['dev']:.0%}; "
        f"holdout {b['holdout']:.0%} -> {a['holdout']:.0%}",
        f"- Fixed {len(summary['fixed'])}, regressed {len(summary['regressed'])} "
        f"({len(summary['regressed_holdout'])} on holdout), still failing {len(summary['still_failing'])}",
        "",
    ]
    rows = [(i, "REGRESSED") for i in summary["regressed"]] + [(i, "fixed") for i in summary["fixed"]] + \
           [(i, "still failing") for i in summary["still_failing"]]
    if rows:
        L += ["| case | change | question | grader now |", "|---|---|---|---|"]
        for i, change in rows:
            notes = (new[i].judge_notes or "passed").replace("|", "\\|")[:110]
            L.append(f"| {i} | {change} | {q[i][:70].replace('|', '/')} | {notes} |")
    return "\n".join(L) + "\n"


def run(
    run_dir: Path,
    settings: Settings,
    *,
    agent_path: Path | None = None,
    baseline_path: Path | None = None,
    embedder: Embedder | None = None,
    log: Callable[[str], None] = print,
) -> tuple[Path, dict]:
    run_dir = Path(run_dir)
    evalset = EvalSet.model_validate_json((run_dir / "evals.json").read_text(encoding="utf-8"))
    agent_path = Path(agent_path or run_dir / "agent.json")
    baseline_path = Path(baseline_path or run_dir / "results" / "final.json")
    before = _load_results(baseline_path)

    usage = Usage()
    agent = build_agent(agent_path, make_llm(settings, "agent", usage), embedder, today=eval_date(evalset))
    judge = Judge(make_llm(settings, "judge", usage), {c.chunk_id: c.text for c in agent.chunks},
                  agent.d.output_contract)
    log(f"regress: {len(evalset.cases)} cases against {agent_path}")
    after = run_evals(agent, evalset.cases, judge,
                      lambda i, n, r: log(f"  [{i}/{n}] {r.case_id} {'PASS' if r.passed else 'FAIL'}"))
    classify_all(evalset.cases, after)
    summary = compare(evalset, before, after)

    out = run_dir / "regression"
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"{stamp}.json").write_text(json.dumps(
        {"agent": str(agent_path), "baseline": str(baseline_path), "summary": summary, "usage": usage.as_dict(),
         "results": [r.model_dump(mode="json") for r in after]}, indent=2), encoding="utf-8")
    md = out / f"{stamp}.md"
    md.write_text(render(summary, evalset, after, agent_path, baseline_path), encoding="utf-8")
    log(f"regress: fixed {len(summary['fixed'])}, regressed {len(summary['regressed'])}; report at {md}")
    return md, summary
