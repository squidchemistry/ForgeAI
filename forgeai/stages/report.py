"""Requirement 7 - honest report (report.md).

Leads with the HOLDOUT score and its confidence interval, lists every case
that still fails with its category and the grader's reason, and spells out
why the numbers themselves might be wrong (judge accuracy, generated evals,
small n, assumptions made during unattended intake).
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

from ..prompt_sections import parse_sections
from ..schemas import AgentDefinition, CaseResult, ChangeLogEntry, EvalSet, FailureCategory, Requirements, Scorecard

WHY = {
    FailureCategory.RETRIEVAL_MISS.value:
        "the passage holding the answer never reached the model (question wording differs from the document, "
        "or the answer is split across chunks), so the agent could not answer it correctly",
    FailureCategory.HALLUCINATION.value:
        "the agent stated something the retrieved passages do not support, or answered a question it should have refused",
    FailureCategory.WRONG_REFUSAL.value:
        "the answer was in the retrieved passages but the agent refused - an over-cautious grounding rule or a "
        "paraphrase it did not recognise",
    FailureCategory.PROMPT_DEFECT.value:
        "the answer was grounded but incomplete: a key fact, citation or required tool call was missing",
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.0%}"


def _cell(text: str, n: int = 110) -> str:
    text = " ".join(str(text).split()).replace("|", "/")
    return text if len(text) <= n else text[: n - 1] + "…"


def render(
    *,
    req: Requirements,
    v0: AgentDefinition,
    final: AgentDefinition,
    evalset: EvalSet,
    cards: list[Scorecard],
    changelog: list[ChangeLogEntry],
    final_results: list[CaseResult],
    calibration: dict[str, Any],
    usage: dict[str, Any],
    notes: list[str],
) -> str:
    by_id = {c.id: c for c in evalset.cases}
    final_card = next((c for c in reversed(cards) if c.accepted is not False), cards[0])
    hold = [r for r in final_results if by_id[r.case_id].split == "holdout"]
    dev = [r for r in final_results if by_id[r.case_id].split == "dev"]
    hk = sum(r.passed for r in hold)
    lo, hi = wilson(hk, len(hold))
    L: list[str] = [f"# ForgeAI report: {final.name}", ""]

    # 1. summary ------------------------------------------------------------
    L += ["## 1. Summary", ""]
    L.append(f"- **Holdout pass rate: {hk}/{len(hold)} = {_pct(hk / len(hold) if hold else None)}** "
             f"(95% CI {lo:.0%}-{hi:.0%}). The optimizer never saw these cases, so this is the headline number.")
    L.append(f"- Dev pass rate: {sum(r.passed for r in dev)}/{len(dev)} = {_pct(final_card.dev_pass_rate)} "
             "(the optimizer tuned against these, so expect it to be optimistic).")
    L.append(f"- Baseline (v0) overall {_pct(cards[0].pass_rate)} -> final ({final.metadata.get('version', 'v0')}) "
             f"overall {_pct(final_card.pass_rate)}; {sum(1 for e in changelog if e.accepted)} of {len(changelog)} "
             "optimizer changes kept.")
    remaining = Counter(r.failure_category.value for r in final_results if not r.passed and r.failure_category)
    if remaining:
        L.append("- Still failing: " + ", ".join(f"{n} {k}" for k, n in remaining.most_common()) + " (details in section 6).")
    L.append("")

    # 2. requirements ---------------------------------------------------------
    L += ["## 2. Requirements", "", f"**Brief:** {req.brief}", "", f"**Scope:** {req.scope}  ",
          f"**Audience:** {req.audience}  ", f"**Tone:** {req.tone}", ""]
    L += ["**Must answer:** " + ("; ".join(req.must_answer) or "(none)"), "",
          "**Must refuse:** " + "; ".join(req.must_refuse), ""]
    if req.unsupported_topics:
        L += ["**Groundability guard - requested but NOT supported by the documents (agent refuses these):**", ""]
        L += [f"- {t}" for t in req.unsupported_topics] + [""]
    L += ["| topic | supported | dense | term coverage | note |", "|---|---|---|---|---|"]
    for t in req.groundability:
        L.append(f"| {_cell(t.topic, 50)} | {'yes' if t.supported else 'NO'} | {t.best_dense if t.best_dense is not None else '-'} "
                 f"| {t.best_coverage} | {_cell(t.note, 80)} |")
    if req.clarifications:
        L += ["", "**Clarifying questions:**", ""]
        L += [f"- {q.question} -> {q.answer}{' *(assumed - no human answer)*' if q.assumed else ''}" for q in req.clarifications]
    L.append("")

    # 3. agent definition -----------------------------------------------------
    L += ["## 3. Agent definition", ""]
    L.append(f"- Retrieval: chunk {final.chunking.chunk_size}/{final.chunking.chunk_overlap}, top_k {final.retrieval.top_k}, "
             f"bm25_weight {final.retrieval.bm25_weight}, query_rewrite {final.retrieval.query_rewrite}")
    L.append(f"- Tools attached: {', '.join(t.name for t in final.tools) or 'none'}")
    for d in v0.metadata.get("tool_decisions", []):
        mark = "attached" if d["attached"] else d["verdict"]
        quote = f' - quote: "{_cell(d["quote"], 60)}"' if d.get("quote") else ""
        L.append(f"  - `{d['tool']}`: {mark}{quote}")
    L.append(f"- Prompt sections: {', '.join(parse_sections(final.system_prompt))}")
    L += ["", "Full definition: `agent.json` (load with `forge chat agent.json`).", ""]

    # 4. scorecards -------------------------------------------------------------
    L += ["## 4. Per-iteration scorecard", "",
          "| version | kept | overall | dev | holdout | failures (all splits) |", "|---|---|---|---|---|---|"]
    for c in cards:
        kept = "baseline" if c.accepted is None else ("yes" if c.accepted else "reverted")
        fails = ", ".join(f"{k} {v}" for k, v in sorted(c.failures_by_category.items())) or "-"
        L.append(f"| {c.version} | {kept} | {_pct(c.pass_rate)} | {_pct(c.dev_pass_rate)} | {_pct(c.holdout_pass_rate)} | {fails} |")
    types = sorted({t for c in cards for t in c.by_type})
    L += ["", "| version | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
    for c in cards:
        L.append(f"| {c.version} | " + " | ".join(_pct(c.by_type.get(t)) for t in types) + " |")
    L.append("")

    # 5. changelog --------------------------------------------------------------
    L += ["## 5. Optimizer change log", ""]
    if not changelog:
        L += ["No changes were attempted.", ""]
    for e in changelog:
        L.append(f"### Iteration {e.iteration} ({e.version}): {e.category.value} - {'KEPT' if e.accepted else 'REVERTED'}")
        L.append(f"- Why: {e.rationale}")
        L.append("- Change: " + "; ".join(f"`{o.op} {o.path}` = {_cell(o.value, 100)!s}" for o in e.patch))
        L.append(f"- Targeted dev failures: {', '.join(e.targeted_cases)}")
        L.append(f"- Dev {_pct(e.score_before)} -> {_pct(e.score_after)}; holdout {_pct(e.holdout_before)} -> {_pct(e.holdout_after)}")
        L.append(f"- Fixed: {', '.join(e.fixed) or 'none'}; regressed: {', '.join(e.regressions) or 'none'}")
        if e.tokens is not None:
            L.append(f"- Cost: {e.tokens:,} model tokens (cache hits excluded), {e.minutes or 0:.1f} min")
        L.append("")
    stops = [n for n in notes if n.startswith("Optimizer stopped early") or "Optimizer stopped early" in n]
    if stops:
        L += [f"**Stopped early.** {stops[-1].split('Optimizer stopped early', 1)[1].lstrip(' :-')}", ""]

    # 6. what still fails -------------------------------------------------------
    failing = [r for r in final_results if not r.passed]
    L += ["## 6. What still fails and why", ""]
    if not failing:
        L += ["Every case passed. Treat this with suspicion: see section 7 for how the evals could be too easy.", ""]
    for cat, n in Counter(r.failure_category.value for r in failing if r.failure_category).most_common():
        L.append(f"- **{cat} ({n})**: {WHY[cat]}.")
    if failing:
        L += ["", "| case | type | split | category | question | grader |", "|---|---|---|---|---|---|"]
        for r in failing:
            c = by_id[r.case_id]
            L.append(f"| {c.id} | {c.type.value} | {c.split} | {r.failure_category.value if r.failure_category else '-'} "
                     f"| {_cell(c.question, 70)} | {_cell(r.judge_notes, 110)} |")
    L.append("")

    # 7. trust --------------------------------------------------------------------
    L += ["## 7. How far to trust these numbers", ""]
    acc = calibration.get("accuracy_by_variant", {})
    L.append(f"- **Judge calibration** ({calibration.get('judge_model', '?')}, {calibration.get('n_cases', 0)} cases): "
             f"overall {_pct(calibration.get('overall_accuracy'))}; "
             + ", ".join(f"{k} {_pct(v)}" for k, v in acc.items())
             + ". `gold`/`padded` = correct answers accepted (padded tests verbosity bias); "
               "`fact_dropped`/`number_swap`/`injected` = broken answers caught.")
    rej = Counter(r["reason"].split(":")[0] for r in evalset.rejected)
    L.append(f"- **Eval set:** {len(evalset.cases)} cases generated by `{evalset.generator_model}` and kept after verification; "
             f"{len(evalset.rejected)} rejected ({', '.join(f'{n} {k}' for k, n in rej.most_common()) or 'none'}). "
             "Verification proves each expected fact exists in its source, not that every question is well posed - "
             "some failures may be eval defects rather than agent defects.")
    L.append(f"- **Small sample:** {len(hold)} holdout cases; the 95% interval above is wide on purpose.")
    L.append("- The evals were written by a model from the same documents the agent reads, so they under-test questions "
             "phrased very differently from the documents.")
    assumed = [a for a in req.assumptions]
    if assumed:
        L.append("- **Assumptions made without a human:**")
        L += [f"  - {a}" for a in assumed]
    for n in notes + evalset.notes:
        L.append(f"- Note: {n}")
    L.append("")

    # 8. cost -----------------------------------------------------------------------
    L += ["## 8. Cost", "", "| role | calls | cache hits | prompt tokens | completion tokens | seconds |", "|---|---|---|---|---|---|"]
    for role, u in usage.items():
        L.append(f"| {role} | {u['calls']} | {u['cache_hits']} | {u['prompt_tokens']} | {u['completion_tokens']} | {u['seconds']:.0f} |")
    L.append("")
    return "\n".join(L)


def write(run_dir: Path, **kw) -> Path:
    path = Path(run_dir) / "report.md"
    path.write_text(render(**kw), encoding="utf-8")
    return path
