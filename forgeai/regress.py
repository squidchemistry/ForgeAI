"""Regression mode (stretch goal): `forge regress <run_dir> [--agent edited.json | --docs new_docs/]`.

Re-runs a finished build's saved eval set and compares every case with the
run's recorded results. Two ways to get the agent under test:

* `--agent`: an existing definition (the run's own by default, or a hand-edited copy).
* `--docs`: the documents changed. The agent is *regenerated* from the new
  folder - the groundability guard and the generator re-run on the run's
  pre-guard requirements, then the optimizer's kept patches are replayed - and
  the new definition is saved next to the report.

When the documents change, an old eval case can fail because its expected fact
is no longer true, not because the agent broke. So every key fact is re-checked
against its source document: a fact that was in the old text but is not in the
new text is *stale*, and the most similar new sentence is shown as its
replacement (or "removed"). The agent's answer to a stale case is then checked
deterministically: did it pick up the new value, or does it still state the old
one? Out-of-scope cases about a topic the new documents now cover (a
groundability gap that closed) are flagged the same way. Regressions are split
into "document changed" and "agent regression".

Writes regression/<timestamp>.{json,md} (plus .agent.json for --docs) into the
run directory. The CLI exits 1 on any agent regression, or on any stale case the
agent mishandled (still states the old or removed content) - usable as a CI gate.
A refusal case whose topic is now covered is flagged for review, not gated:
the new documents may still not answer that exact question.

The eval date recorded at build time is reused, so date-dependent tool cases
stay reproducible.
"""

from __future__ import annotations

import json
import os
import re
from datetime import date, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable

from .config import Settings
from .docs import Document, load_documents
from .llm import Embedder, Usage, make_llm
from .runtime import build_agent, load_definition
from .schemas import AgentDefinition, CaseResult, ChangeLogEntry, ChunkingConfig, EvalCase, EvalSet, Requirements
from .stages.evalgen import relevant_to
from .stages.judge import Judge, run_evals, scorecard
from .stages.optimizer import apply_patch, classify_all
from .textmatch import content_tokens, fact_in_text, looks_like_refusal, normalize, numbers

REPLACEMENT_MIN_SIMILARITY = 0.6  # below this the old sentence has no counterpart: the content was removed
BAD_STALE = {
    "still states the old value",
    "states both old and new values",
    "still states removed content",
    "answers the newly covered topic, but not grounded",
}  # deterministic and certain; "still refuses a newly covered topic" is flagged for review, not gated


def _load_results(path: Path) -> list[CaseResult]:
    data = json.loads(path.read_text(encoding="utf-8"))
    data = data["results"] if isinstance(data, dict) else data
    return [CaseResult.model_validate(r) for r in data]


def eval_date(evalset: EvalSet) -> date | None:
    for note in evalset.notes:
        if m := re.search(r"eval date fixed to (\d{4}-\d{2}-\d{2})", note):
            return date.fromisoformat(m.group(1))
    return None


# --------------------------------------------------------------------------- #
# Document changes (pure, unit-tested)
# --------------------------------------------------------------------------- #


def doc_changes(old: list[Document], new: list[Document]) -> dict:
    o, n = {d.doc_id: normalize(d.text) for d in old}, {d.doc_id: normalize(d.text) for d in new}
    return {
        "added": sorted(n.keys() - o.keys()),
        "removed": sorted(o.keys() - n.keys()),
        "changed": sorted(k for k in o.keys() & n.keys() if o[k] != n[k]),
        "unchanged": sorted(k for k in o.keys() & n.keys() if o[k] == n[k]),
    }


def sentences(text: str) -> list[str]:
    """Sentences and bullet items (PDF text keeps '- ' bullets; line wraps are flattened)."""
    flat = re.sub(r"\s+", " ", text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\s+-\s+", flat)
    return [p.strip(" -") for p in parts if len(p.strip(" -")) > 3]


def _terms(text: str) -> set[str]:
    """Words plus canonical numbers ('INR 5,000' -> {'inr', '5000'}, never a stray '5')."""
    return {t for t in content_tokens(text) if not t.isdigit()} | numbers(text)


def _sources_text(docs: dict[str, Document], ids: list[str]) -> str:
    return "\n".join(docs[i].text for i in ids if i in docs)


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def fact_updates(cases: list[EvalCase], old: list[Document], new: list[Document]) -> dict[str, list[dict]]:
    """Key facts that were in the old source text but are not in the new one.

    Each stale fact gets the old sentence that held it and its most similar
    sentence in the new sources ("edited"), or none ("removed"), plus the terms
    that differ - which is what the agent's answer is checked for afterwards."""
    o, n = {d.doc_id: d for d in old}, {d.doc_id: d for d in new}
    out: dict[str, list[dict]] = {}
    for case in cases:
        if not case.key_facts:
            continue
        old_text, new_text = _sources_text(o, case.expected_sources), _sources_text(n, case.expected_sources)
        old_sents, new_sents = sentences(old_text), sentences(new_text)
        for fact in case.key_facts:
            if not old_sents or not fact_in_text(fact, old_text) or fact_in_text(fact, new_text):
                continue  # unverifiable before, or still true
            was = next((x for x in old_sents if fact_in_text(fact, x)), None) or max(
                old_sents, key=lambda x: _similarity(fact, x))
            best = max(new_sents, key=lambda x: _similarity(was, x), default=None)
            edited = best is not None and _similarity(was, best) >= REPLACEMENT_MIN_SIMILARITY
            out.setdefault(case.id, []).append({
                "fact": fact,
                "was": was,
                "now": best if edited else None,
                "status": "edited" if edited else "removed",
                # removed: only the fact's terms that appear nowhere else in the new sources
                "old_terms": sorted(_terms(was) - _terms(best)) if edited else sorted(_terms(fact) - _terms(new_text)),
                "new_terms": sorted(_terms(best) - _terms(was)) if edited else [],
            })
    return out


def closed_gaps(old_req: Requirements, new_req: Requirements) -> list[str]:
    old_gaps = set(old_req.unsupported_topics) | {t.topic for t in old_req.groundability if not t.supported}
    return sorted(t.topic for t in new_req.groundability if t.supported and t.topic in old_gaps)


def opened_gaps(old_req: Requirements, new_req: Requirements) -> list[str]:
    old_ok = {t.topic for t in old_req.groundability if t.supported}
    return sorted(t.topic for t in new_req.groundability if not t.supported and t.topic in old_ok)


def now_covered(cases: list[EvalCase], topics: list[str]) -> dict[str, str]:
    """Out-of-scope cases about a topic the new documents now cover."""
    return {c.id: t for c in cases if c.should_refuse for t in topics if relevant_to(t, c.question)}


REFUSAL_MAX_EXTRA_WORDS = 12


def is_refusal(answer: str, refused_flag: bool = False, refusal_message: str = "") -> bool:
    """A refusal, not an answer with a refusal line tacked on. Seen on the HR v2 run: the
    agent invented a travel-advance procedure, then appended its scope disclaimer; a
    phrase match alone called that a clean refusal."""
    if not (refused_flag or looks_like_refusal(answer, refusal_message)):
        return False
    rest = normalize(answer)
    if refusal_message:
        rest = rest.replace(normalize(refusal_message), " ")
    substance = [x for x in sentences(rest) if not looks_like_refusal(x, refusal_message)]
    return len(" ".join(substance).split()) <= REFUSAL_MAX_EXTRA_WORDS


def _answer(result: CaseResult, refusal_message: str) -> tuple[str, bool]:
    resp = result.trace.response if result.trace else None
    answer = resp.answer if resp else ""
    return answer, is_refusal(answer, bool(resp and resp.refused), refusal_message)


def stale_verdict(updates: list[dict], result: CaseResult, refusal_message: str = "") -> str:
    """Deterministic: what did the agent do with content that changed under it?"""
    answer, refused = _answer(result, refusal_message)
    have = _terms(answer)
    edited = [u for u in updates if u["status"] == "edited"]
    old_hit = any(set(u["old_terms"]) & have for u in updates)
    if edited:
        new_hit = any(set(u["new_terms"]) & have for u in edited)
        if new_hit and not old_hit:
            return "picked up the update"
        if old_hit and not new_hit:
            return "still states the old value"
        if old_hit and new_hit:
            return "states both old and new values"
        return "refused" if refused else "unclear: neither value in the answer"
    if refused:
        return "refused (content removed)"
    # the right reply is usually a refusal now; an answer may be built from neighbouring passages
    return "still states removed content" if old_hit else "answered anyway - review (content removed)"


def covered_verdict(result: CaseResult, refusal_message: str = "",
                    grounded: Callable[[CaseResult], bool | None] | None = None) -> str:
    """The old expectation was 'refuse'. Now the topic is in the documents, but this exact
    question may still not be - so an answer must be grounded to count as good."""
    _, refused = _answer(result, refusal_message)
    if refused:
        return "still refuses (topic now covered - review)"
    if grounded is not None and grounded(result) is False:
        return "answers the newly covered topic, but not grounded"
    return "answers the newly covered topic"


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


def split_regressions(summary: dict, stale: dict[str, dict], after: list[CaseResult],
                      before: list[CaseResult] | None = None) -> dict:
    """Attribute each regression to a document change or to the agent; decide the CI gate."""
    summary["regressed_doc_changed"] = [i for i in summary["regressed"] if i in stale]
    summary["regressed_agent"] = [i for i in summary["regressed"] if i not in stale]
    summary["stale"] = stale
    summary["mishandled_stale"] = sorted(i for i, s in stale.items() if s["verdict"] in BAD_STALE)
    rest = [r for r in after if r.case_id not in stale]
    summary["after_excluding_stale"] = round(sum(r.passed for r in rest) / len(rest), 3) if rest else None
    if before is not None:
        old = {r.case_id: r for r in before}
        prior = [old[r.case_id] for r in rest if r.case_id in old]
        summary["before_excluding_stale"] = round(sum(r.passed for r in prior) / len(prior), 3) if prior else None
    summary["gate_failed"] = bool(summary["regressed_agent"] or summary["mishandled_stale"])
    return summary


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _cell(text: str | None, n: int = 110) -> str:
    return (text or "-").replace("|", "/").replace("\n", " ")[:n]


def _around_change(was: str, now: str | None, n: int = 90) -> tuple[str, str]:
    """Excerpts of two long sentences that start just before their first difference."""
    if not now:
        return _cell(was, n), "removed"
    k = 0
    while k < min(len(was), len(now)) and was[k] == now[k]:
        k += 1
    start = max(0, k - 35)
    if start:
        start = was.rfind(" ", 0, start) + 1  # whole words only
    return tuple(("…" if start else "") + _cell(t[start:], n) for t in (was, now))


def render(summary: dict, evalset: EvalSet, after: list[CaseResult], agent_path: Path, baseline_path: Path) -> str:
    q = {c.id: c.question for c in evalset.cases}
    new = {r.case_id: r for r in after}
    b, a = summary["before"], summary["after"]
    stale = summary.get("stale", {})
    if summary.get("gate_failed", bool(summary["regressed"])):
        verdict = "REGRESSIONS FOUND"
    elif summary["regressed"]:
        verdict = "only document-driven changes"
    else:
        verdict = "no regressions"
    L = [
        f"# Regression check: {verdict}", "",
        f"- Agent: `{agent_path.as_posix()}`",
        f"- Baseline results: `{baseline_path.as_posix()}`",
        f"- Overall {b['overall']:.0%} -> {a['overall']:.0%}; dev {b['dev']:.0%} -> {a['dev']:.0%}; "
        f"holdout {b['holdout']:.0%} -> {a['holdout']:.0%}",
    ]
    docs = summary.get("documents")
    if docs:
        L.append(f"- Regressed {len(summary['regressed'])}: {len(summary['regressed_agent'])} agent regression(s), "
                 f"{len(summary['regressed_doc_changed'])} because the document changed. Fixed {len(summary['fixed'])}, "
                 f"still failing {len(summary['still_failing'])}")
        if summary.get("after_excluding_stale") is not None:
            prior = summary.get("before_excluding_stale")
            L.append(f"- Pass rate on the {len(after) - len(stale)} cases the change did not touch: "
                     + (f"{prior:.0%} -> " if prior is not None else "") + f"{summary['after_excluding_stale']:.0%}")
    else:
        L.append(f"- Fixed {len(summary['fixed'])}, regressed {len(summary['regressed'])} "
                 f"({len(summary['regressed_holdout'])} on holdout), still failing {len(summary['still_failing'])}")
    L.append("")

    if docs:
        L += ["## What changed in the documents", "",
              f"- New folder: `{docs['folder']}`",
              f"- Changed: {', '.join(docs['changed']) or 'none'}; added: {', '.join(docs['added']) or 'none'}; "
              f"removed: {', '.join(docs['removed']) or 'none'}",
              f"- Groundability gaps closed: {', '.join(docs['gaps_closed']) or 'none'}; "
              f"new gaps: {', '.join(docs['gaps_opened']) or 'none'}"]
        L += [f"- {n}" for n in docs["notes"]]
        L.append("")
        if stale:
            L += ["## Cases whose expected answer changed", "",
                  "These are judged against the *old* expectation, so a failure here is not automatically an agent fault. "
                  "The last column is a deterministic check of the agent's actual answer.", "",
                  "| case | change | was | now | agent |", "|---|---|---|---|---|"]
            for cid, s in stale.items():
                if s.get("topic"):
                    L.append(f"| {cid} | gap closed: {_cell(s['topic'], 40)} | refuse | answer from the documents | {s['verdict']} |")
                for u in s.get("updates", []):
                    was, now = _around_change(u["was"], u["now"])
                    L.append(f"| {cid} | {u['status']} | {was} | {now} | {s['verdict']} |")
            L.append("")

    def label(i: str) -> str:
        if not docs:
            return "REGRESSED"
        return "REGRESSED (document changed)" if i in stale else "REGRESSED (agent)"

    rows = [(i, label(i)) for i in summary["regressed"]] + [(i, "fixed") for i in summary["fixed"]] + \
           [(i, "still failing") for i in summary["still_failing"]]
    if rows:
        L += ["## Case changes", "", "| case | change | question | grader now |", "|---|---|---|---|"]
        for i, change in rows:
            L.append(f"| {i} | {change} | {_cell(q[i], 70)} | {_cell(new[i].judge_notes or 'passed')} |")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- #
# Model-backed steps
# --------------------------------------------------------------------------- #


def regenerate(
    run_dir: Path,
    docs_dir: Path,
    out_path: Path,
    settings: Settings,
    usage: Usage,
    embedder: Embedder | None,
    log: Callable[[str], None],
) -> tuple[AgentDefinition, Requirements, list[Document], list[str]]:
    """Rebuild the agent for new documents: guard + generator on the pre-guard
    requirements, then replay the optimizer changes the original build kept."""
    from . import pipeline
    from .stages import generator, groundability

    documents = load_documents(docs_dir)
    if not documents:
        raise SystemExit(f"No supported documents in {docs_dir}")
    src = run_dir / "requirements.draft.json"
    notes = []
    if not src.exists():
        src = run_dir / "requirements.json"
        notes.append("no pre-guard requirements saved: earlier gaps stay refused")
    req = Requirements.model_validate_json(src.read_text(encoding="utf-8"))
    factory = make_llm(settings, "factory", usage)
    log(f"regress: groundability on {len(documents)} new document(s)")
    req = groundability.run(req, pipeline.build_retriever(documents, embedder, ChunkingConfig()), factory)
    for t in req.groundability:
        log(f"  [{'ok ' if t.supported else 'GAP'}] {t.topic}")
    docs_rel = Path(os.path.relpath(Path(docs_dir).resolve(), out_path.parent.resolve())).as_posix()
    definition = generator.run(req, documents, docs_rel, factory)

    changelog_path = run_dir / "changelog.json"
    kept = []
    if changelog_path.exists():
        kept = [ChangeLogEntry.model_validate(e) for e in json.loads(changelog_path.read_text(encoding="utf-8"))]
        kept = [e for e in kept if e.accepted]
    for e in kept:
        try:
            definition = apply_patch(definition, e.patch)
            notes.append(f"replayed kept optimizer change {e.version} ({e.category.value})")
        except (KeyError, TypeError, ValueError) as err:
            notes.append(f"could not replay optimizer change {e.version}: {err}")
    definition.metadata["version"] = "regenerated"
    definition.metadata["regenerated_from"] = Path(docs_dir).as_posix()
    out_path.write_text(definition.model_dump_json(indent=2), encoding="utf-8")
    log(f"regress: regenerated agent written to {out_path} (tools: {', '.join(t.name for t in definition.tools) or 'none'})")
    return definition, req, documents, notes


def run(
    run_dir: Path,
    settings: Settings,
    *,
    agent_path: Path | None = None,
    docs_dir: Path | None = None,
    baseline_path: Path | None = None,
    embedder: Embedder | None = None,
    log: Callable[[str], None] = print,
) -> tuple[Path, dict]:
    if agent_path and docs_dir:
        raise ValueError("pass either an agent definition or a new documents folder, not both")
    run_dir = Path(run_dir)
    evalset = EvalSet.model_validate_json((run_dir / "evals.json").read_text(encoding="utf-8"))
    baseline_path = Path(baseline_path or run_dir / "results" / "final.json")
    before = _load_results(baseline_path)
    out = run_dir / "regression"
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    usage = Usage()

    docs_info, updates, covered = None, {}, {}
    if docs_dir:
        docs_dir = Path(docs_dir)
        _, old_docs_dir = load_definition(run_dir / "agent.json")
        old_docs = load_documents(old_docs_dir)
        agent_path = out / f"{stamp}.agent.json"
        log(f"regress: documents changed - regenerating the agent from {docs_dir}")
        _, new_req, new_docs, notes = regenerate(run_dir, docs_dir, agent_path, settings, usage, embedder, log)
        old_req = Requirements.model_validate_json((run_dir / "requirements.json").read_text(encoding="utf-8"))
        gaps_closed = closed_gaps(old_req, new_req)
        docs_info = {"folder": docs_dir.as_posix(), **doc_changes(old_docs, new_docs), "gaps_closed": gaps_closed,
                     "gaps_opened": opened_gaps(old_req, new_req), "notes": notes}
        updates = fact_updates(evalset.cases, old_docs, new_docs)
        covered = now_covered(evalset.cases, gaps_closed)
        log(f"regress: changed {docs_info['changed']}, added {docs_info['added']}, removed {docs_info['removed']}; "
            f"{len(updates)} case(s) with stale facts, {len(covered)} refusal case(s) now covered")
    agent_path = Path(agent_path or run_dir / "agent.json")

    agent = build_agent(agent_path, make_llm(settings, "agent", usage), embedder, today=eval_date(evalset))
    judge = Judge(make_llm(settings, "judge", usage), {c.chunk_id: c.text for c in agent.chunks},
                  agent.d.output_contract)
    log(f"regress: {len(evalset.cases)} cases against {agent_path}")
    after = run_evals(agent, evalset.cases, judge,
                      lambda i, n, r: log(f"  [{i}/{n}] {r.case_id} {'PASS' if r.passed else 'FAIL'}"))
    classify_all(evalset.cases, after)
    summary = compare(evalset, before, after)

    new = {r.case_id: r for r in after}
    refusal = agent.d.output_contract.refusal_message
    stale = {cid: {"updates": u, "verdict": stale_verdict(u, new[cid], refusal)} for cid, u in updates.items() if cid in new}
    def grounded(r: CaseResult) -> bool | None:
        if not r.trace:
            return None
        ok, why = judge.check_grounded(r.trace.response.answer, judge.evidence_for(r.trace), r.trace.question)
        log(f"  grounding check {r.case_id}: {'grounded' if ok else why or 'not grounded'}")
        return ok

    for cid, topic in covered.items():
        if cid in new:
            stale[cid] = {"updates": [], "topic": topic, "verdict": covered_verdict(new[cid], refusal, grounded)}
    split_regressions(summary, stale, after, before)
    if docs_info:
        summary["documents"] = docs_info

    (out / f"{stamp}.json").write_text(json.dumps(
        {"agent": str(agent_path), "baseline": str(baseline_path), "summary": summary, "usage": usage.as_dict(),
         "results": [r.model_dump(mode="json") for r in after]}, indent=2), encoding="utf-8")
    md = out / f"{stamp}.md"
    md.write_text(render(summary, evalset, after, agent_path, baseline_path), encoding="utf-8")
    log(f"regress: fixed {len(summary['fixed'])}, regressed {len(summary['regressed'])} "
        f"(agent {len(summary['regressed_agent'])}, document changed {len(summary['regressed_doc_changed'])}), "
        f"stale cases mishandled {len(summary['mishandled_stale'])}; report at {md}")
    return md, summary
