"""Minimal generic chat runner (requirement 8)."""

from __future__ import annotations

from rich.console import Console
from rich.markup import escape as esc
from rich.panel import Panel

from .runtime import Agent
from .schemas import RunTrace

console = Console()


def render_trace(trace: RunTrace, verbose: bool = False) -> None:
    r = trace.response
    style = "yellow" if r.refused else "green"
    title = "refused" if r.refused else "answer"
    console.print(Panel(esc(r.answer or "(empty)"), title=title, border_style=style))
    if r.refused and r.refusal_reason:
        console.print(f"[dim]reason: {esc(r.refusal_reason)}[/dim]")
    for c in r.citations:
        console.print(f"  [cyan]{esc(c.doc_id)}[/cyan] {esc('- ' + c.quote[:120]) if c.quote else ''}")
    for tc in trace.tool_calls:
        console.print(f"  [magenta]tool {tc.tool}[/magenta] {esc(str(tc.args))} -> {esc(tc.result[:160])}")
    for v in trace.contract_violations:
        console.print(f"  [red]contract: {esc(v)}[/red]")
    if trace.error:
        console.print(f"  [red]error: {esc(trace.error)}[/red]")
    if verbose:
        for ref in trace.retrieved:
            console.print(f"  [dim]retrieved {ref.chunk_id} ({ref.score})[/dim]")
        console.print(f"  [dim]{trace.latency_s}s[/dim]")


def repl(agent: Agent) -> None:
    console.print(f"[bold]{agent.d.name}[/bold] - {agent.d.description}")
    tools = ", ".join(agent.tools) or "none"
    console.print(f"[dim]{len(agent.documents)} docs, {len(agent.chunks)} chunks, tools: {tools}[/dim]")
    console.print("[dim]/verbose toggles retrieval trace, /quit exits[/dim]\n")
    verbose = False
    while True:
        try:
            q = console.input("[bold]you> [/bold]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q in {"/quit", "/exit"}:
            break
        if q == "/verbose":
            verbose = not verbose
            continue
        render_trace(agent.answer(q), verbose)
