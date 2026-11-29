"""`forge` command line."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import httpx
import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from .config import load_settings
from .docs import chunk_documents, load_documents, profile_corpus
from .llm import LLMError, OllamaEmbedder, make_llm

app = typer.Typer(add_completion=False, help="ForgeAI - the agent that builds agents.")
console = Console()


def _embedder(settings, enabled: bool):
    return OllamaEmbedder(settings) if enabled else None


@app.command()
def doctor(config: Optional[Path] = typer.Option(None, help="path to forgeai.yaml")):
    """Check Ollama is reachable and the configured models are pulled."""
    s = load_settings(config)
    try:
        tags = httpx.get(f"{s.ollama_url}/api/tags", timeout=5).json()
    except httpx.HTTPError as e:
        console.print(f"[red]Ollama not reachable at {s.ollama_url}: {e}[/red]\nStart it with: ollama serve")
        raise typer.Exit(1)
    have = {m["name"] for m in tags.get("models", [])}
    have |= {n.removesuffix(":latest") for n in have}
    ok = True
    for role, model in s.models.model_dump().items():
        present = model in have
        ok &= present
        console.print(f"{'[green]ok[/green]' if present else '[red]missing[/red]'}  {role:8} {model}")
        if not present:
            console.print(f"         ollama pull {model}")
    raise typer.Exit(0 if ok else 1)


@app.command()
def inspect(docs: Path, chunk_size: int = 800, overlap: int = 120):
    """Load a docs folder and show what the factory sees."""
    documents = load_documents(docs)
    table = Table("doc_id", "kind", "chars", "detail")
    for p in profile_corpus(documents):
        detail = f"{p['rows']} rows, cols={p['columns']}" if p["kind"] == "csv" else p["preview"][:80]
        table.add_row(p["doc_id"], p["kind"], str(p["chars"]), detail)
    console.print(table)
    chunks = chunk_documents(documents, chunk_size, overlap)
    console.print(f"{len(chunks)} chunks at size={chunk_size} overlap={overlap}")


@app.command()
def chat(
    agent: Path = typer.Argument(..., help="agent definition JSON"),
    question: Optional[str] = typer.Option(None, "-q", help="ask one question and exit"),
    embeddings: bool = typer.Option(True, help="use dense embeddings (off = BM25 only)"),
    verbose: bool = False,
    config: Optional[Path] = None,
):
    """Chat with any produced agent definition."""
    from .chat import render_trace, repl
    from .runtime import build_agent

    s = load_settings(config)
    try:
        a = build_agent(agent, make_llm(s, "agent"), _embedder(s, embeddings))
    except LLMError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    if question:
        render_trace(a.answer(question), verbose)
    else:
        repl(a)


@app.command()
def build(
    brief: Path = typer.Argument(..., help="brief text file"),
    docs: Path = typer.Argument(..., help="documents folder"),
    out: Path = typer.Option(..., "--out", "-o", help="run directory to write"),
    answers: Optional[Path] = typer.Option(None, help="YAML answers to clarifying questions"),
    auto: bool = typer.Option(False, help="unattended: model answers questions, logged as assumptions"),
    review: bool = typer.Option(False, help="pause to approve/edit requirements.json"),
    max_iters: int = typer.Option(3, max=3),
    max_tokens: Optional[int] = typer.Option(None, help="budget: stop optimizing before this many model tokens"),
    max_minutes: Optional[float] = typer.Option(None, help="budget: stop optimizing before this many minutes"),
    patience: Optional[int] = typer.Option(None, help="stop optimizing after this many iterations in a row "
                                                      "that did not pay for themselves (default 2; 0 = off)"),
    config: Optional[Path] = None,
):
    """Run the factory end to end."""
    from .pipeline import build as run_build

    s = load_settings(config)
    if max_tokens is not None:
        s.budget.max_tokens = max_tokens
    if max_minutes is not None:
        s.budget.max_minutes = max_minutes
    if patience is not None:
        s.budget.patience = patience or None
    root = run_build(brief, docs, out, s, answers_file=answers, auto=auto, review=review, max_iters=max_iters)
    console.print(f"[green]artifacts written to {root}[/green]")


@app.command()
def regress(
    run_dir: Path = typer.Argument(..., help="a finished build's run directory"),
    agent: Optional[Path] = typer.Option(None, help="agent definition to test (default: the run's agent.json)"),
    docs: Optional[Path] = typer.Option(None, help="changed documents folder: regenerate the agent from it, "
                                                   "flag eval cases whose expected facts changed"),
    baseline: Optional[Path] = typer.Option(None, help="results to compare against (default: results/final.json)"),
    embeddings: bool = typer.Option(True, help="use dense embeddings (off = BM25 only)"),
    config: Optional[Path] = None,
):
    """Re-run a build's saved evals against an edited agent, or an agent regenerated from changed
    documents (--docs). Exit 1 on any agent regression or mishandled document change."""
    from . import regress as regression

    if agent and docs:
        raise typer.BadParameter("use --agent or --docs, not both")
    s = load_settings(config)
    md, summary = regression.run(run_dir, s, agent_path=agent, docs_dir=docs, baseline_path=baseline,
                                 embedder=_embedder(s, embeddings), log=lambda m: console.print(escape(m)))
    raise typer.Exit(1 if summary["gate_failed"] else 0)


@app.command()
def rescore(
    run_dir: Path = typer.Argument(..., help="a finished build's run directory"),
    config: Optional[Path] = None,
):
    """Re-apply the current (strict) refusal rule to a run's saved answers; rewrite scores and report."""
    from . import rescore as rescoring

    s = load_settings(config)
    rescoring.run(run_dir, s, log=lambda m: console.print(escape(m)))


@app.command()
def ui(
    port: int = typer.Option(8000, help="port to listen on"),
    runs: Path = typer.Option(Path("runs"), help="folder of run directories to browse"),
    host: str = typer.Option("127.0.0.1", help="interface to bind; anything but localhost forces --read-only"),
    read_only: bool = typer.Option(False, "--read-only", help="public demo: no builds or regression jobs, "
                                                               "rate-limited chat (also FORGE_READ_ONLY=1)"),
    config: Optional[Path] = None,
):
    """Serve the web UI (browse runs, chat with agents, start builds). Local by default."""
    try:
        import uvicorn

        from .web.app import create_app
    except ImportError:
        console.print('[red]The UI needs extra packages: pip install -e ".[ui]"[/red]')
        raise typer.Exit(1)
    read_only = read_only or os.environ.get("FORGE_READ_ONLY", "").lower() in ("1", "true", "yes")
    if host not in ("127.0.0.1", "localhost", "::1") and not read_only:
        console.print("[yellow]Binding beyond localhost: forcing --read-only (builds would expose your model "
                      "server and disk to anyone).[/yellow]")
        read_only = True
    mode = " (read-only public demo)" if read_only else ""
    console.print(f"[bold]ForgeAI UI[/bold] on http://{host}:{port}{mode}  (Ctrl+C to stop)")
    uvicorn.run(create_app(runs, load_settings(config), read_only=read_only), host=host, port=port,
                log_level="warning")


if __name__ == "__main__":
    app()
