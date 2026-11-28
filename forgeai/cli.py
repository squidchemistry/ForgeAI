"""`forge` command line."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import httpx
import typer
from rich.console import Console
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
    config: Optional[Path] = None,
):
    """Run the factory end to end."""
    from .pipeline import build as run_build

    s = load_settings(config)
    root = run_build(brief, docs, out, s, answers_file=answers, auto=auto, review=review, max_iters=max_iters)
    console.print(f"[green]artifacts written to {root}[/green]")


if __name__ == "__main__":
    app()
