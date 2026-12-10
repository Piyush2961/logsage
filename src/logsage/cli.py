"""Typer CLI entry point (``logsage``). Commands are added phase by phase."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from logsage import __version__
from logsage.config import get_settings
from logsage.ingest.extractor import extract as extract_log

if TYPE_CHECKING:
    from logsage.config import Settings
    from logsage.embeddings.onnx_embedder import OnnxEmbedder
    from logsage.retrieval.hybrid import HybridRetriever

app = typer.Typer(help="LogSage: GenAI CI-failure triage.", no_args_is_help=True)
console = Console()


@app.command()
def version() -> None:
    """Print the LogSage version."""
    console.print(f"logsage {__version__}")


@app.command()
def config() -> None:
    """Show the effective configuration (secrets masked)."""
    table = Table("setting", "value")
    for name, value in get_settings().model_dump().items():
        table.add_row(name, str(value))  # SecretStr dumps as '**********'
    console.print(table)


@app.command()
def extract(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    context: Annotated[int | None, typer.Option(help="Context lines around each error.")] = None,
    max_lines: Annotated[int | None, typer.Option(help="Line budget for all blocks.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON instead of text.")] = False,
) -> None:
    """Clean a log file and print its error blocks and primary signature."""
    settings = get_settings()
    ex = extract_log(
        path.read_text(encoding="utf-8", errors="replace"),
        context=settings.extract_context_lines if context is None else context,
        max_lines=settings.extract_max_lines if max_lines is None else max_lines,
    )
    primary = ex.primary
    if as_json:
        payload = {
            "raw_lines": ex.raw_line_count,
            "clean_lines": ex.clean_line_count,
            "extracted_lines": ex.line_count,
            "primary_signature": primary.signature if primary else None,
            "blocks": [
                {
                    "start": b.start,
                    "end": b.end,
                    "kind": b.kind.name,
                    "signature": b.signature,
                    "text": b.text,
                }
                for b in ex.blocks
            ],
        }
        typer.echo(json.dumps(payload, indent=2))
        return
    console.print(
        f"[bold]{path.name}[/]: {ex.raw_line_count} raw -> {ex.clean_line_count} clean -> "
        f"{ex.line_count} extracted lines in {len(ex.blocks)} block(s)"
    )
    if primary:
        console.print(f"[bold]primary signature:[/] {escape(primary.signature)}", highlight=False)
    for b in ex.blocks:
        console.rule(f"{b.kind.name}  lines {b.start}-{b.end}")
        console.print(b.text, markup=False, highlight=False)


@app.command()
def similarity(
    log_a: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    log_b: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
) -> None:
    """Embed the extracted error blocks of two logs and print their cosine similarity."""
    from logsage.embeddings.onnx_embedder import cosine

    settings = get_settings()
    texts = [
        extract_log(
            p.read_text(encoding="utf-8", errors="replace"),
            context=settings.extract_context_lines,
            max_lines=settings.extract_max_lines,
        ).text
        for p in (log_a, log_b)
    ]
    a, b = _load_embedder(settings).embed(texts)
    typer.echo(f"{cosine(a, b):.4f}")


def _fail(message: str) -> typer.Exit:
    console.print(f"[red]error:[/] {escape(message)}", highlight=False)
    return typer.Exit(1)


def _load_embedder(settings: Settings) -> OnnxEmbedder:
    # Imported lazily so commands that don't embed skip loading onnxruntime.
    from logsage.embeddings.onnx_embedder import EmbedderNotFoundError, load_embedder

    try:
        return load_embedder(settings)
    except EmbedderNotFoundError as exc:
        raise _fail(str(exc)) from exc


def _retriever(settings: Settings) -> HybridRetriever:
    from logsage.retrieval.hybrid import HybridRetriever
    from logsage.retrieval.vector_store import IncidentStore

    store = IncidentStore.from_settings(settings, _load_embedder(settings))
    return HybridRetriever(store, rrf_k=settings.rrf_k)


@app.command()
def seed(
    log_dir: Annotated[
        Path, typer.Option(exists=True, file_okay=False, help="Sample logs + manifest.jsonl.")
    ] = Path("data/sample_logs"),
    reset: Annotated[bool, typer.Option(help="Delete existing incidents first.")] = False,
) -> None:
    """Load the sample incidents into the local knowledge base (idempotent)."""
    from logsage.retrieval.knowledge_base import load_seed_incidents

    settings = get_settings()
    try:
        incidents = load_seed_incidents(log_dir)
    except FileNotFoundError as exc:
        raise _fail(str(exc)) from exc
    retriever = _retriever(settings)
    if reset:
        retriever.store.reset()
    n = retriever.add(incidents)
    console.print(
        f"seeded {n} incidents into {escape(str(settings.chroma_dir))} "
        f"(collection {escape(settings.chroma_collection)}, {retriever.store.count()} total)",
        highlight=False,
    )


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Free text or a log excerpt.")],
    k: Annotated[int | None, typer.Option("-k", help="Number of results.")] = None,
    mode: Annotated[str, typer.Option(help="hybrid, vector or bm25.")] = "hybrid",
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON instead of a table.")] = False,
) -> None:
    """Find past incidents similar to QUERY (vector + BM25, fused with RRF)."""
    from logsage.retrieval.hybrid import MODES

    if mode not in MODES:
        raise _fail(f"--mode must be one of {', '.join(MODES)}")
    settings = get_settings()
    k = settings.top_k if k is None else k
    if k <= 0:
        raise _fail("-k must be positive")
    retriever = _retriever(settings)
    if retriever.store.count() == 0:
        raise _fail("knowledge base is empty; run `logsage seed` first")
    hits = retriever.search(query, k, mode=mode)  # type: ignore[arg-type]  # checked above
    if as_json:
        payload = [
            {
                "incident_id": h.incident.incident_id,
                "score": h.score,
                "vector_rank": h.vector_rank,
                "bm25_rank": h.bm25_rank,
                "similarity": h.similarity,
                **h.incident.model_dump(mode="json", exclude={"incident_id", "excerpt"}),
            }
            for h in hits
        ]
        typer.echo(json.dumps(payload, indent=2))
        return
    if not hits:
        console.print("no matching incidents")
        return
    for n, h in enumerate(hits, start=1):
        ranks = ", ".join(
            f"{name} #{r}" for name, r in (("vec", h.vector_rank), ("bm25", h.bm25_rank)) if r
        )
        console.print(
            f"[bold]{n}. {escape(h.incident.incident_id)}[/]  [cyan]{h.incident.category}[/]  "
            f"score {h.score:.4f} ({ranks})",
            highlight=False,
        )
        console.print(f"   {escape(h.incident.signature)}", highlight=False, overflow="ellipsis")
        console.print(f"   [dim]fix: {escape(h.incident.fix)}[/]", highlight=False)


if __name__ == "__main__":
    app()
