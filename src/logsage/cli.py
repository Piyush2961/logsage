"""Typer CLI entry point (``logsage``). Commands are added phase by phase."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from logsage import __version__
from logsage.config import get_settings
from logsage.ingest.extractor import extract as extract_log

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


if __name__ == "__main__":
    app()


@app.command()
def similarity(
    log_a: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    log_b: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
) -> None:
    """Embed the extracted error blocks of two logs and print their cosine similarity."""
    # Imported lazily so commands that don't embed skip loading onnxruntime.
    from logsage.embeddings.onnx_embedder import EmbedderNotFoundError, cosine, load_embedder

    settings = get_settings()
    texts = [
        extract_log(
            p.read_text(encoding="utf-8", errors="replace"),
            context=settings.extract_context_lines,
            max_lines=settings.extract_max_lines,
        ).text
        for p in (log_a, log_b)
    ]
    try:
        embedder = load_embedder(settings)
    except EmbedderNotFoundError as exc:
        console.print(f"[red]error:[/] {escape(str(exc))}", highlight=False)
        raise typer.Exit(1) from exc
    a, b = embedder.embed(texts)
    typer.echo(f"{cosine(a, b):.4f}")
