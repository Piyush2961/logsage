"""Typer CLI entry point (``logsage``). Commands are added phase by phase."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, get_args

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
    from logsage.ingest.sources import FetchedLog
    from logsage.llm.client import LLMClient
    from logsage.models import TriageOutcome, TriageRecord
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


def _llm_client(settings: Settings) -> LLMClient:
    from logsage.llm.client import ClaudeClient

    return ClaudeClient(settings)


def _optional_retriever(settings: Settings) -> HybridRetriever | None:
    """The retriever, or ``None`` (with a warning) when the embedder or the KB is missing."""
    try:
        retriever = _retriever(settings)
    except typer.Exit:
        console.print("[yellow]warning:[/] continuing without retrieval", highlight=False)
        return None
    if retriever.store.count() == 0:
        console.print(
            "[yellow]warning:[/] knowledge base is empty (run `logsage seed`); "
            "continuing without similar incidents",
            highlight=False,
        )
    return retriever


def _parse_meta(pairs: list[str]) -> dict[str, str]:
    meta: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise _fail(f"--meta expects key=value, got {pair!r}")
        meta[key.strip()] = value.strip()
    return meta


def _fetch_log(
    settings: Settings, source: str, run: str, *, job: str | None, repo: str | None
) -> FetchedLog:
    from logsage.ingest.sources import (
        GitHubActionsSource,
        JenkinsSource,
        LogSourceError,
        OrchestrixSource,
    )

    try:
        if source == "jenkins":
            return JenkinsSource.from_settings(settings).fetch(job or "", run)
        if source == "github":
            if not (repo := repo or settings.github_repo):
                raise LogSourceError("pass --repo owner/name (or set LOGSAGE_GITHUB_REPO)")
            return GitHubActionsSource.from_settings(settings).fetch(repo, run)
        if source == "orchestrix":
            return OrchestrixSource.from_settings(settings).fetch(run)
    except LogSourceError as exc:
        raise _fail(str(exc)) from exc
    raise _fail("--run needs --source jenkins, github or orchestrix")


async def _store(settings: Settings, record: TriageRecord) -> None:
    """Save to the triage history; a storage failure is a warning, not a failed triage."""
    from pymongo.errors import PyMongoError

    from logsage.service import MEMORY_URL
    from logsage.storage.mongo import MongoRepository

    if settings.mongo_url == MEMORY_URL:
        console.print("[yellow]warning:[/] LOGSAGE_MONGO_URL=memory: --store has no effect")
        return
    repo = MongoRepository.from_settings(settings)
    try:
        await repo.save_triage(record)
    except PyMongoError as exc:
        console.print(f"[yellow]warning:[/] not stored: {escape(str(exc))}", highlight=False)
    finally:
        await repo.close()


@app.command()
def triage(
    path: Annotated[
        Path | None,
        typer.Argument(
            exists=True, dir_okay=False, readable=True, help="Log file (or use --run instead)."
        ),
    ] = None,
    run: Annotated[
        str | None,
        typer.Option(
            help="Fetch this run from --source: Jenkins build number, GitHub Actions run id "
            "or Orchestrix run id."
        ),
    ] = None,
    job: Annotated[
        str | None, typer.Option(envvar="JOB_NAME", help="Jenkins job (default: $JOB_NAME).")
    ] = None,
    repo: Annotated[
        str | None,
        typer.Option(
            envvar="GITHUB_REPOSITORY",
            help="GitHub owner/name (default: $GITHUB_REPOSITORY or LOGSAGE_GITHUB_REPO).",
        ),
    ] = None,
    run_id: Annotated[
        str | None, typer.Option(help="Run id to report under (default: file name / run).")
    ] = None,
    source: Annotated[str, typer.Option(help="jenkins, github, orchestrix or file.")] = "file",
    retrieval: Annotated[str, typer.Option(help="hybrid, vector, bm25 or none.")] = "hybrid",
    cache: Annotated[
        bool, typer.Option(help="Reuse the fix of a resolved incident with the same signature.")
    ] = True,
    meta: Annotated[
        list[str] | None, typer.Option(help="Run metadata as key=value (repeatable).")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the report as JSON.")] = False,
    out: Annotated[
        Path | None, typer.Option(help="Also write the full record as JSON (CI artifact).")
    ] = None,
    store: Annotated[
        bool, typer.Option(help="Save to the triage history (MongoDB) for the API and MCP tools.")
    ] = False,
) -> None:
    """Triage a failed CI log with Claude, grounded in similar past incidents."""
    import asyncio
    from datetime import UTC, datetime

    import anthropic

    from logsage.llm.triage import TriageError, TriageService
    from logsage.models import Source, TriageRecord
    from logsage.retrieval.hybrid import MODES

    if source not in get_args(Source):
        raise _fail(f"--source must be one of {', '.join(get_args(Source))}")
    if retrieval not in (*MODES, "none"):
        raise _fail(f"--retrieval must be one of {', '.join(MODES)}, none")
    if (path is None) == (run is None):
        raise _fail("give a log file or --run (one of them)")
    metadata = _parse_meta(meta or [])
    settings = get_settings()

    if run is not None:
        fetched = _fetch_log(settings, source, run, job=job, repo=repo)
        raw, default_id = fetched.text, fetched.run_id
        metadata = {**fetched.metadata, **metadata}
    else:
        assert path is not None
        raw, default_id = path.read_text(encoding="utf-8", errors="replace"), path.stem

    use_retriever = retrieval != "none" or cache
    service = TriageService(
        settings,
        llm=_llm_client(settings),
        retriever=_optional_retriever(settings) if use_retriever else None,
        mode=None if retrieval == "none" else retrieval,  # type: ignore[arg-type]  # checked above
    )
    try:
        outcome = asyncio.run(
            service.triage(
                raw,
                run_id=run_id or default_id,
                source=source,  # type: ignore[arg-type]  # checked above
                metadata=metadata,
                use_cache=cache,
            )
        )
    except TriageError as exc:
        raise _fail(str(exc)) from exc
    except anthropic.AuthenticationError as exc:
        raise _fail("Anthropic authentication failed; set ANTHROPIC_API_KEY") from exc
    except anthropic.APIStatusError as exc:
        raise _fail(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise _fail(f"could not reach the Anthropic API: {exc}") from exc
    except anthropic.AnthropicError as exc:  # e.g. no credentials configured
        raise _fail(str(exc)) from exc

    record = TriageRecord(
        run_id=run_id or default_id,
        source=source,  # checked above; pydantic validates it too
        metadata=metadata,
        outcome=outcome,
        created_at=datetime.now(UTC),
    )
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if store:
        asyncio.run(_store(settings, record))
    _print_outcome(outcome, as_json=as_json)


def _print_outcome(outcome: TriageOutcome, *, as_json: bool) -> None:
    report = outcome.report
    if as_json:
        typer.echo(report.model_dump_json(indent=2))
        return
    flag = "[red]needs human[/]" if report.needs_human else "[green]auto[/]"
    console.print(
        f"[bold]{escape(report.run_id)}[/]  [cyan]{report.category}[/]  "
        f"confidence {report.confidence:.2f}  {flag}",
        highlight=False,
    )
    console.print(f"[bold]summary:[/] {escape(report.summary)}", highlight=False)
    console.print(f"[bold]root cause:[/] {escape(report.probable_root_cause)}", highlight=False)
    console.print(f"[bold]fix:[/] {escape(report.suggested_fix)}", highlight=False)
    if report.evidence_lines:
        console.print("[bold]evidence:[/]")
        for line in report.evidence_lines:
            console.print(f"  > {escape(line)}", highlight=False, overflow="ellipsis")
    if report.similar_incidents:
        console.print(f"[bold]similar:[/] {escape(', '.join(report.similar_incidents))}")
    if outcome.dropped_evidence:
        console.print(
            f"[yellow]dropped {len(outcome.dropped_evidence)} evidence line(s) "
            "not found in the log[/]"
        )
    if outcome.cached:
        footer = "cached: exact signature match, no LLM call"
    else:
        footer = (
            f"{outcome.model} | {outcome.attempts} attempt(s) | "
            f"{outcome.input_tokens} in / {outcome.output_tokens} out tokens"
        )
    console.print(f"[dim]{escape(footer)} | {outcome.latency_s:.2f}s[/]", highlight=False)


@app.command("eval")
def eval_(
    labeled: Annotated[
        Path, typer.Argument(help="Labeled JSONL (see data/eval/README.md).")
    ] = Path("data/eval/labeled.jsonl"),
    setups: Annotated[
        str, typer.Option(help="Comma-separated: llm, vector, bm25, hybrid.")
    ] = "llm,vector,hybrid",
    limit: Annotated[int | None, typer.Option(help="Only the first N cases.")] = None,
    concurrency: Annotated[int, typer.Option(min=1, help="Parallel Claude calls.")] = 4,
    out: Annotated[Path, typer.Option(help="Where to write the JSON and Markdown report.")] = Path(
        "data/eval/results"
    ),
    dry_run: Annotated[
        bool, typer.Option(help="Build every prompt and estimate cost; no Claude calls.")
    ] = False,
) -> None:
    """Evaluate triage on a labeled set (accuracy, confusion matrix, grounding, cost, latency)."""
    import asyncio

    import anthropic

    from logsage.eval import run_eval as ev

    if not labeled.is_file():
        raise _fail(f"no labeled file at {labeled} (format: data/eval/README.md)")
    try:
        cases = ev.load_cases(labeled)[:limit]
        names = ev.check_setups([s.strip() for s in setups.split(",") if s.strip()])
    except (ev.EvalDataError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    settings = get_settings()
    needs_kb = any(ev.SETUPS[n] is not None for n in names)
    retriever = _retriever(settings) if needs_kb else None
    if retriever is not None and retriever.store.count() == 0:
        raise _fail("knowledge base is empty: run `logsage seed` first")

    if dry_run:
        plan = ev.dry_run(cases, settings=settings, retriever=retriever, setups=names)
        table = Table("log", "signature", *(f"{n} tokens" for n in names), "retrieved (hybrid)")
        for c in plan:
            table.add_row(
                Path(c.log_path).name,
                c.signature[:50],
                *(f"{c.prompt_tokens[n]:,}" for n in names),
                ", ".join(c.retrieved.get("hybrid", [])[:3]),
            )
        console.print(table)
        cost = ev.dry_run_cost(plan, settings)
        calls = len(plan) * len(names)
        estimate = "unknown model price" if cost is None else f"about ${cost:.2f}"
        console.print(
            f"{len(plan)} cases x {len(names)} setups = {calls} triages; {estimate} "
            f"(assumes {ev.ASSUMED_OUTPUT_TOKENS:,} output tokens each, no retries)",
            highlight=False,
        )
        return

    try:
        report = asyncio.run(
            ev.run_eval(
                cases,
                settings=settings,
                llm=_llm_client(settings),
                retriever=retriever,
                setups=names,
                concurrency=concurrency,
                labeled_file=str(labeled),
            )
        )
    except anthropic.AuthenticationError as exc:
        raise _fail("Anthropic authentication failed; set ANTHROPIC_API_KEY") from exc
    except anthropic.AnthropicError as exc:  # e.g. no credentials configured
        raise _fail(str(exc)) from exc
    ev.write_report(report, out)
    typer.echo(ev.render_markdown(report))
    console.print(f"[dim]written to {escape(str(out))}/ (latest.md, latest.json)[/]")


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
    reload: Annotated[bool, typer.Option(help="Reload on code changes (dev).")] = False,
) -> None:
    """Run the REST API (POST /triage, POST /feedback, GET /incidents)."""
    import uvicorn

    if host not in ("127.0.0.1", "localhost", "::1") and get_settings().api_token is None:
        console.print(
            "[yellow]warning:[/] binding to a non-local address without LOGSAGE_API_TOKEN; "
            "anyone who can reach it can spend API credits and write incidents",
            highlight=False,
        )
    uvicorn.run("logsage.api:create_app", factory=True, host=host, port=port, reload=reload)


@app.command()
def mcp() -> None:
    """Run the MCP server over stdio (for Claude Desktop, Claude Code and Cursor)."""
    from logsage.mcp_server import main

    main()


if __name__ == "__main__":
    app()


@app.command()
def dashboard(
    api: Annotated[str, typer.Option(help="LogSage REST API URL.")] = "http://127.0.0.1:8000",
    port: Annotated[int, typer.Option(help="Dashboard port.")] = 8501,
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
) -> None:
    """Open the Streamlit dashboard (needs the `dashboard` dependency group and a running API)."""
    import importlib.util
    import os
    import subprocess
    import sys

    if importlib.util.find_spec("streamlit") is None:
        raise _fail("streamlit is not installed: run `uv sync --group dashboard`")
    script = Path(__file__).parent / "dashboard" / "app.py"
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(script),
        "--server.address", host, "--server.port", str(port),
        "--browser.gatherUsageStats", "false",
    ]  # fmt: skip
    env = {**os.environ, "LOGSAGE_DASHBOARD_API_URL": api}
    raise typer.Exit(subprocess.call(cmd, env=env))
