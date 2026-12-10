"""MCP server (stdio): LogSage tools for Claude Desktop, Claude Code and Cursor.

Run with ``logsage mcp`` or ``python -m logsage.mcp_server``. Register it, for example:
``claude mcp add logsage -- uv --directory /path/to/logsage run logsage mcp``.

Tools that read a log file only accept paths inside ``LOGSAGE_MCP_LOG_ROOTS`` (default: the
working directory), so a prompt-injected request cannot make the server read arbitrary files.
``record_fix`` changes the knowledge base, so it is only registered when
``LOGSAGE_ENABLE_WRITE_TOOLS=true``.

Written against the MCP Python SDK 2.x, where ``FastMCP`` became ``MCPServer``.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path

import anthropic
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pymongo.errors import PyMongoError

from logsage import __version__
from logsage.config import Settings, get_settings
from logsage.ingest.extractor import extract
from logsage.llm.triage import TriageError
from logsage.models import (
    MAX_LOG_CHARS,
    Category,
    ErrorBlockView,
    Feedback,
    FeedbackResponse,
    LogExcerpt,
    RecentFailure,
    SimilarFailure,
    Source,
    TriageRecord,
    TriageRequest,
)
from logsage.retrieval.hybrid import Mode
from logsage.service import (
    KnowledgeBaseUnavailableError,
    LogSageService,
    RunNotFoundError,
    build_service,
)

log = logging.getLogger("logsage.mcp")

INSTRUCTIONS = """\
LogSage triages failed CI runs. It extracts the error lines from a log, finds similar past
failures in a knowledge base of known incidents and fixes, and asks Claude for a structured
report: category (infrastructure, flaky_test, test_bug, product_regression, unknown),
root cause, fix, verbatim evidence lines and a needs_human flag.
Use triage_log for a log file or pasted log text, search_similar_failures to ask whether
something has happened before, and get_triage / list_recent_failures for history."""

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)

ServiceFactory = Callable[[], Awaitable[LogSageService]]


class LogRoots:
    """Resolves user-supplied paths, refusing anything outside the allowed roots."""

    def __init__(self, roots: list[Path]) -> None:
        self.roots = [r.expanduser().resolve() for r in roots]

    def resolve(self, path: str) -> Path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = self.roots[0] / candidate
        resolved = candidate.resolve()
        if not any(resolved.is_relative_to(root) for root in self.roots):
            allowed = ", ".join(str(r) for r in self.roots)
            raise ToolError(f"{path} is outside the allowed log folders ({allowed})")
        if not resolved.is_file():
            raise ToolError(f"no such log file: {path}")
        return resolved

    def read(self, path: str) -> str:
        resolved = self.resolve(path)
        with resolved.open(encoding="utf-8", errors="replace") as fh:
            text = fh.read(MAX_LOG_CHARS + 1)
        if len(text) > MAX_LOG_CHARS:
            raise ToolError(f"{path} is larger than {MAX_LOG_CHARS} characters")
        return text


def _tool_error(exc: Exception) -> ToolError:
    """Turn expected failures into messages the model can act on."""
    if isinstance(exc, TriageError):
        return ToolError(f"triage failed: {exc}")
    if isinstance(exc, RunNotFoundError):
        return ToolError(f"run {exc.args[0]!r} has not been triaged yet; call triage_log first")
    if isinstance(exc, KnowledgeBaseUnavailableError):
        return ToolError(f"{exc} (export the embedder and run `logsage seed`)")
    if isinstance(exc, anthropic.APIStatusError | anthropic.APIConnectionError):
        return ToolError("the Claude API request failed; try again later")
    if isinstance(exc, anthropic.AnthropicError):
        return ToolError(str(exc))
    if isinstance(exc, PyMongoError):
        return ToolError("the triage history store (MongoDB) is unavailable")
    raise exc


_EXPECTED = (
    TriageError,
    RunNotFoundError,
    KnowledgeBaseUnavailableError,
    anthropic.AnthropicError,
    PyMongoError,
)


def create_server(
    service_factory: ServiceFactory | None = None, settings: Settings | None = None
) -> MCPServer:
    """Build the server. The service is created on the first tool call and then reused."""
    settings = settings or get_settings()
    roots = LogRoots(settings.mcp_log_roots)
    factory = service_factory or (lambda: build_service(settings, memory_fallback=True))
    lock = asyncio.Lock()
    holder: list[LogSageService] = []

    async def service() -> LogSageService:
        async with lock:
            if not holder:
                holder.append(await factory())
            return holder[0]

    mcp = MCPServer("logsage", version=__version__, instructions=INSTRUCTIONS)

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, openWorldHint=True))
    async def triage_log(
        log_path: str | None = None,
        log_text: str | None = None,
        run_id: str | None = None,
        source: Source = "file",
        use_cache: bool = True,
    ) -> TriageRecord:
        """Triage a failed CI run from a log file path or pasted log text.

        Returns the category, root cause, suggested fix, verbatim evidence lines, the ids of
        similar past incidents and whether a human should look. The result is saved to the
        triage history. Give exactly one of log_path and log_text. run_id defaults to the
        file name. Set use_cache=false to ask Claude even when a known fix matches exactly.
        """
        if (log_path is None) == (log_text is None):
            raise ToolError("give exactly one of log_path and log_text")
        if log_path is not None:
            text = roots.read(log_path)
            run = run_id or Path(log_path).stem
        else:
            text = log_text or ""
            run = run_id or "pasted-log"
        if not text.strip():
            raise ToolError("the log is empty")
        if len(text) > MAX_LOG_CHARS:
            raise ToolError(f"the log is larger than {MAX_LOG_CHARS} characters")
        request = TriageRequest(log=text, run_id=run, source=source, use_cache=use_cache)
        try:
            return await (await service()).triage(request)
        except _EXPECTED as exc:
            raise _tool_error(exc) from exc

    @mcp.tool(annotations=READ_ONLY)
    async def search_similar_failures(
        query: str, k: int = 5, mode: Mode = "hybrid"
    ) -> list[SimilarFailure]:
        """Find known past failures similar to an error message or log excerpt.

        Each result has the incident (signature, category, root cause, fix, excerpt) and its
        rank in the vector and keyword (BM25) searches. mode: hybrid, vector or bm25.
        """
        if not 1 <= k <= 20:
            raise ToolError("k must be between 1 and 20")
        svc = await service()
        if svc.retriever is None:
            raise _tool_error(KnowledgeBaseUnavailableError("knowledge base is not available"))
        hits = svc.retriever.search(query, k, mode=mode)
        return [
            SimilarFailure(
                incident=h.incident,
                score=h.score,
                vector_rank=h.vector_rank,
                bm25_rank=h.bm25_rank,
            )
            for h in hits
        ]

    @mcp.tool(annotations=READ_ONLY)
    async def get_run_log_excerpt(log_path: str) -> LogExcerpt:
        """Reduce a CI log file to its error blocks (tracebacks, failed tests, error lines).

        Use it to read what actually failed without loading the whole log.
        """
        ex = extract(
            roots.read(log_path),
            context=settings.extract_context_lines,
            max_lines=settings.extract_max_lines,
        )
        primary = ex.primary
        return LogExcerpt(
            primary_signature=primary.signature if primary else "",
            raw_lines=ex.raw_line_count,
            clean_lines=ex.clean_line_count,
            blocks=[
                ErrorBlockView(kind=b.kind.name, signature=b.signature, text=b.text)
                for b in ex.blocks
            ],
        )

    @mcp.tool(annotations=READ_ONLY)
    async def list_recent_failures(since_hours: float = 24, limit: int = 20) -> list[RecentFailure]:
        """List runs triaged in the last since_hours hours, newest first."""
        if since_hours <= 0 or not 1 <= limit <= 200:
            raise ToolError("since_hours must be positive and limit between 1 and 200")
        try:
            records = await (await service()).recent(since_hours=since_hours, limit=limit)
        except _EXPECTED as exc:
            raise _tool_error(exc) from exc
        return [
            RecentFailure(
                run_id=r.run_id,
                source=r.source,
                category=r.outcome.report.category,
                confidence=r.outcome.report.confidence,
                needs_human=r.outcome.report.needs_human,
                summary=r.outcome.report.summary,
                created_at=r.created_at,
            )
            for r in records
        ]

    @mcp.tool(annotations=READ_ONLY)
    async def get_triage(run_id: str) -> TriageRecord:
        """Return the latest stored triage report for a run."""
        try:
            record = await (await service()).latest(run_id)
        except _EXPECTED as exc:
            raise _tool_error(exc) from exc
        if record is None:
            raise _tool_error(RunNotFoundError(run_id))
        return record

    if settings.enable_write_tools:

        @mcp.tool(
            annotations=ToolAnnotations(
                readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False
            )
        )
        async def record_fix(
            run_id: str, category: Category, fix: str, root_cause: str | None = None
        ) -> FeedbackResponse:
            """Record the confirmed fix for a triaged run.

            Adds (or updates) a resolved incident in the knowledge base, so the next run with
            the same error gets this fix. Only call it when the user confirms the fix.
            """
            if not fix.strip():
                raise ToolError("fix must not be empty")
            feedback = Feedback(
                run_id=run_id,
                correct_category=category,
                actual_fix=fix.strip(),
                root_cause=root_cause.strip() if root_cause and root_cause.strip() else None,
            )
            try:
                return await (await service()).record_feedback(feedback)
            except _EXPECTED as exc:
                raise _tool_error(exc) from exc

    return mcp


def main() -> None:
    # stdout carries the protocol; logs must go to stderr.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(name)s: %(message)s")
    create_server().run("stdio")


if __name__ == "__main__":
    main()
