"""Application service shared by the REST API (and later the MCP server).

It ties triage, history storage and the knowledge base together, including the feedback
loop: feedback with a confirmed fix becomes a resolved ``Incident``, so the next run with the
same signature is answered from the cache, and similar runs retrieve it.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from logsage.config import Settings
from logsage.llm.triage import TriageService
from logsage.models import (
    Feedback,
    FeedbackRecord,
    FeedbackResponse,
    Incident,
    SimilarFailure,
    TriageRecord,
    TriageRequest,
)
from logsage.retrieval.hybrid import HybridRetriever, Mode
from logsage.storage.repository import Repository

log = logging.getLogger("logsage.service")

FEEDBACK_PREFIX = "fb-"
MEMORY_URL = "memory"
_SLUG_RE = re.compile(r"[^a-z0-9]+")


class RunNotFoundError(LookupError):
    """Feedback for a run that was never triaged."""


class KnowledgeBaseUnavailableError(RuntimeError):
    """The knowledge base (embedder or Chroma) is not available."""


def feedback_incident_id(run_id: str) -> str:
    """Stable id per run, so repeated feedback updates the same incident."""
    slug = _SLUG_RE.sub("-", run_id.lower()).strip("-")[:80] or "run"
    digest = hashlib.sha1(run_id.encode()).hexdigest()[:8]
    return f"{FEEDBACK_PREFIX}{slug}-{digest}"


def _utcnow() -> datetime:
    return datetime.now(UTC)


class LogSageService:
    def __init__(
        self,
        *,
        triage: TriageService,
        repo: Repository,
        retriever: HybridRetriever | None,
        clock: Callable[[], datetime] = _utcnow,
    ) -> None:
        self.triage_service = triage
        self.repo = repo
        self.retriever = retriever
        self.clock = clock

    async def triage(self, request: TriageRequest) -> TriageRecord:
        outcome = await self.triage_service.triage(
            request.log,
            run_id=request.run_id,
            source=request.source,
            metadata=request.metadata,
            use_cache=request.use_cache,
        )
        record = TriageRecord(
            run_id=request.run_id,
            source=request.source,
            metadata=request.metadata,
            outcome=outcome,
            created_at=self.clock(),
        )
        await self.repo.save_triage(record)
        return record

    async def latest(self, run_id: str) -> TriageRecord | None:
        return await self.repo.latest_triage(run_id)

    async def recent(self, *, since_hours: float, limit: int) -> list[TriageRecord]:
        since = self.clock() - timedelta(hours=since_hours)
        return await self.repo.recent_triages(since=since, limit=limit)

    async def record_feedback(self, feedback: Feedback) -> FeedbackResponse:
        """Store a correction; with ``actual_fix`` also add/update a resolved incident."""
        triage = await self.repo.latest_triage(feedback.run_id)
        if triage is None:
            raise RunNotFoundError(feedback.run_id)

        incident_id: str | None = None
        if feedback.actual_fix:
            if self.retriever is None:
                raise KnowledgeBaseUnavailableError("knowledge base is not available")
            outcome = triage.outcome
            incident = Incident(
                incident_id=feedback_incident_id(feedback.run_id),
                signature=outcome.signature,
                excerpt=outcome.excerpt,
                category=feedback.correct_category,
                root_cause=feedback.root_cause or outcome.report.probable_root_cause,
                fix=feedback.actual_fix,
                resolved_at=self.clock(),
            )
            self.retriever.add([incident])
            incident_id = incident.incident_id

        await self.repo.save_feedback(
            FeedbackRecord(feedback=feedback, incident_id=incident_id, created_at=self.clock())
        )
        return FeedbackResponse(run_id=feedback.run_id, incident_id=incident_id)

    def incidents(self) -> list[Incident]:
        if self.retriever is None:
            raise KnowledgeBaseUnavailableError("knowledge base is not available")
        return self.retriever.store.all()

    def search(self, query: str, k: int, mode: Mode = "hybrid") -> list[SimilarFailure]:
        """Known incidents similar to ``query`` (shared by the REST API and the MCP server)."""
        if self.retriever is None:
            raise KnowledgeBaseUnavailableError("knowledge base is not available")
        return [
            SimilarFailure(
                incident=h.incident, score=h.score, vector_rank=h.vector_rank, bm25_rank=h.bm25_rank
            )
            for h in self.retriever.search(query, k, mode=mode)
        ]


async def build_service(settings: Settings, *, memory_fallback: bool = False) -> LogSageService:
    """Wire the real dependencies.

    A missing embedder disables retrieval but not triage. If MongoDB is unreachable,
    ``memory_fallback`` keeps history in process memory (used by the MCP server); otherwise
    history calls fail until Mongo is back (the REST API reports 503).
    """
    from pymongo.errors import PyMongoError

    from logsage.embeddings.onnx_embedder import EmbedderNotFoundError, load_embedder
    from logsage.llm.client import ClaudeClient
    from logsage.retrieval.vector_store import IncidentStore
    from logsage.storage.mongo import MongoRepository
    from logsage.storage.repository import InMemoryRepository

    retriever: HybridRetriever | None
    try:
        store = IncidentStore.from_settings(settings, load_embedder(settings))
        retriever = HybridRetriever(store, rrf_k=settings.rrf_k)
    except EmbedderNotFoundError as exc:
        log.warning("retrieval disabled: %s", exc)
        retriever = None

    repo: Repository
    if settings.mongo_url == MEMORY_URL:
        repo = InMemoryRepository()
    else:
        mongo = MongoRepository.from_settings(settings)
        try:
            await mongo.ensure_indexes()
            repo = mongo
        except PyMongoError as exc:
            if memory_fallback:
                log.warning("MongoDB unavailable (%s); keeping history in memory", exc)
                await mongo.close()
                repo = InMemoryRepository()
            else:
                log.warning("MongoDB unavailable at startup (%s); history calls will fail", exc)
                repo = mongo

    triage = TriageService(settings, llm=ClaudeClient(settings), retriever=retriever)
    return LogSageService(triage=triage, repo=repo, retriever=retriever)
