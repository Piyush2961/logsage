"""Application service shared by the REST API (and later the MCP server).

It ties triage, history storage and the knowledge base together, including the feedback
loop: feedback with a confirmed fix becomes a resolved ``Incident``, so the next run with the
same signature is answered from the cache, and similar runs retrieve it.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from logsage.llm.triage import TriageService
from logsage.models import (
    Feedback,
    FeedbackRecord,
    FeedbackResponse,
    Incident,
    TriageRecord,
    TriageRequest,
)
from logsage.retrieval.hybrid import HybridRetriever
from logsage.storage.repository import Repository

FEEDBACK_PREFIX = "fb-"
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
