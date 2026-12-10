"""Storage interface for triage history and feedback, plus an in-memory implementation.

``MongoRepository`` (``storage/mongo.py``) is the real one. ``InMemoryRepository`` backs the
unit tests and ``LOGSAGE_MONGO_URL=memory`` (a throwaway store for local demos).
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from logsage.models import FeedbackRecord, TriageRecord


class Repository(Protocol):
    async def ping(self) -> None:
        """Raise if the backing store is unreachable."""

    async def save_triage(self, record: TriageRecord) -> None: ...

    async def latest_triage(self, run_id: str) -> TriageRecord | None: ...

    async def recent_triages(self, *, since: datetime, limit: int) -> list[TriageRecord]:
        """Triages created at or after ``since``, newest first."""
        ...

    async def save_feedback(self, record: FeedbackRecord) -> None: ...

    async def feedback_for(self, run_id: str) -> list[FeedbackRecord]:
        """Feedback for ``run_id``, oldest first."""
        ...

    async def close(self) -> None: ...


class InMemoryRepository:
    def __init__(self) -> None:
        self.triages: list[TriageRecord] = []
        self.feedback: list[FeedbackRecord] = []

    async def ping(self) -> None:
        return None

    async def save_triage(self, record: TriageRecord) -> None:
        self.triages.append(record.model_copy(deep=True))

    async def latest_triage(self, run_id: str) -> TriageRecord | None:
        matches = [r for r in self.triages if r.run_id == run_id]
        return max(matches, key=lambda r: r.created_at) if matches else None

    async def recent_triages(self, *, since: datetime, limit: int) -> list[TriageRecord]:
        recent = [r for r in self.triages if r.created_at >= since]
        return sorted(recent, key=lambda r: r.created_at, reverse=True)[:limit]

    async def save_feedback(self, record: FeedbackRecord) -> None:
        self.feedback.append(record.model_copy(deep=True))

    async def feedback_for(self, run_id: str) -> list[FeedbackRecord]:
        found = [r for r in self.feedback if r.feedback.run_id == run_id]
        return sorted(found, key=lambda r: r.created_at)

    async def close(self) -> None:
        return None
