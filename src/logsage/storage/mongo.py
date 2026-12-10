"""MongoDB storage using PyMongo's async API.

The brief names ``motor``; motor reached end of life in May 2026 and PyMongo's own
``AsyncMongoClient`` replaces it, with the same async/await style.

Collections:
- ``triage_reports``: one document per triage (``TriageRecord``), indexed by run and time;
- ``feedback``: one document per correction (``FeedbackRecord``).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pymongo import ASCENDING, DESCENDING, AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase

from logsage.config import Settings
from logsage.models import FeedbackRecord, TriageRecord

TRIAGES = "triage_reports"
FEEDBACK = "feedback"

Doc = dict[str, Any]


def _strip_id(doc: Doc) -> Doc:
    doc.pop("_id", None)
    return doc


class MongoRepository:
    def __init__(self, client: AsyncMongoClient[Doc], db_name: str) -> None:
        self._client = client
        self._db: AsyncDatabase[Doc] = client[db_name]
        self._triages = self._db[TRIAGES]
        self._feedback = self._db[FEEDBACK]

    @classmethod
    def from_settings(cls, settings: Settings, *, timeout_ms: int = 3_000) -> MongoRepository:
        # tz_aware: datetimes come back as UTC-aware, matching what was stored.
        client: AsyncMongoClient[Doc] = AsyncMongoClient(
            settings.mongo_url, tz_aware=True, serverSelectionTimeoutMS=timeout_ms
        )
        return cls(client, settings.mongo_db)

    async def ensure_indexes(self) -> None:
        await self._triages.create_index([("run_id", ASCENDING), ("created_at", DESCENDING)])
        await self._triages.create_index([("created_at", DESCENDING)])
        await self._feedback.create_index(
            [("feedback.run_id", ASCENDING), ("created_at", ASCENDING)]
        )

    async def ping(self) -> None:
        await self._db.command("ping")

    async def save_triage(self, record: TriageRecord) -> None:
        await self._triages.insert_one(record.model_dump())

    async def latest_triage(self, run_id: str) -> TriageRecord | None:
        doc = await self._triages.find_one({"run_id": run_id}, sort=[("created_at", DESCENDING)])
        return TriageRecord.model_validate(_strip_id(doc)) if doc else None

    async def recent_triages(self, *, since: datetime, limit: int) -> list[TriageRecord]:
        cursor = (
            self._triages.find({"created_at": {"$gte": since}})
            .sort("created_at", DESCENDING)
            .limit(limit)
        )
        return [TriageRecord.model_validate(_strip_id(d)) async for d in cursor]

    async def save_feedback(self, record: FeedbackRecord) -> None:
        await self._feedback.insert_one(record.model_dump())

    async def feedback_for(self, run_id: str) -> list[FeedbackRecord]:
        cursor = self._feedback.find({"feedback.run_id": run_id}).sort("created_at", ASCENDING)
        return [FeedbackRecord.model_validate(_strip_id(d)) async for d in cursor]

    async def drop(self) -> None:
        """Delete both collections (tests only)."""
        await self._db.drop_collection(TRIAGES)
        await self._db.drop_collection(FEEDBACK)

    async def close(self) -> None:
        await self._client.close()
