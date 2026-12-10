"""MongoRepository against a real MongoDB (``LOGSAGE_MONGO_URL``, default localhost).

Run with ``pytest -m integration``; skipped when no server answers. Uses a throwaway
database that is dropped afterwards.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
from pymongo.errors import PyMongoError

from logsage.config import Settings
from logsage.models import Feedback, FeedbackRecord, TriageOutcome, TriageRecord, TriageReport
from logsage.storage.mongo import MongoRepository

pytestmark = pytest.mark.integration

T0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)


def _record(run_id: str, at: datetime, category: str = "infrastructure") -> TriageRecord:
    report = TriageReport.model_validate(
        {
            "run_id": run_id,
            "category": category,
            "confidence": 0.8,
            "summary": "s",
            "probable_root_cause": "rc",
            "suggested_fix": "fix",
            "evidence_lines": ["line"],
            "similar_incidents": ["seed-01"],
            "needs_human": False,
        }
    )
    outcome = TriageOutcome(report=report, signature="sig", excerpt="ex", attempts=1)
    return TriageRecord(run_id=run_id, source="jenkins", outcome=outcome, created_at=at)


@pytest.fixture
async def repo() -> AsyncIterator[MongoRepository]:
    settings = Settings(mongo_db=f"logsage_test_{uuid.uuid4().hex[:8]}")
    repo = MongoRepository.from_settings(settings, timeout_ms=1_500)
    try:
        await repo.ping()
    except PyMongoError:
        await repo.close()
        pytest.skip(f"no MongoDB at {settings.mongo_url}")
    await repo.ensure_indexes()
    yield repo
    await repo._client.drop_database(settings.mongo_db)
    await repo.close()


async def test_triage_round_trip(repo: MongoRepository) -> None:
    rec = _record("j-1", T0)
    await repo.save_triage(rec)
    got = await repo.latest_triage("j-1")
    assert got == rec
    assert got is not None and got.created_at.tzinfo is not None
    assert await repo.latest_triage("missing") is None


async def test_latest_and_recent(repo: MongoRepository) -> None:
    await repo.save_triage(_record("j-1", T0, "flaky_test"))
    await repo.save_triage(_record("j-1", T0 + timedelta(minutes=5), "test_bug"))
    await repo.save_triage(_record("j-2", T0 + timedelta(minutes=10)))
    latest = await repo.latest_triage("j-1")
    assert latest is not None and latest.outcome.report.category == "test_bug"

    recent = await repo.recent_triages(since=T0 + timedelta(minutes=1), limit=10)
    assert [(r.run_id, r.created_at) for r in recent] == [
        ("j-2", T0 + timedelta(minutes=10)),
        ("j-1", T0 + timedelta(minutes=5)),
    ]
    assert len(await repo.recent_triages(since=T0, limit=1)) == 1


async def test_feedback(repo: MongoRepository) -> None:
    for i, fix in enumerate(["a", "b"]):
        fb = Feedback(run_id="j-1", correct_category="infrastructure", actual_fix=fix)
        await repo.save_feedback(
            FeedbackRecord(feedback=fb, incident_id="fb-j-1", created_at=T0 + timedelta(minutes=i))
        )
    got = await repo.feedback_for("j-1")
    assert [r.feedback.actual_fix for r in got] == ["a", "b"]
    assert await repo.feedback_for("other") == []
