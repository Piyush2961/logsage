from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from logsage.models import CATEGORIES, Incident, LogChunk, TriageReport


def _report(**overrides: object) -> TriageReport:
    data: dict[str, object] = {
        "run_id": "orx-1",
        "category": "infrastructure",
        "confidence": 0.9,
        "summary": "Redis was down.",
        "probable_root_cause": "redis container not running",
        "suggested_fix": "restart redis",
        "evidence_lines": ["redis.exceptions.ConnectionError: Error 111"],
        "similar_incidents": ["INC-1"],
        "needs_human": False,
    }
    data.update(overrides)
    return TriageReport.model_validate(data)


def test_categories_cover_brief() -> None:
    assert set(CATEGORIES) == {
        "infrastructure",
        "flaky_test",
        "test_bug",
        "product_regression",
        "unknown",
    }


def test_triage_report_roundtrip() -> None:
    report = _report()
    assert TriageReport.model_validate_json(report.model_dump_json()) == report


@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_confidence_bounds(confidence: float) -> None:
    with pytest.raises(ValidationError):
        _report(confidence=confidence)


def test_rejects_unknown_category() -> None:
    with pytest.raises(ValidationError):
        _report(category="network")


def test_schema_is_usable_as_tool_input() -> None:
    schema = TriageReport.model_json_schema()
    assert schema["type"] == "object"
    assert schema["properties"]["category"]["enum"] == list(CATEGORIES)
    assert {"run_id", "category", "confidence", "needs_human"} <= set(schema["required"])


def test_log_chunk_requires_text_and_is_frozen() -> None:
    with pytest.raises(ValidationError):
        LogChunk(source="jenkins", run_id="1", text="", signature="x")
    chunk = LogChunk(source="jenkins", run_id="1", text="boom", signature="RuntimeError: boom")
    with pytest.raises(ValidationError):
        chunk.text = "other"  # type: ignore[misc]


def test_incident_resolved_flag() -> None:
    base = {
        "incident_id": "INC-1",
        "signature": "KeyError: <STR>",
        "excerpt": "KeyError: 'duration'",
        "category": "product_regression",
        "root_cause": "field renamed",
        "fix": "read duration_s",
    }
    assert not Incident.model_validate(base).is_resolved
    assert Incident.model_validate({**base, "resolved_at": datetime.now(UTC)}).is_resolved
