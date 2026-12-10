"""Live Claude triage (needs ANTHROPIC_API_KEY; run with ``pytest -m integration``)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from logsage.config import Settings
from logsage.llm.client import ClaudeClient
from logsage.llm.triage import TriageService

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "sample_logs"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY unset"),
]


@pytest.mark.parametrize(
    ("log", "category"),
    [
        ("02_jenkins_disk_full_docker_build.log", "infrastructure"),
        ("16_github_wrong_expected_value.log", {"test_bug", "product_regression"}),
    ],
)
async def test_live_triage_returns_grounded_report(log: str, category: str | set[str]) -> None:
    settings = Settings()
    service = TriageService(settings, llm=ClaudeClient(settings), mode=None)
    raw = (SAMPLES / log).read_text(encoding="utf-8")
    out = await service.triage(raw, run_id="live", use_cache=False)
    expected = category if isinstance(category, set) else {category}
    assert out.report.category in expected
    assert out.report.evidence_lines, "expected at least one quoted line"
    assert out.dropped_evidence == []
    assert out.input_tokens > 0
