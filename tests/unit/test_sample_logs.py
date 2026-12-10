"""Sanity checks on the committed sample logs and their synthetic ground-truth manifest."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from logsage.models import CATEGORIES

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample_logs"


def _manifest() -> list[dict[str, object]]:
    lines = (SAMPLE_DIR / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_at_least_30_logs() -> None:
    logs = sorted(SAMPLE_DIR.glob("*.log"))
    assert len(logs) >= 30
    assert {row["file"] for row in _manifest()} == {p.name for p in logs}


def test_every_category_is_represented() -> None:
    counts = Counter(str(row["category"]) for row in _manifest())
    assert set(counts) == set(CATEGORIES)
    assert all(counts[c] >= 5 for c in CATEGORIES if c != "unknown")


def test_some_logs_are_large_enough_to_need_extraction() -> None:
    assert sum(1 for row in _manifest() if int(str(row["lines"])) >= 5_000) >= 3


@pytest.mark.parametrize("row", _manifest(), ids=lambda r: str(r["file"]))
def test_key_line_present_and_log_is_noisy(row: dict[str, object]) -> None:
    text = (SAMPLE_DIR / str(row["file"])).read_text(encoding="utf-8")
    assert str(row["key_line"]) in text
    assert "\x1b[" in text  # ANSI colour codes for the cleaner to strip
    assert str(row["run_id"]) in text
