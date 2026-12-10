"""Phase 2 acceptance: extraction on the 32 sample logs."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import pytest
from typer.testing import CliRunner

from logsage.cli import app
from logsage.ingest.extractor import Extraction, extract
from logsage.ingest.signature import normalize

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample_logs"
MANIFEST = [
    json.loads(line)
    for line in (SAMPLE_DIR / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
# Long key lines are truncated in signatures; compare this many leading characters.
MAX_PREFIX = 150
# Logs where the extractor reasonably picks a different main line than the manifest's
# hand-chosen key line (both lines are in the extracted text; see test below).
ALTERNATE_PRIMARY = {
    "jenkins_git_clone_timeout": "hudson.plugins.git.GitException: Failed to fetch from",
    "orchestrix_async_test_not_awaited": "pytest.PytestUnraisableExceptionWarning",
}


@cache
def _extract(file: str) -> Extraction:
    return extract((SAMPLE_DIR / file).read_text(encoding="utf-8"))


def _ids(row: dict[str, object]) -> str:
    return str(row["file"]).removesuffix(".log")


@pytest.mark.parametrize("row", MANIFEST, ids=_ids)
def test_extraction_is_small_and_keeps_the_key_line(row: dict[str, object]) -> None:
    ex = _extract(str(row["file"]))
    assert 0 < ex.line_count < 300
    assert str(row["key_line"]) in ex.text
    assert "\x1b[" not in ex.text


@pytest.mark.parametrize("row", MANIFEST, ids=_ids)
def test_primary_signature_matches_key_line(row: dict[str, object]) -> None:
    primary = _extract(str(row["file"])).primary
    assert primary is not None
    name = str(row["file"])[3:].removesuffix(".log")
    if name in ALTERNATE_PRIMARY:
        assert primary.signature.startswith(ALTERNATE_PRIMARY[name])
        return
    key = normalize(str(row["key_line"]))
    assert key in primary.signature or primary.signature.startswith(key[:MAX_PREFIX])


def test_ten_thousand_line_logs_shrink_below_300() -> None:
    large = [row for row in MANIFEST if int(row["lines"]) >= 9_000]
    assert len(large) >= 3
    for row in large:
        ex = _extract(str(row["file"]))
        assert ex.raw_line_count >= 9_000
        assert ex.line_count < 300


def test_signatures_are_stable_across_runs_of_the_same_failure() -> None:
    a = (SAMPLE_DIR / MANIFEST[0]["file"]).read_text(encoding="utf-8")
    b = a.replace("6379", "6380").replace("line 88", "line 91").replace("0x7f", "0x5a")
    assert extract(a).primary == extract(a).primary
    sig_a, sig_b = extract(a).primary, extract(b).primary
    assert sig_a is not None and sig_b is not None
    assert sig_a.signature == sig_b.signature


def test_cli_extract_json() -> None:
    path = SAMPLE_DIR / MANIFEST[0]["file"]
    result = CliRunner().invoke(app, ["extract", "--json", str(path)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["extracted_lines"] < 300
    assert payload["primary_signature"].startswith("redis.exceptions.ConnectionError")


def test_cli_extract_text() -> None:
    path = SAMPLE_DIR / MANIFEST[3]["file"]
    result = CliRunner().invoke(app, ["extract", "--max-lines", "50", str(path)])
    assert result.exit_code == 0, result.output
    assert "make: *** [Makefile:<NUM>: test] Killed" in result.output
