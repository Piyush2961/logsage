from __future__ import annotations

import pytest

from logsage.ingest.cleaner import (
    clean,
    clean_line,
    clean_lines,
    collapse_repeats,
    resolve_carriage_returns,
    strip_ansi,
    strip_prefixes,
)


def test_strip_ansi_colours_cursor_and_osc_links() -> None:
    raw = "\x1b[1m\x1b[31mFAILED\x1b[0m \x1b[2K\x1b]8;;https://x.y\x07link\x1b]8;;\x07 done"
    assert strip_ansi(raw) == "FAILED link done"


def test_carriage_return_keeps_final_overwrite() -> None:
    assert resolve_carriage_returns("\r 10%\r 50%\r100% done") == "100% done"
    assert resolve_carriage_returns("line with crlf\r") == "line with crlf"
    assert resolve_carriage_returns("\r\r") == ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2026-11-01T02:00:00.1230000Z pytest -q", "pytest -q"),  # GitHub Actions
        ("[2026-11-01T02:00:00.123Z] Running on agent", "Running on agent"),  # Jenkins
        ("2026-11-01 02:00:00,123 INFO  worker-2 | claimed task", "claimed task"),  # Orchestrix
        ("[12:00:01] step 1", "step 1"),
        ("12:00:01.5 step 2", "step 2"),
        ("2026-11-01 02:00:00,123 ERROR worker-2 | boom", "ERROR worker-2 | boom"),  # keep ERROR
        ("no timestamp 12:00:01 here", "no timestamp 12:00:01 here"),
    ],
)
def test_strip_prefixes(raw: str, expected: str) -> None:
    assert strip_prefixes(raw) == expected


def test_indentation_after_timestamp_is_preserved() -> None:
    # Java frames and Python traceback frames are recognised by their indentation.
    assert clean_line("[2026-11-01T02:00:00.123Z] \tat com.acme.Foo.bar(Foo.java:1)") == (
        "\tat com.acme.Foo.bar(Foo.java:1)"
    )
    assert clean_line('2026-11-01T02:00:00Z   File "x.py", line 3') == '  File "x.py", line 3'


@pytest.mark.parametrize(
    "line",
    [
        "  Downloading redis  40%|████      | 40/100",
        "Downloading numpy ━━━━━━━━━━━━━━━━━━━━ 12.4/12.4 MB 61%",
        "\r  0%|          |\r 50%|█████     |\r100%|██████████| 100/100",
    ],
)
def test_progress_bars_are_dropped(line: str) -> None:
    assert clean_line(line) is None


def test_progress_like_text_is_kept() -> None:
    for line in ["===== 3 failed, 97 passed in 2.1s =====", "coverage: 87% of lines", "a | b | c"]:
        assert clean_line(line) == line


def test_collapse_repeats_marks_counts_and_squashes_blank_runs() -> None:
    lines = ["a", "a", "a", "b", "", "", "", "c", "a"]
    assert collapse_repeats(lines) == ["a [×3]", "b", "", "c", "a"]


def test_clean_lines_end_to_end() -> None:
    raw = (
        "\n\n2026-11-01T02:00:00Z \x1b[33mWARNING: pool full\x1b[0m\n"
        "2026-11-01T02:00:01Z \x1b[33mWARNING: pool full\x1b[0m\r\n"
        "2026-11-01T02:00:02Z  Downloading x  50%|█████     | 50/100\n"
        "2026-11-01T02:00:03Z \x1b[31mERROR: boom\x1b[0m   \n\n\n"
    )
    assert clean_lines(raw) == ["WARNING: pool full [×2]", "ERROR: boom"]
    assert clean(raw) == "WARNING: pool full [×2]\nERROR: boom"


def test_clean_empty() -> None:
    assert clean_lines("") == []
