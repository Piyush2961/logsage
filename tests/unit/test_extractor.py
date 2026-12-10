from __future__ import annotations

import pytest

from logsage.ingest.extractor import (
    ELISION,
    Score,
    extract,
    extract_blocks,
    score_line,
    to_chunks,
)


def _passing(n: int, start: int = 0) -> list[str]:
    return [f"tests/unit/test_x.py::test_{i} PASSED [ 50%]" for i in range(start, start + n)]


@pytest.mark.parametrize(
    ("line", "score"),
    [
        ("Traceback (most recent call last):", Score.python_traceback),
        ("KeyError: 'duration'", Score.exception),
        ("java.lang.NullPointerException: boom", Score.exception),
        ("E       AssertionError: assert 1 == 2", Score.test_failure),
        ("FAILED tests/t.py::test_a - AssertionError", Score.test_failure),
        ("tests/t.py::test_a FAILED", Score.test_failure),
        ("ERROR at setup of test_b", Score.test_failure),
        ("docker: Error response from daemon: toomanyrequests", Score.error_line),
        ("Segmentation fault (core dumped)", Score.error_line),
        ("ERROR: script returned exit code 1", Score.exit_status),
        ("##[error]Process completed with exit code 3.", Score.exit_status),
        ("Finished: FAILURE", Score.exit_status),
        ("tests/t.py::test_a PASSED [ 10%]", None),
        ("errors=0 warnings=2", None),
        ('  File "x.py", line 3, in f', None),
    ],
)
def test_score_line(line: str, score: Score | None) -> None:
    assert score_line(line) == score


def test_python_traceback_kept_whole_even_with_tiny_context() -> None:
    frames = [f'  File "m{i}.py", line {i}, in f{i}\n    call_{i}()' for i in range(40)]
    lines = [
        *_passing(100),
        "Traceback (most recent call last):",
        *"\n".join(frames).splitlines(),
        "ValueError: bad input",
        *_passing(100, 100),
    ]
    [block] = extract_blocks(lines, context=0)
    assert block.kind is Score.python_traceback
    assert block.lines[0] == "Traceback (most recent call last):"
    assert block.lines[-1] == "ValueError: bad input"
    assert len(block.lines) == 82
    assert block.signature == "ValueError: bad input"


def test_java_stack_trace_and_caused_by_kept() -> None:
    lines = [
        *_passing(50),
        "java.lang.IllegalStateException: pool closed",
        "\tat com.acme.Pool.get(Pool.java:10)",
        "\tat com.acme.Job.run(Job.java:20)",
        "Caused by: java.io.IOException: broken pipe",
        "\tat java.base/sun.nio.ch.IOUtil.write(IOUtil.java:62)",
        "\t... 3 more",
        *_passing(50, 50),
    ]
    [block] = extract_blocks(lines, context=0)
    assert block.kind is Score.java_stacktrace
    assert block.lines[-1] == "\t... 3 more"
    assert block.signature == "java.lang.IllegalStateException: pool closed"


def test_context_noise_is_removed_but_signal_kept() -> None:
    lines = [
        "Collecting redis==5.0.8",
        "[Pipeline] sh",
        *_passing(5),
        "WARNING: retrying connection to db",
        "tests/t.py::test_flaky PASSED [rerun 1]",
        "ERROR: Could not connect to db:5432",
        *_passing(5, 5),
    ]
    [block] = extract_blocks(lines, context=30)
    assert block.lines == (
        "WARNING: retrying connection to db",
        "tests/t.py::test_flaky PASSED [rerun 1]",
        "ERROR: Could not connect to db:5432",
    )


def test_overlapping_windows_merge_into_one_block() -> None:
    lines = ["ERROR: first", "detail a", "detail b", "ERROR: second", *_passing(100)]
    blocks = extract_blocks(lines, context=2)
    assert len(blocks) == 1
    assert blocks[0].lines[:4] == ("ERROR: first", "detail a", "detail b", "ERROR: second")


def test_distant_errors_are_separate_blocks_in_log_order() -> None:
    lines = [
        "ERROR: early",
        *[f"build step {i}" for i in range(200)],
        "Traceback (most recent call last):",
        '  File "x.py", line 1, in f',
        "RuntimeError: late",
    ]
    blocks = extract_blocks(lines, context=3)
    assert [b.kind for b in blocks] == [Score.error_line, Score.python_traceback]
    assert blocks[0].start < blocks[1].start


def test_budget_prefers_high_scoring_blocks_and_elides_long_ones() -> None:
    frames = [f"  frame {i}" for i in range(500)]
    lines = [
        "ERROR: minor thing",
        *[f"build step {i}" for i in range(100)],
        "Traceback (most recent call last):",
        *frames,
        "RuntimeError: the real problem",
    ]
    blocks = extract_blocks(lines, context=0, max_lines=50)
    assert sum(len(b.lines) for b in blocks) <= 50
    assert blocks[0].kind is Score.python_traceback  # the minor ERROR block didn't fit
    tb = blocks[0]
    assert tb.lines[-1] == "RuntimeError: the real problem"  # tail (exception) survives
    assert any(line == ELISION.format(n=502 - 49) for line in tb.lines)
    assert tb.signature == "RuntimeError: the real problem"  # computed before elision


def test_no_errors_falls_back_to_tail() -> None:
    lines = [*_passing(10), *[f"step {i}" for i in range(100)]]
    [block] = extract_blocks(lines)
    assert block.lines[-1] == "step 99"
    assert len(block.lines) == 40
    assert extract_blocks([]) == []


def test_invalid_budget() -> None:
    with pytest.raises(ValueError):
        extract_blocks(["ERROR: x"], max_lines=0)


def test_extract_end_to_end_with_raw_noise() -> None:
    raw_lines = [
        "\x1b[36m$ pytest\x1b[0m",
        *[f"2026-11-01T02:00:00Z {line}" for line in _passing(3000)],
        *["2026-11-01T02:00:01Z \x1b[33mWARNING: pool is full\x1b[0m"] * 500,
        "2026-11-01T02:00:02Z \x1b[31mTraceback (most recent call last):\x1b[0m",
        '2026-11-01T02:00:02Z   File "w.py", line 9, in run',
        "2026-11-01T02:00:02Z     q.read()",
        "2026-11-01T02:00:02Z \x1b[31mConnectionError: Error 111 connecting to redis:6379.\x1b[0m",
        *[f"2026-11-01T02:00:03Z {line}" for line in _passing(3000, 3000)],
        "2026-11-01T02:00:04Z ##[error]Process completed with exit code 1.",
    ]
    ex = extract("\n".join(raw_lines) + "\n")
    assert ex.raw_line_count == len(raw_lines)
    assert ex.line_count < 30
    assert "WARNING: pool is full [×500]" in ex.text
    assert ex.primary is not None
    assert ex.primary.signature == "ConnectionError: Error <NUM> connecting to redis:<NUM>."

    chunks = to_chunks(ex, source="github", run_id="42")
    assert [c.signature for c in chunks] == [b.signature for b in ex.blocks]
    assert all(c.run_id == "42" and c.source == "github" for c in chunks)
