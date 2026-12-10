from __future__ import annotations

import pytest

from logsage.ingest.signature import MAX_SIGNATURE_LEN, normalize, pick_main_line, signature_of


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (
            "ConnectionRefusedError: [Errno 111] connecting to redis:6379.",
            "ConnectionRefusedError: [Errno <NUM>] connecting to redis:<NUM>.",
        ),
        ("<coroutine object f at 0x7f9d1c2e3a40>", "<coroutine object f at <HEX>>"),
        ("run 3fa85f64-5717-4562-b3fc-2c963f66afa6 failed", "run <UUID> failed"),
        ("commit 9f2c1e7a4b3d broke it", "commit <HEX> broke it"),
        ("No such file: '/tmp/pytest-of-ci/pytest-12/x.json'", "No such file: '<TMP>'"),
        ("open '/var/folders/ab/T/tmpx1/f'", "open '<TMP>'"),
        (r"open 'C:\Users\ci\AppData\Local\Temp\tmp1\f.json'", "open '<TMP>'"),
        ("elapsed 1.27s exceeds limit 1.0s", "elapsed <NUM>s exceeds limit <NUM>s"),
        ("p95 41.8ms vs 17%", "p95 <NUM>ms vs <NUM>%"),
        # identifiers that contain digits are part of the error's identity
        (
            "resnet50 on python3.12 utf8 test_case_0001",
            "resnet50 on python3.12 utf8 test_case_0001",
        ),
        ("KeyError:   'duration'\t", "KeyError: 'duration'"),
        ("deadbeef words", "deadbeef words"),  # all letters: a word, not a hash
    ],
)
def test_normalize(line: str, expected: str) -> None:
    assert normalize(line) == expected


def test_normalize_makes_runs_comparable() -> None:
    a = "TimeoutError: task 4b3c2d1e9f0a took 31.2s (attempt 2) at 0x7f00aa"
    b = "TimeoutError: task 0a9f8e7d6c5b took 30.9s (attempt 3) at 0x7f11bb"
    assert normalize(a) == normalize(b)


def test_normalize_truncates() -> None:
    assert len(normalize("x" * 1000)) == MAX_SIGNATURE_LEN


def test_python_chained_traceback_picks_outermost_exception() -> None:
    lines = [
        "Traceback (most recent call last):",
        '  File "a.py", line 1, in f',
        "    raise err",
        "ConnectionRefusedError: [Errno 111] Connection refused",
        "",
        "During handling of the above exception, another exception occurred:",
        "",
        "Traceback (most recent call last):",
        '  File "b.py", line 2, in g',
        "    conn.read()",
        "redis.exceptions.ConnectionError: Error 111 connecting to redis:6379.",
    ]
    assert pick_main_line(lines) == (
        "redis.exceptions.ConnectionError: Error 111 connecting to redis:6379."
    )


def test_java_picks_thrown_exception_not_caused_by() -> None:
    lines = [
        "[ERROR] runsJob  <<< ERROR!",
        "java.lang.IllegalStateException: pool closed",
        "\tat com.acme.Pool.get(Pool.java:10)",
        "Caused by: java.io.IOException: broken pipe",
        "\t... 3 more",
    ]
    assert pick_main_line(lines) == "java.lang.IllegalStateException: pool closed"


def test_pytest_assertion_line() -> None:
    lines = [
        "    def test_x():",
        ">       assert a == 3",
        "E       AssertionError: assert 5 == 3",
        "E        +  where 5 = f()",
        "FAILED tests/test_x.py::test_x - AssertionError: assert 5 == 3",
    ]
    assert pick_main_line(lines) == "AssertionError: assert 5 == 3"


def test_pytest_failed_summary_message() -> None:
    lines = ["FAILED tests/t.py::test_snap - SnapshotMismatch: 1 snapshot failed", "  - <th>"]
    assert pick_main_line(lines) == "SnapshotMismatch: 1 snapshot failed"


def test_generic_prefers_informative_over_bare_or_summary_lines() -> None:
    lines = [
        "Killed",
        "make: *** [Makefile:41: test] Killed",
        "ERROR: script returned exit code 137",
    ]
    assert pick_main_line(lines) == "make: *** [Makefile:41: test] Killed"
    assert pick_main_line(["Killed", "Finished: FAILURE"]) == "Killed"


def test_repeat_suffix_ignored_and_fallbacks() -> None:
    assert pick_main_line(["ERROR: disk full [×12]"]) == "ERROR: disk full"
    assert pick_main_line(["some output", "last words", ""]) == "last words"
    assert pick_main_line([]) == ""
    assert signature_of([]) == "<EMPTY>"
