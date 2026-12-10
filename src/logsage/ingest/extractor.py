"""Find the error blocks in a cleaned log.

A 10k-line CI log usually contains one or two lines that matter plus their surroundings.
The extractor:

1. scores every line that looks like part of a failure (an *anchor*): traceback starts,
   exception lines, pytest ``E``/``FAILED`` lines, ERROR/FATAL lines, exit-status summaries;
2. opens a context window around each anchor (±``context`` lines), stretching it so a whole
   Python traceback or Java stack trace is always kept intact;
3. merges overlapping windows into blocks and removes pure-noise lines from the context
   (passing tests, pip download chatter, Jenkins ``[Pipeline]`` markup);
4. keeps the highest-scoring blocks within a ``max_lines`` budget, eliding the middle of any
   block that is too long on its own, and returns them in log order.

If nothing matches, the tail of the log is returned so the LLM still sees *something*.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

from logsage.ingest.cleaner import clean_lines
from logsage.ingest.signature import (
    EXCEPTION_RE,
    LOW_VALUE_RE,
    PYTEST_E_RE,
    signature_of,
)
from logsage.models import LogChunk, Source

DEFAULT_CONTEXT = 30
DEFAULT_MAX_LINES = 300
TAIL_LINES = 40
ELISION = "... [{n} lines elided] ..."


class Score(IntEnum):
    """How strongly a line indicates a failure. Block kind = its best anchor."""

    exit_status = 2  # "exit code 1", "Finished: FAILURE": real but uninformative
    error_line = 5  # ERROR / FATAL / Killed / Segmentation fault ...
    test_failure = 7  # pytest FAILED / E lines, surefire <<< FAILURE
    exception = 8  # "SomeError: msg" on its own
    java_stacktrace = 9  # exception line followed by "at ..." frames
    python_traceback = 10


TRACEBACK_START_RE = re.compile(r"^Traceback \(most recent call last\):|^Traceback:$")
JAVA_FRAME_RE = re.compile(r"^\s+at\s+\S|^\s*\.\.\. \d+ more$|^Caused by: ")
TEST_FAILURE_RE = re.compile(
    r"^(?:FAILED|ERROR)\s+\S+::|::\S+ (?:FAILED|ERROR)\b|^ERROR at setup of |^_{3,} .* _{3,}$"
    r"|<<< (?:FAILURE|ERROR)!|^ERROR collecting |^Tests run: .*Failures: [1-9]"
    r"|^\d+ snapshots? failed"
)
ERROR_LINE_RE = re.compile(
    r"\b(?:ERROR|FATAL|FAILURE)\b|^\[ERROR\]|\bError: |Fatal Python error|Segmentation fault"
    r"|Out of memory|\bKilled\b|\*\*\*|^panic: |\bfailed to \w+|\bTimeout after\b"
    r"|(?i:\berror\b)"
)
EXIT_STATUS_RE = re.compile(
    r"exit code [1-9]\d*|exit_code=[1-9]\d*|status=FAILED|Finished: FAILURE|##\[error\]"
)
# Lines that carry no signal when they appear in context around an anchor.
NOISE_RE = re.compile(
    r"^\S+::\S+ PASSED(?: \[\s*\d+%\])?$"  # passing test
    r"|^\S+\.py [.sx]+\s*(?:\[\s*\d+%\])?$"  # pytest -q progress dots
    r"|^(?:Collecting|Downloading|Using cached|Requirement already satisfied) "
    r"|^Successfully installed "
    r"|^\[Pipeline\] "
    r"|^##\[(?:end)?group\]"
    r"|DeprecationWarning: "
)


@dataclass(frozen=True)
class ErrorBlock:
    start: int  # index into the cleaned lines (inclusive)
    end: int  # exclusive
    lines: tuple[str, ...]
    kind: Score
    signature: str

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass(frozen=True)
class Extraction:
    raw_line_count: int
    clean_line_count: int
    blocks: tuple[ErrorBlock, ...]

    @property
    def line_count(self) -> int:
        return sum(len(b.lines) for b in self.blocks)

    @property
    def primary(self) -> ErrorBlock | None:
        """The most informative block (highest kind; earliest on ties)."""
        if not self.blocks:
            return None
        return max(self.blocks, key=lambda b: (b.kind, -b.start))

    @property
    def text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)


def score_line(line: str) -> Score | None:
    if TRACEBACK_START_RE.match(line):
        return Score.python_traceback
    if EXCEPTION_RE.match(line):
        return Score.exception
    if PYTEST_E_RE.match(line) or TEST_FAILURE_RE.search(line):
        return Score.test_failure
    if LOW_VALUE_RE.match(line.strip()) or EXIT_STATUS_RE.search(line):
        return Score.exit_status
    if ERROR_LINE_RE.search(line):
        return Score.error_line
    return None


def _traceback_end(lines: Sequence[str], start: int) -> int:
    """Index just past the exception line that ends a Python traceback starting at ``start``."""
    i = start + 1
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.startswith((" ", "\t")) or not line:
            i += 1
            continue
        # First non-indented line after frames is the exception (possibly multi-line message).
        return i + 1
    return n


def _java_end(lines: Sequence[str], start: int) -> int:
    i = start + 1
    n = len(lines)
    while i < n and JAVA_FRAME_RE.match(lines[i]):
        i += 1
    return i


def _windows(lines: Sequence[str], context: int) -> list[tuple[int, int, Score]]:
    n = len(lines)
    windows: list[tuple[int, int, Score]] = []
    for i, line in enumerate(lines):
        score = score_line(line)
        if score is None:
            continue
        end = i + 1
        if score is Score.python_traceback:
            end = _traceback_end(lines, i)
        elif i + 1 < n and JAVA_FRAME_RE.match(lines[i + 1]):
            score = max(score, Score.java_stacktrace)
            end = _java_end(lines, i)
        # Low-value summary lines get only a little context: they're usually at the very end.
        ctx = context if score > Score.exit_status else min(context, 3)
        windows.append((max(0, i - ctx), min(n, end + ctx), score))
    return windows


def _merge(windows: list[tuple[int, int, Score]]) -> list[tuple[int, int, Score]]:
    merged: list[tuple[int, int, Score]] = []
    for start, end, score in sorted(windows):
        if merged and start <= merged[-1][1]:
            pstart, pend, pscore = merged[-1]
            merged[-1] = (pstart, max(pend, end), max(pscore, score))
        else:
            merged.append((start, end, score))
    return merged


def _denoise(lines: Sequence[str]) -> list[str]:
    kept = [ln for ln in lines if not NOISE_RE.search(ln) or score_line(ln) is not None]
    # Drop blank lines at the edges left over after denoising.
    while kept and not kept[0].strip():
        kept.pop(0)
    while kept and not kept[-1].strip():
        kept.pop()
    return kept


def _elide(lines: list[str], limit: int) -> list[str]:
    """Keep the head and tail of an over-long block (the tail holds the exception line)."""
    if len(lines) <= limit:
        return lines
    head = max(1, (limit - 1) // 3)
    tail = limit - 1 - head
    return [*lines[:head], ELISION.format(n=len(lines) - head - tail), *lines[-tail:]]


def extract_blocks(
    lines: Sequence[str],
    *,
    context: int = DEFAULT_CONTEXT,
    max_lines: int = DEFAULT_MAX_LINES,
) -> list[ErrorBlock]:
    """Extract scored error blocks from already-cleaned lines, within a line budget."""
    if max_lines < 1:
        raise ValueError("max_lines must be >= 1")
    candidates: list[ErrorBlock] = []
    for start, end, score in _merge(_windows(lines, context)):
        body = _denoise(lines[start:end])
        if body:
            candidates.append(ErrorBlock(start, end, tuple(body), score, signature_of(body)))

    if not candidates and lines:
        tail = [ln for ln in lines[-TAIL_LINES:] if not NOISE_RE.search(ln)] or list(
            lines[-TAIL_LINES:]
        )
        start = len(lines) - min(TAIL_LINES, len(lines))
        return [ErrorBlock(start, len(lines), tuple(tail), Score.exit_status, signature_of(tail))]

    # Spend the budget on the best blocks first, then restore log order.
    chosen: list[ErrorBlock] = []
    budget = max_lines
    for block in sorted(candidates, key=lambda b: (-b.kind, b.start)):
        if budget <= 0:
            break
        body = list(block.lines)
        if len(body) > budget:
            if budget < 5 and chosen:  # not worth a fragment
                continue
            body = _elide(body, budget)
        chosen.append(ErrorBlock(block.start, block.end, tuple(body), block.kind, block.signature))
        budget -= len(body)
    return sorted(chosen, key=lambda b: b.start)


def extract(
    raw_text: str,
    *,
    context: int = DEFAULT_CONTEXT,
    max_lines: int = DEFAULT_MAX_LINES,
) -> Extraction:
    """Clean a raw log and extract its error blocks."""
    lines = clean_lines(raw_text)
    blocks = extract_blocks(lines, context=context, max_lines=max_lines)
    return Extraction(
        raw_line_count=len(raw_text.splitlines()),
        clean_line_count=len(lines),
        blocks=tuple(blocks),
    )


def to_chunks(extraction: Extraction, *, source: Source, run_id: str) -> list[LogChunk]:
    return [
        LogChunk(source=source, run_id=run_id, text=b.text, signature=b.signature)
        for b in extraction.blocks
    ]
