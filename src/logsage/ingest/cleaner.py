"""Turn a raw CI console log into clean, comparable lines.

Steps, in order, per line:
1. Resolve carriage returns the way a terminal would (keep the last overwrite), so a
   captured progress bar ``\\r 10%...\\r 20%...`` becomes its final state.
2. Strip ANSI escape sequences (colours, cursor movement, OSC hyperlinks).
3. Strip leading timestamps (ISO-8601, Jenkins ``[...]`` timestamper, bare ``HH:MM:SS``)
   and INFO/DEBUG logger prefixes such as ``INFO  worker-2 | ``.
4. Drop progress-bar lines entirely.
5. Collapse runs of identical lines into one line with a ``[×N]`` suffix and collapse
   runs of blank lines into one.

Everything here is pure and deterministic: no I/O, no configuration.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# CSI sequences (colours, cursor moves), OSC sequences (titles, hyperlinks), and 2-byte escapes.
ANSI_RE = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]"  # CSI ... final byte
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"  # OSC ... BEL or ST
    r"|\x1b[@-Z\\-_]"  # Fe escape
)

_TS = (
    r"\[?\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\]?"  # ISO
    r"|\[\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\]"  # [HH:MM:SS(.fff)]
    r"|\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?=\s)"  # HH:MM:SS(.fff)
)
# Consume exactly one separator after the timestamp: the rest is the line's own indentation
# (Python frames, Java "\tat" lines), which the extractor relies on.
TIMESTAMP_RE = re.compile(rf"^\s*(?:{_TS})[ \t]?")
# Only low-severity prefixes are dropped; WARNING/ERROR prefixes carry signal.
LOGGER_PREFIX_RE = re.compile(r"^(?:TRACE|DEBUG|INFO)\s+[\w.\-]+\s+\|\s?")
PROGRESS_RE = re.compile(r"\d{1,3}%\s*\||[━█▉▊▋▌▍▎▏#=>]{3,}[^%]*\d{1,3}%")

REPEAT_MARK = "×"


def resolve_carriage_returns(line: str) -> str:
    """Return what a terminal would show: the last non-empty ``\\r``-separated segment."""
    if "\r" not in line:
        return line
    segments = [s for s in line.split("\r") if s.strip()]
    return segments[-1] if segments else ""


def strip_ansi(line: str) -> str:
    return ANSI_RE.sub("", line)


def strip_prefixes(line: str) -> str:
    """Remove leading timestamps (possibly several, e.g. runner + app) and INFO prefixes."""
    previous = None
    while previous != line:
        previous = line
        line = TIMESTAMP_RE.sub("", line, count=1)
        line = LOGGER_PREFIX_RE.sub("", line, count=1)
    return line


def is_progress_bar(line: str) -> bool:
    return bool(PROGRESS_RE.search(line))


def clean_line(line: str) -> str | None:
    """Clean one raw line; ``None`` means drop it."""
    line = strip_ansi(resolve_carriage_returns(line))
    line = strip_prefixes(line).rstrip()
    if is_progress_bar(line):
        return None
    return line


def collapse_repeats(lines: Iterable[str]) -> list[str]:
    """Collapse consecutive identical lines (``line [×N]``) and runs of blank lines."""
    out: list[str] = []
    prev: str | None = None
    count = 0

    def flush() -> None:
        if prev is None:
            return
        if prev == "":
            if not out or out[-1] != "":
                out.append("")
        else:
            out.append(prev if count == 1 else f"{prev} [{REPEAT_MARK}{count}]")

    for line in lines:
        if line == prev:
            count += 1
            continue
        flush()
        prev, count = line, 1
    flush()
    return out


def clean_lines(text: str) -> list[str]:
    """Clean a whole raw log into a list of lines."""
    cleaned = (clean_line(raw) for raw in text.split("\n"))
    lines = collapse_repeats(line for line in cleaned if line is not None)
    # Trim leading/trailing blank lines.
    start, end = 0, len(lines)
    while start < end and not lines[start]:
        start += 1
    while end > start and not lines[end - 1]:
        end -= 1
    return lines[start:end]


def clean(text: str) -> str:
    return "\n".join(clean_lines(text))
