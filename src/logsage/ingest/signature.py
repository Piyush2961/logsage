"""Error signatures: pick the main error line of a block and normalise it.

Two failures with the same signature are "the same error", so a signature must keep what
identifies the error (exception type, message words, quoted names like ``'duration'``)
and drop what varies between runs (numbers, hex addresses, UUIDs, commit SHAs, temp paths).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

MAX_SIGNATURE_LEN = 200

UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
HEX_ADDR_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
# Bare hex ids (SHAs, object ids, task ids): 8+ hex chars containing a digit and a letter.
HEX_ID_RE = re.compile(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{8,}\b")
TEMP_PATH_RE = re.compile(
    r"(?:/private)?/var/folders/[^\s'\"]*"
    r"|/tmp/[^\s'\"]*"
    r"|[A-Za-z]:\\+(?:[^\s'\"]*?\\+)?(?:Temp|temp|TMP|tmp)\\+[^\s'\"]*"
)
# Standalone numbers (incl. decimals and versions), optionally followed by a unit that is kept.
NUMBER_RE = re.compile(r"(?<![\w.<])\d+(?:\.\d+)*(?=(?:ms|s|m|h|kB|MB|GB|%)?(?!\w))")
WS_RE = re.compile(r"\s+")

# --- main-line detection -------------------------------------------------------------------

# A non-indented "SomeError: message" / "pkg.mod.SomeException" line.
EXCEPTION_RE = re.compile(
    r"^(?:[A-Za-z_][\w]*\.)*[A-Za-z_]\w*(?:Error|Exception|Exit|Interrupt|Fault|Timeout)\b(?::.*)?$"
)
PYTEST_E_RE = re.compile(r"^E\s{2,}(\S.*)$")
PYTEST_FAILED_RE = re.compile(r"^(?:FAILED|ERROR)\s+\S+::\S+\s+-\s+(.+)$")
JAVA_FRAME_RE = re.compile(r"^\s+at\s+\S")
PY_FRAME_RE = re.compile(r"^\s+\S")
GENERIC_ERROR_RE = re.compile(
    r"\b(?:ERROR|FATAL|Fatal Python error|Segmentation fault|Out of memory|Killed)\b"
    r"|##\[error\]|\*\*\*|(?i:\berror\b)"
)
LOW_VALUE_RE = re.compile(
    r"^(?:Finished: FAILURE|##\[error\]Process completed with exit code \d+\.?"
    r"|ERROR: script returned exit code \d+|task finished status=FAILED.*"
    r"|Build step .* marked build as failure)$"
)


def normalize(line: str) -> str:
    """Replace run-specific tokens with placeholders and squash whitespace."""
    s = UUID_RE.sub("<UUID>", line)
    s = HEX_ADDR_RE.sub("<HEX>", s)
    s = HEX_ID_RE.sub("<HEX>", s)
    s = TEMP_PATH_RE.sub("<TMP>", s)
    s = NUMBER_RE.sub("<NUM>", s)
    s = WS_RE.sub(" ", s).strip()
    return s[:MAX_SIGNATURE_LEN]


def _strip_repeat_suffix(line: str) -> str:
    return re.sub(r" \[×\d+\]$", "", line)


def pick_main_line(lines: Sequence[str]) -> str:
    """Choose the line that best identifies the failure in an error block.

    Priority:
    1. Python exception line ending a traceback (the *last* one: the outermost in a chain).
    2. Java exception line followed by ``at`` frames (the *first* one: the thrown exception).
    3. Any other exception-looking line.
    4. pytest ``E   ...`` assertion line (first), then ``FAILED x::y - msg`` message.
    5. A generic ERROR/FATAL line that is not a mere "exit code N" summary.
    6. Any summary line, else the last non-blank line.
    """
    clean = [_strip_repeat_suffix(line) for line in lines]
    n = len(clean)

    python_hits: list[str] = []
    java_hits: list[str] = []
    other_exc: list[str] = []
    for i, line in enumerate(clean):
        if not EXCEPTION_RE.match(line):
            continue
        prev = clean[i - 1] if i > 0 else ""
        nxt = clean[i + 1] if i + 1 < n else ""
        if JAVA_FRAME_RE.match(nxt):
            java_hits.append(line)
        elif PY_FRAME_RE.match(prev) or prev.startswith("Traceback"):
            python_hits.append(line)
        else:
            other_exc.append(line)
    if python_hits:
        return python_hits[-1]
    if java_hits:
        return java_hits[0]
    if other_exc:
        return other_exc[0]

    for line in clean:
        if m := PYTEST_E_RE.match(line):
            return m.group(1)
    for line in clean:
        if m := PYTEST_FAILED_RE.match(line):
            return m.group(1)

    # Bare one-word lines ("Killed") say less than a line with context ("make: *** ... Killed").
    generic = [ln for ln in clean if GENERIC_ERROR_RE.search(ln) and len(ln.split()) > 1] or [
        ln for ln in clean if GENERIC_ERROR_RE.search(ln)
    ]
    for line in generic:
        if not LOW_VALUE_RE.match(line.strip()):
            return line.strip()
    if generic:
        return generic[0].strip()

    for line in reversed(clean):
        if line.strip():
            return line.strip()
    return ""


def signature_of(lines: Sequence[str]) -> str:
    """Normalised signature of an error block."""
    return normalize(pick_main_line(lines)) or "<EMPTY>"
