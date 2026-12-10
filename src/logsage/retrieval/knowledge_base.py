"""Build seed incidents from the sample logs and their manifest.

Each sample log becomes one ``Incident``: the excerpt and signature come from the real
extractor; category, root cause and fix come from ``manifest.jsonl``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from logsage.ingest.extractor import ErrorBlock, _elide, extract
from logsage.models import Incident

MANIFEST = "manifest.jsonl"
EXCERPT_MAX_LINES = 40
# Fixed so re-seeding is reproducible.
SEED_RESOLVED_AT = datetime(2026, 1, 1, tzinfo=UTC)


def excerpt_of(block: ErrorBlock, *, max_lines: int = EXCERPT_MAX_LINES) -> str:
    """An error block as an incident excerpt: at most ``max_lines`` lines."""
    return "\n".join(_elide(list(block.lines), max_lines))


def make_excerpt(raw_log: str, *, max_lines: int = EXCERPT_MAX_LINES) -> tuple[str, str]:
    """``(excerpt, signature)`` from the log's primary error block, at most ``max_lines`` lines."""
    primary = extract(raw_log).primary
    if primary is None:
        raise ValueError("log has no lines to extract")
    return excerpt_of(primary, max_lines=max_lines), primary.signature


def incident_id_for(log_file: str) -> str:
    """``01_orchestrix_redis_connection_refused.log`` -> ``seed-01-orchestrix-redis-...``."""
    return "seed-" + Path(log_file).stem.replace("_", "-")


def load_seed_incidents(log_dir: Path) -> list[Incident]:
    """One incident per manifest entry. ``unknown`` ones are left unresolved."""
    manifest = log_dir / MANIFEST
    if not manifest.is_file():
        raise FileNotFoundError(f"no {MANIFEST} in {log_dir}")
    incidents: list[Incident] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        raw = (log_dir / entry["file"]).read_text(encoding="utf-8", errors="replace")
        excerpt, signature = make_excerpt(raw)
        incidents.append(
            Incident(
                incident_id=incident_id_for(entry["file"]),
                signature=signature,
                excerpt=excerpt,
                category=entry["category"],
                root_cause=entry["root_cause"],
                fix=entry["fix"],
                resolved_at=None if entry["category"] == "unknown" else SEED_RESOLVED_AT,
            )
        )
    return incidents
