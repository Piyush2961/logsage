"""System prompt and user-message template for the triage call."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from logsage.models import Incident

TOOL_NAME = "submit_triage"

SYSTEM_PROMPT = f"""\
You are a CI triage engineer. You are given the error blocks extracted from one failed CI run
and up to a handful of similar past incidents from a knowledge base, with their known fixes.
Decide why the run failed and how to fix it, then report it by calling the `{TOOL_NAME}` tool
exactly once. Do not answer in plain text.

Categories:
- infrastructure: the CI environment failed (network, DNS, disk, memory, services, registries,
  agents). Re-running on a healthy machine would pass.
- flaky_test: the test is non-deterministic (timing, ordering, races, external calls).
- test_bug: the test itself is wrong (bad expectation, missing fixture, wrong mock target).
- product_regression: the code under test is broken; the test is right to fail.
- unknown: the log does not support a confident answer.

Rules:
- Use only the given log and incidents. Do not invent services, files or history.
- A past incident is evidence only if it matches this failure. List in `similar_incidents`
  only the ids of incidents that informed your answer; leave it empty if none did.
- `evidence_lines` must be lines copied character for character from the log section,
  1 to 5 of them, the most diagnostic first. Do not paraphrase or join lines.
- `confidence` is your probability (0 to 1) that the category is right.
- If you are unsure, set `category` to "unknown" and `needs_human` to true.
- `summary` is one or two plain-English sentences; `suggested_fix` is a concrete next step.
"""


def render_incident(incident: Incident, *, max_excerpt_chars: int) -> str:
    excerpt = incident.excerpt
    if len(excerpt) > max_excerpt_chars:
        excerpt = excerpt[:max_excerpt_chars].rstrip() + "\n... [truncated]"
    status = "resolved" if incident.is_resolved else "unresolved"
    return (
        f'<incident id="{incident.incident_id}" category="{incident.category}" '
        f'status="{status}">\n'
        f"signature: {incident.signature}\n"
        f"root cause: {incident.root_cause}\n"
        f"fix: {incident.fix}\n"
        f"excerpt:\n{excerpt}\n"
        f"</incident>"
    )


def render_user_message(
    *,
    run_id: str,
    source: str,
    signature: str,
    log_text: str,
    incidents: Sequence[Incident],
    metadata: Mapping[str, str],
    max_excerpt_chars: int = 1_500,
) -> str:
    meta = "\n".join(f"{k}: {v}" for k, v in sorted(metadata.items())) or "(none)"
    if incidents:
        similar = "\n\n".join(
            render_incident(i, max_excerpt_chars=max_excerpt_chars) for i in incidents
        )
    else:
        similar = "(no similar incidents found)"
    return (
        f"<run>\nrun_id: {run_id}\nsource: {source}\n{meta}\n</run>\n\n"
        f"<signature>{signature}</signature>\n\n"
        f"<log>\n{log_text}\n</log>\n\n"
        f"<similar_incidents>\n{similar}\n</similar_incidents>\n\n"
        f"Triage this run by calling `{TOOL_NAME}`."
    )
