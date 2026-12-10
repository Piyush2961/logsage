"""Triage orchestration: extract -> signature cache -> retrieval -> Claude -> guardrails.

Guardrails:
- the report must come back through the ``submit_triage`` tool and validate as a
  ``TriageReport``; otherwise the model is told what was wrong and asked again
  (``llm_max_retries`` times);
- every ``evidence_lines`` entry must appear verbatim in the log. Ungrounded lines trigger a
  retry; if they survive the last attempt they are dropped and the report needs a human;
- ``similar_incidents`` may only name incidents the model was actually shown;
- the prompt is cut to ``max_prompt_tokens`` (log middle elided, incidents dropped last-first).
"""

from __future__ import annotations

import re
import time
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from anthropic.types import Message, MessageParam, ToolResultBlockParam, ToolUseBlock
from pydantic import ValidationError

from logsage.config import Settings
from logsage.ingest.cleaner import clean_lines
from logsage.ingest.extractor import Extraction, extract
from logsage.ingest.signature import pick_main_line
from logsage.llm.client import LLMClient, estimate_tokens, fit_lines
from logsage.llm.prompts import SYSTEM_PROMPT, TOOL_NAME, render_user_message
from logsage.models import Incident, Source, TriageOutcome, TriageReport
from logsage.retrieval.hybrid import HybridRetriever, Mode
from logsage.retrieval.knowledge_base import excerpt_of

# Below this many tokens for the log itself, drop incidents to make room.
MIN_LOG_TOKENS = 1_000
# Evidence shorter than this is too easy to "find" by accident.
MIN_EVIDENCE_CHARS = 4
CACHE_CONFIDENCE = 0.95
EMPTY_SIGNATURE = "<EMPTY>"

_WS_RE = re.compile(r"\s+")
_REPEAT_RE = re.compile(r" \[×\d+\]$")


class TriageError(RuntimeError):
    """The run could not be triaged (empty log, refusal, or no valid report after retries)."""


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", _REPEAT_RE.sub("", text.strip())).strip()


def split_evidence(
    evidence: Sequence[str], log_lines: Sequence[str]
) -> tuple[list[str], list[str]]:
    """``(grounded, ungrounded)``: grounded lines occur inside a single line of the log."""
    haystack = [_norm(line) for line in log_lines]
    grounded: list[str] = []
    ungrounded: list[str] = []
    for line in evidence:
        needle = _norm(line)
        ok = len(needle) >= MIN_EVIDENCE_CHARS and any(needle in h for h in haystack)
        (grounded if ok else ungrounded).append(line)
    return grounded, ungrounded


def _tool_call(message: Message) -> ToolUseBlock | None:
    for block in message.content:
        if block.type == "tool_use" and block.name == TOOL_NAME:
            return block
    return None


def _assistant_turn(message: Message) -> MessageParam | None:
    """The reply as a history entry; ``None`` when it has no content to echo back."""
    blocks: list[Any] = [b.to_dict() for b in message.content]
    return {"role": "assistant", "content": blocks} if blocks else None


def _error_result(tool_use_id: str, text: str) -> MessageParam:
    result: ToolResultBlockParam = {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": text,
        "is_error": True,
    }
    return {"role": "user", "content": [result]}


class TriageService:
    def __init__(
        self,
        settings: Settings,
        *,
        llm: LLMClient | None,
        retriever: HybridRetriever | None = None,
        mode: Mode | None = "hybrid",
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.retriever = retriever
        self.mode = mode  # None = LLM alone (no retrieval)

    # -- pieces -----------------------------------------------------------------------------

    def extract(self, raw_log: str) -> Extraction:
        ex = extract(
            raw_log,
            context=self.settings.extract_context_lines,
            max_lines=self.settings.extract_max_lines,
        )
        if ex.primary is None:
            raise TriageError("log is empty: nothing to triage")
        return ex

    def cached_incident(self, signature: str) -> Incident | None:
        """The most recently resolved incident with exactly this signature, if any."""
        if self.retriever is None or signature == EMPTY_SIGNATURE:
            return None
        resolved = [i for i in self.retriever.store.find_by_signature(signature) if i.is_resolved]
        if not resolved:
            return None
        return max(resolved, key=lambda i: (i.resolved_at, i.incident_id))

    def similar(self, ex: Extraction, *, exclude: Collection[str] = ()) -> list[Incident]:
        """Top-k similar incidents, skipping ``exclude`` (the eval's leave-one-out)."""
        if self.retriever is None or self.mode is None or self.retriever.store.count() == 0:
            return []
        primary = ex.primary
        assert primary is not None
        query = f"{primary.signature}\n{primary.text}"
        k = self.settings.top_k
        hits = self.retriever.search(query, k + len(exclude), mode=self.mode)
        return [h.incident for h in hits if h.incident.incident_id not in exclude][:k]

    def build_prompt(
        self,
        ex: Extraction,
        incidents: list[Incident],
        *,
        run_id: str,
        source: str,
        metadata: Mapping[str, str],
    ) -> tuple[str, list[Incident]]:
        """The user message within the token budget, and the incidents that made it in."""
        primary = ex.primary
        assert primary is not None
        kept = list(incidents)

        def render(log_text: str) -> str:
            return render_user_message(
                run_id=run_id,
                source=source,
                signature=primary.signature,
                log_text=log_text,
                incidents=kept,
                metadata=metadata,
            )

        while True:
            overhead = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(render(""))
            log_budget = self.settings.max_prompt_tokens - overhead
            if log_budget >= MIN_LOG_TOKENS or not kept:
                break
            kept.pop()
        log_lines = fit_lines(ex.text.splitlines(), max(log_budget, 0))
        return render("\n".join(log_lines)), kept

    def report_from_incident(
        self, incident: Incident, ex: Extraction, *, run_id: str
    ) -> TriageReport:
        primary = ex.primary
        assert primary is not None
        main_line = pick_main_line(primary.lines)
        return TriageReport(
            run_id=run_id,
            category=incident.category,
            confidence=CACHE_CONFIDENCE,
            summary=(
                f"Known failure: the error signature exactly matches resolved incident "
                f"{incident.incident_id}."
            ),
            probable_root_cause=incident.root_cause,
            suggested_fix=incident.fix,
            evidence_lines=[main_line] if main_line else [],
            similar_incidents=[incident.incident_id],
            needs_human=self.settings.confidence_threshold > CACHE_CONFIDENCE,
        )

    def finalize(
        self, report: TriageReport, *, allowed_ids: Sequence[str], dropped: Sequence[str]
    ) -> TriageReport:
        allowed = set(allowed_ids)
        similar = list(dict.fromkeys(i for i in report.similar_incidents if i in allowed))
        evidence = [e for e in report.evidence_lines if e not in set(dropped)]
        needs_human = (
            report.needs_human
            or report.category == "unknown"
            or report.confidence < self.settings.confidence_threshold
            or bool(dropped)
        )
        return report.model_copy(
            update={
                "similar_incidents": similar,
                "evidence_lines": evidence,
                "needs_human": needs_human,
            }
        )

    # -- the whole pipeline -----------------------------------------------------------------

    async def triage(
        self,
        raw_log: str,
        *,
        run_id: str,
        source: Source = "file",
        metadata: Mapping[str, str] | None = None,
        use_cache: bool = True,
        exclude: Collection[str] = (),
    ) -> TriageOutcome:
        """Triage one log. ``exclude`` hides incidents from the cache and from retrieval."""
        started = time.perf_counter()
        ex = self.extract(raw_log)
        primary = ex.primary
        assert primary is not None
        signature = primary.signature
        excerpt = excerpt_of(primary)

        hit = self.cached_incident(signature) if use_cache else None
        if hit is not None and hit.incident_id not in exclude:
            return TriageOutcome(
                report=self.report_from_incident(hit, ex, run_id=run_id),
                cached=True,
                signature=signature,
                excerpt=excerpt,
                retrieved=[hit.incident_id],
                latency_s=time.perf_counter() - started,
            )

        if self.llm is None:
            raise TriageError("no LLM client configured and no cached fix for this signature")

        incidents = self.similar(ex, exclude=exclude)
        prompt, incidents = self.build_prompt(
            ex, incidents, run_id=run_id, source=source, metadata=metadata or {}
        )
        ids = [i.incident_id for i in incidents]
        log_lines = [*clean_lines(raw_log), *raw_log.splitlines()]

        messages: list[MessageParam] = [{"role": "user", "content": prompt}]
        attempts = 0
        input_tokens = output_tokens = 0
        best: TriageReport | None = None
        dropped: list[str] = []
        problem = "no attempt made"
        for attempt in range(1 + self.settings.llm_max_retries):
            attempts = attempt + 1
            reply = await self.llm.complete(system=SYSTEM_PROMPT, messages=messages)
            input_tokens += reply.usage.input_tokens
            output_tokens += reply.usage.output_tokens

            if reply.stop_reason == "refusal":
                raise TriageError("the model declined to triage this log")

            call = _tool_call(reply)
            if call is None:
                if reply.stop_reason == "max_tokens":
                    problem = "the reply hit max_tokens before calling the tool"
                else:
                    problem = f"the reply did not call `{TOOL_NAME}`"
                if (turn := _assistant_turn(reply)) is not None:
                    messages.append(turn)
                messages.append(
                    {
                        "role": "user",
                        "content": f"You must report by calling the `{TOOL_NAME}` tool. "
                        "Call it now.",
                    }
                )
                continue

            try:
                report = TriageReport.model_validate({**call.input, "run_id": run_id})
            except ValidationError as exc:
                problem = f"invalid report: {exc}"
                feedback = (
                    f"The report failed validation:\n{exc}\n"
                    f"Call `{TOOL_NAME}` again with a corrected report."
                )
            else:
                _, ungrounded = split_evidence(report.evidence_lines, log_lines)
                best, dropped = report, ungrounded
                if not ungrounded:
                    break
                problem = f"{len(ungrounded)} evidence line(s) not found in the log"
                listed = "\n".join(f"- {line}" for line in ungrounded)
                feedback = (
                    "These evidence_lines do not appear verbatim in the log:\n"
                    f"{listed}\n"
                    f"Copy lines exactly from the <log> section (or drop them) and call "
                    f"`{TOOL_NAME}` again."
                )
            turn = _assistant_turn(reply)
            assert turn is not None  # it holds the tool call
            messages.extend([turn, _error_result(call.id, feedback)])

        if best is None:
            raise TriageError(f"no valid report after {attempts} attempt(s): {problem}")
        return TriageOutcome(
            report=self.finalize(best, allowed_ids=ids, dropped=dropped),
            model=reply.model,
            attempts=attempts,
            signature=signature,
            excerpt=excerpt,
            retrieved=ids,
            dropped_evidence=dropped,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_s=time.perf_counter() - started,
        )
