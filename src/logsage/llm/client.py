"""Anthropic client wrapper, the ``submit_triage`` tool definition and token budgeting.

Structured output uses a strict tool whose schema is derived from ``TriageReport``. Recent
models (Claude Opus 5.5, Sonnet 5.5, Fable 5.1+) reject a *forced* ``tool_choice``, so the
call uses ``auto`` with the prompt naming the tool; the triage loop treats a reply without
a tool call as invalid and asks again.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any, Protocol

from anthropic import AnthropicError, AsyncAnthropic, omit
from anthropic.types import Message, MessageParam, ToolParam

from logsage.config import Settings
from logsage.llm.prompts import TOOL_NAME
from logsage.models import TriageReport

# Fields the triage loop fills in itself rather than asking the model for.
SERVER_FIELDS = frozenset({"run_id"})

# JSON-schema keywords strict tool use does not accept; pydantic re-checks them client-side.
_UNSUPPORTED_KEYS = frozenset(
    {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
     "minLength", "maxLength", "minItems", "maxItems", "default", "title"}
)  # fmt: skip

# Logs and stack traces tokenize densely; 3 chars/token errs on the side of over-counting.
CHARS_PER_TOKEN = 3


def _strictify(node: Any) -> Any:
    if isinstance(node, dict):
        out = {k: _strictify(v) for k, v in node.items() if k not in _UNSUPPORTED_KEYS}
        if out.get("type") == "object" and "properties" in out:
            out["additionalProperties"] = False
            out["required"] = list(out["properties"])
        return out
    if isinstance(node, list):
        return [_strictify(v) for v in node]
    return node


def triage_tool_schema() -> dict[str, Any]:
    """``TriageReport``'s JSON schema, minus server-filled fields, made strict-compatible."""
    schema = copy.deepcopy(TriageReport.model_json_schema())
    for name in SERVER_FIELDS:
        schema["properties"].pop(name, None)
    result: dict[str, Any] = _strictify(schema)
    return result


def triage_tool() -> ToolParam:
    return {
        "name": TOOL_NAME,
        "description": (
            "Submit the triage report for the failed CI run. Call this exactly once with "
            "your final answer."
        ),
        "input_schema": triage_tool_schema(),
        "strict": True,
    }


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def fit_lines(lines: Sequence[str], max_tokens: int) -> list[str]:
    """Keep the head and tail of ``lines`` within ``max_tokens``, eliding the middle."""
    if max_tokens <= 0:
        return []
    if estimate_tokens("\n".join(lines)) <= max_tokens:
        return list(lines)
    budget = max_tokens * CHARS_PER_TOKEN - 40  # room for the elision marker
    head: list[str] = []
    tail: list[str] = []
    used = 0
    i, j = 0, len(lines) - 1
    take_head = True
    while i <= j:
        line = lines[i] if take_head else lines[j]
        if used + len(line) + 1 > budget:
            break
        used += len(line) + 1
        if take_head:
            head.append(line)
            i += 1
        else:
            tail.append(line)
            j -= 1
        take_head = not take_head
    elided = j - i + 1
    marker = [f"... [{elided} lines elided to fit the token budget] ..."] if elided else []
    return head + marker + tail[::-1]


class LLMNotConfiguredError(AnthropicError):
    """No Anthropic credentials were found (env var, auth token or `ant auth` profile)."""


class LLMClient(Protocol):
    """What the triage loop needs from an LLM: one Messages API call."""

    model: str

    async def complete(self, *, system: str, messages: list[MessageParam]) -> Message: ...


class ClaudeClient:
    """Calls the Messages API with the ``submit_triage`` tool attached."""

    def __init__(self, settings: Settings, client: AsyncAnthropic | None = None) -> None:
        key = settings.anthropic_api_key
        # With no key set, the SDK falls back to ANTHROPIC_AUTH_TOKEN or an `ant auth` profile.
        self._client = client or AsyncAnthropic(
            api_key=key.get_secret_value() if key else None,
            timeout=settings.llm_timeout_s,
        )
        self.model = settings.anthropic_model
        self.max_tokens = settings.llm_max_tokens
        self.effort = settings.llm_effort
        self._tool = triage_tool()

    async def complete(self, *, system: str, messages: list[MessageParam]) -> Message:
        try:
            return await self._create(system, messages)
        except TypeError as exc:
            # The SDK reports missing credentials as a TypeError at request time.
            if "authentication" not in str(exc):
                raise
            raise LLMNotConfiguredError(
                "no Anthropic credentials: set ANTHROPIC_API_KEY (or run `ant auth login`)"
            ) from exc

    async def _create(self, system: str, messages: list[MessageParam]) -> Message:
        return await self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=messages,
            tools=[self._tool],
            tool_choice={"type": "auto", "disable_parallel_tool_use": True},
            output_config={"effort": self.effort} if self.effort else omit,
        )
