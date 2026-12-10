"""Phase 5: Claude triage with tool-use structured output and guardrails (LLM always mocked)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from anthropic import AsyncAnthropic
from anthropic.types import Message, MessageParam, TextBlock, ToolUseBlock, Usage
from typer.testing import CliRunner

from logsage import cli
from logsage.config import Settings, get_settings
from logsage.llm.client import ClaudeClient, estimate_tokens, fit_lines, triage_tool_schema
from logsage.llm.prompts import SYSTEM_PROMPT, TOOL_NAME
from logsage.llm.triage import TriageError, TriageService, split_evidence
from logsage.models import TriageReport
from logsage.retrieval.hybrid import HybridRetriever
from logsage.retrieval.knowledge_base import load_seed_incidents
from logsage.retrieval.vector_store import IncidentStore
from tests.unit.test_retrieval import FakeEmbedder

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "data" / "sample_logs"
REDIS_LOG = SAMPLES / "01_orchestrix_redis_connection_refused.log"
REDIS_LINE = (
    "redis.exceptions.ConnectionError: Error 111 connecting to redis:6379. Connection refused."
)


# --- fakes -------------------------------------------------------------------------------


def _message(*blocks: Any, stop: str = "tool_use", tokens: tuple[int, int] = (100, 20)) -> Message:
    return Message(
        id="msg_test",
        type="message",
        role="assistant",
        model="fake-model",
        content=list(blocks),
        stop_reason=stop,
        stop_sequence=None,
        usage=Usage(input_tokens=tokens[0], output_tokens=tokens[1]),
    )


def _call(**overrides: Any) -> Message:
    payload: dict[str, Any] = {
        "category": "infrastructure",
        "confidence": 0.9,
        "summary": "Redis was down.",
        "probable_root_cause": "The redis service was not running.",
        "suggested_fix": "Restart redis.",
        "evidence_lines": [REDIS_LINE],
        "similar_incidents": [],
        "needs_human": False,
    }
    payload.update(overrides)
    return _message(ToolUseBlock(id="toolu_1", type="tool_use", name=TOOL_NAME, input=payload))


def _text(text: str, stop: str = "end_turn") -> Message:
    return _message(TextBlock(type="text", text=text), stop=stop)


class FakeLLM:
    """Replays scripted replies and records every request."""

    model = "fake-model"

    def __init__(self, *replies: Message) -> None:
        self.replies = list(replies)
        self.requests: list[list[MessageParam]] = []

    async def complete(self, *, system: str, messages: list[MessageParam]) -> Message:
        assert system == SYSTEM_PROMPT
        self.requests.append(list(messages))
        if not self.replies:
            raise AssertionError("unexpected LLM call")
        return self.replies.pop(0)


@pytest.fixture
def raw_log() -> str:
    return REDIS_LOG.read_text(encoding="utf-8")


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None)


@pytest.fixture
def seeded(tmp_path: Path) -> HybridRetriever:
    r = HybridRetriever(IncidentStore(tmp_path / "chroma", "triage-kb", FakeEmbedder()))
    r.add(load_seed_incidents(SAMPLES))
    return r


# --- tool schema, token budget, evidence ----------------------------------------------------


def test_tool_schema_is_strict_and_matches_report() -> None:
    schema = triage_tool_schema()
    report_fields = set(TriageReport.model_fields) - {"run_id"}
    assert set(schema["properties"]) == report_fields
    assert set(schema["required"]) == report_fields
    assert schema["additionalProperties"] is False
    text = json.dumps(schema)
    for key in ("minimum", "maximum", "default", "title"):
        assert f'"{key}"' not in text
    assert schema["properties"]["category"]["enum"][-1] == "unknown"


def test_fit_lines_keeps_head_and_tail() -> None:
    lines = [f"line {i:03d} " + "x" * 40 for i in range(200)]
    assert fit_lines(lines[:3], 1_000) == lines[:3]
    fitted = fit_lines(lines, 500)
    assert fitted[0] == lines[0] and fitted[-1] == lines[-1]
    assert any("elided" in line for line in fitted)
    assert estimate_tokens("\n".join(fitted)) <= 500
    assert fit_lines(lines, 0) == []


def test_split_evidence() -> None:
    log = ["  E   AssertionError: assert 3 == 4", "Killed [×12]", "short"]
    grounded, ungrounded = split_evidence(
        [
            "AssertionError: assert 3 == 4",  # substring of a line
            "E AssertionError:   assert 3 == 4",  # whitespace differs
            "Killed",  # repeat marker stripped
            "AssertionError: assert 3 == 5",  # hallucinated
            "E",  # too short to count
        ],
        log,
    )
    assert grounded == [
        "AssertionError: assert 3 == 4",
        "E AssertionError:   assert 3 == 4",
        "Killed",
    ]
    assert ungrounded == ["AssertionError: assert 3 == 5", "E"]


# --- the triage loop ---------------------------------------------------------------------


async def test_valid_report_first_try(
    settings: Settings, seeded: HybridRetriever, raw_log: str
) -> None:
    llm = FakeLLM(_call(similar_incidents=["seed-01-orchestrix-redis-connection-refused", "bogus"]))
    service = TriageService(settings, llm=llm, retriever=seeded)
    out = await service.triage(raw_log, run_id="run-7", use_cache=False)

    assert out.attempts == 1 and not out.cached
    assert out.report.run_id == "run-7"
    assert out.report.category == "infrastructure"
    assert out.report.evidence_lines == [REDIS_LINE]
    # Ids the model wasn't shown are dropped.
    assert out.report.similar_incidents == ["seed-01-orchestrix-redis-connection-refused"]
    assert out.retrieved[0] == "seed-01-orchestrix-redis-connection-refused"
    assert len(out.retrieved) == settings.top_k
    assert (out.input_tokens, out.output_tokens) == (100, 20)
    assert out.model == "fake-model"
    prompt = cast(str, llm.requests[0][0]["content"])
    assert "<log>" in prompt and REDIS_LINE in prompt
    assert 'id="seed-01-orchestrix-redis-connection-refused"' in prompt


async def test_invalid_report_is_retried_with_the_error(settings: Settings, raw_log: str) -> None:
    llm = FakeLLM(_call(confidence=1.5), _call())
    out = await TriageService(settings, llm=llm).triage(raw_log, run_id="r", use_cache=False)
    assert out.attempts == 2
    assert (out.input_tokens, out.output_tokens) == (200, 40)
    retry = llm.requests[1]
    assert [m["role"] for m in retry] == ["user", "assistant", "user"]
    result = cast(list[dict[str, Any]], retry[2]["content"])[0]
    assert result["type"] == "tool_result" and result["is_error"] is True
    assert result["tool_use_id"] == "toolu_1"
    assert "confidence" in result["content"]


async def test_reply_without_tool_call_is_retried(settings: Settings, raw_log: str) -> None:
    llm = FakeLLM(_text("It looks like redis is down."), _call())
    out = await TriageService(settings, llm=llm).triage(raw_log, run_id="r", use_cache=False)
    assert out.attempts == 2
    assert TOOL_NAME in cast(str, llm.requests[1][-1]["content"])


async def test_hallucinated_evidence_is_retried(settings: Settings, raw_log: str) -> None:
    llm = FakeLLM(_call(evidence_lines=[REDIS_LINE, "redis: out of memory"]), _call())
    out = await TriageService(settings, llm=llm).triage(raw_log, run_id="r", use_cache=False)
    assert out.attempts == 2
    assert out.dropped_evidence == []
    assert not out.report.needs_human
    feedback = cast(list[dict[str, Any]], llm.requests[1][-1]["content"])[0]["content"]
    assert "redis: out of memory" in feedback


async def test_persistent_hallucination_is_dropped_and_flagged(
    settings: Settings, raw_log: str
) -> None:
    bad = ["redis: out of memory"]
    reply = _call(evidence_lines=[REDIS_LINE, *bad])
    llm = FakeLLM(reply, reply)
    out = await TriageService(settings, llm=llm).triage(raw_log, run_id="r", use_cache=False)
    assert out.report.evidence_lines == [REDIS_LINE]
    assert out.dropped_evidence == bad
    assert out.report.needs_human


async def test_valid_report_survives_a_bad_retry(settings: Settings, raw_log: str) -> None:
    llm = FakeLLM(_call(evidence_lines=["made up line"]), _call(category="nope"))
    out = await TriageService(settings, llm=llm).triage(raw_log, run_id="r", use_cache=False)
    assert out.report.category == "infrastructure"
    assert out.report.evidence_lines == [] and out.report.needs_human


async def test_gives_up_after_retries(settings: Settings, raw_log: str) -> None:
    llm = FakeLLM(_call(category="nope"), _text("no"))
    with pytest.raises(TriageError, match="2 attempt"):
        await TriageService(settings, llm=llm).triage(raw_log, run_id="r", use_cache=False)


async def test_retries_follow_settings(raw_log: str) -> None:
    settings = Settings(_env_file=None, llm_max_retries=0)
    with pytest.raises(TriageError, match="1 attempt"):
        await TriageService(settings, llm=FakeLLM(_text("no"))).triage(
            raw_log, run_id="r", use_cache=False
        )


async def test_refusal_raises(settings: Settings, raw_log: str) -> None:
    llm = FakeLLM(_text("", stop="refusal"))
    with pytest.raises(TriageError, match="declined"):
        await TriageService(settings, llm=llm).triage(raw_log, run_id="r", use_cache=False)


@pytest.mark.parametrize(
    ("overrides", "needs_human"),
    [
        ({}, False),
        ({"confidence": 0.3}, True),  # below the threshold
        ({"category": "unknown"}, True),
        ({"needs_human": True}, True),
    ],
)
async def test_needs_human_rules(
    settings: Settings, raw_log: str, overrides: dict[str, Any], needs_human: bool
) -> None:
    llm = FakeLLM(_call(**overrides))
    out = await TriageService(settings, llm=llm).triage(raw_log, run_id="r", use_cache=False)
    assert out.report.needs_human is needs_human


async def test_empty_log_raises(settings: Settings) -> None:
    with pytest.raises(TriageError, match="empty"):
        await TriageService(settings, llm=FakeLLM()).triage("", run_id="r")


# --- cache, retrieval modes, token budget -------------------------------------------------


async def test_exact_signature_of_resolved_incident_skips_llm(
    settings: Settings, seeded: HybridRetriever, raw_log: str
) -> None:
    out = await TriageService(settings, llm=FakeLLM(), retriever=seeded).triage(raw_log, run_id="r")
    assert out.cached and out.attempts == 0 and out.input_tokens == 0
    assert out.report.similar_incidents == ["seed-01-orchestrix-redis-connection-refused"]
    assert out.report.suggested_fix.startswith("Restart the redis service")
    assert out.report.evidence_lines == [REDIS_LINE]
    TriageReport.model_validate(out.report.model_dump())


async def test_unresolved_incident_is_not_a_cache_hit(
    settings: Settings, seeded: HybridRetriever
) -> None:
    raw = (SAMPLES / "31_jenkins_segfault_no_context.log").read_text(encoding="utf-8")
    llm = FakeLLM(_call(category="unknown", evidence_lines=[]))
    out = await TriageService(settings, llm=llm, retriever=seeded).triage(raw, run_id="r")
    assert not out.cached and out.attempts == 1


async def test_no_llm_and_no_cache_hit_raises(settings: Settings, raw_log: str) -> None:
    with pytest.raises(TriageError, match="no LLM"):
        await TriageService(settings, llm=None).triage(raw_log, run_id="r")


async def test_llm_alone_mode(settings: Settings, seeded: HybridRetriever, raw_log: str) -> None:
    llm = FakeLLM(_call())
    service = TriageService(settings, llm=llm, retriever=seeded, mode=None)
    out = await service.triage(raw_log, run_id="r", use_cache=False)
    assert out.retrieved == []
    assert "(no similar incidents found)" in cast(str, llm.requests[0][0]["content"])


async def test_prompt_fits_token_budget(seeded: HybridRetriever, raw_log: str) -> None:
    settings = Settings(_env_file=None, max_prompt_tokens=2_500)
    service = TriageService(settings, llm=None, retriever=seeded)
    ex = service.extract(raw_log)
    incidents = service.similar(ex)
    prompt, kept = service.build_prompt(ex, incidents, run_id="r", source="file", metadata={})
    assert len(kept) < len(incidents)
    assert estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(prompt) <= 2_500
    assert REDIS_LINE in prompt


def test_metadata_in_prompt(settings: Settings, raw_log: str) -> None:
    service = TriageService(settings, llm=None)
    ex = service.extract(raw_log)
    prompt, _ = service.build_prompt(
        ex, [], run_id="r", source="jenkins", metadata={"branch": "main", "os": "linux"}
    )
    assert "branch: main\nos: linux" in prompt and "source: jenkins" in prompt


# --- the Anthropic client wrapper ---------------------------------------------------------


class _FakeMessages:
    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> Message:
        self.kwargs = kwargs
        return _call()


class _FakeAnthropic:
    def __init__(self) -> None:
        self.messages = _FakeMessages()


@pytest.mark.parametrize("effort", [None, "low"])
async def test_claude_client_request_shape(effort: str | None) -> None:
    settings = Settings(_env_file=None, ANTHROPIC_MODEL="model-from-env", llm_effort=effort)
    fake = _FakeAnthropic()
    client = ClaudeClient(settings, client=cast(AsyncAnthropic, fake))
    await client.complete(system="sys", messages=[{"role": "user", "content": "hi"}])
    kw = fake.messages.kwargs
    assert kw["model"] == "model-from-env"
    assert kw["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    (tool,) = kw["tools"]
    assert tool["name"] == TOOL_NAME and tool["strict"] is True
    if effort is None:
        assert "output_config" not in kw or not isinstance(kw["output_config"], dict)
    else:
        assert kw["output_config"] == {"effort": "low"}


# --- CLI -------------------------------------------------------------------------------------


@pytest.fixture
def cli_llm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeLLM]:
    monkeypatch.setenv("LOGSAGE_CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(cli, "_load_embedder", lambda settings: FakeEmbedder())
    llm = FakeLLM()
    monkeypatch.setattr(cli, "_llm_client", lambda settings: llm)
    get_settings.cache_clear()
    yield llm
    get_settings.cache_clear()


def test_cli_triage_json_is_a_valid_report(cli_llm: FakeLLM) -> None:
    cli_llm.replies.append(_call())
    res = CliRunner().invoke(cli.app, ["triage", str(REDIS_LOG), "--json", "--run-id", "r1"])
    assert res.exit_code == 0, res.output
    # The empty-KB warning goes before the JSON; the report is the last JSON object.
    report = TriageReport.model_validate_json(res.output[res.output.index("{") :])
    assert report.run_id == "r1" and report.category == "infrastructure"


def test_cli_triage_cached_after_seed(cli_llm: FakeLLM) -> None:
    runner = CliRunner()
    assert runner.invoke(cli.app, ["seed"]).exit_code == 0
    res = runner.invoke(cli.app, ["triage", str(REDIS_LOG)])
    assert res.exit_code == 0, res.output
    assert "cached" in res.output and "infrastructure" in res.output
    assert cli_llm.requests == []

    cli_llm.replies.append(_call(similar_incidents=["seed-01-orchestrix-redis-connection-refused"]))
    res = runner.invoke(cli.app, ["triage", str(REDIS_LOG), "--no-cache", "--meta", "branch=main"])
    assert res.exit_code == 0, res.output
    assert "1 attempt" in res.output and "seed-01" in res.output
    assert "branch: main" in cast(str, cli_llm.requests[0][0]["content"])


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--retrieval", "magic"], "--retrieval"),
        (["--source", "svn"], "--source"),
        (["--meta", "novalue"], "key=value"),
    ],
)
def test_cli_triage_bad_options(cli_llm: FakeLLM, args: list[str], message: str) -> None:
    res = CliRunner().invoke(cli.app, ["triage", str(REDIS_LOG), *args])
    assert res.exit_code == 1 and message in res.output


def test_cli_triage_reports_failure(cli_llm: FakeLLM) -> None:
    cli_llm.replies.extend([_text("no"), _text("still no")])
    res = CliRunner().invoke(cli.app, ["triage", str(REDIS_LOG), "--retrieval", "none"])
    assert res.exit_code == 1 and "no valid report" in res.output


class _NoCredsMessages:
    async def create(self, **kwargs: Any) -> Message:
        raise TypeError('"Could not resolve authentication method. Expected one of api_key"')


class _BrokenMessages:
    async def create(self, **kwargs: Any) -> Message:
        raise TypeError("something else")


async def test_missing_credentials_become_a_clear_error() -> None:
    from logsage.llm.client import LLMNotConfiguredError

    settings = Settings(_env_file=None)
    fake = _FakeAnthropic()
    fake.messages = _NoCredsMessages()  # type: ignore[assignment]
    client = ClaudeClient(settings, client=cast(AsyncAnthropic, fake))
    with pytest.raises(LLMNotConfiguredError, match="ANTHROPIC_API_KEY"):
        await client.complete(system="s", messages=[{"role": "user", "content": "hi"}])
    fake.messages = _BrokenMessages()  # type: ignore[assignment]
    with pytest.raises(TypeError, match="something else"):
        await client.complete(system="s", messages=[{"role": "user", "content": "hi"}])
