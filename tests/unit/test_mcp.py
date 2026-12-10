"""Phase 7: the MCP server, driven in-process by the MCP SDK client (LLM mocked).

Each test opens the client with ``async with connect(...)`` in its own task: anyio cancel scopes
cannot be entered in an async fixture's setup and exited in its teardown.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp_types import CallToolResult

from logsage.config import Settings
from logsage.mcp_server import LogRoots, create_server
from logsage.models import TriageRecord
from logsage.service import LogSageService, feedback_incident_id
from tests.unit.test_api import KAFKA_LINE, KAFKA_LOG, Env
from tests.unit.test_triage import REDIS_LOG, ROOT, _call

READ_TOOLS = {
    "triage_log",
    "search_similar_failures",
    "get_run_log_excerpt",
    "list_recent_failures",
    "get_triage",
}


def _settings(**kw: Any) -> Settings:
    return Settings(_env_file=None, mcp_log_roots=[ROOT], **kw)


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


@asynccontextmanager
async def connect(env: Env, **settings: Any) -> AsyncIterator[Client]:
    async def factory() -> LogSageService:
        return env.service

    async with Client(create_server(factory, _settings(**settings))) as c:
        yield c


def _ok(result: CallToolResult) -> Any:
    assert not result.is_error, result.content
    return result.structured_content


def _error(result: CallToolResult) -> str:
    assert result.is_error
    text: str = result.content[0].text  # type: ignore[union-attr]
    return text


# --- tool listing ---------------------------------------------------------------------------------


async def test_read_only_tool_set(env: Env) -> None:
    async with connect(env) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == READ_TOOLS
    for name in READ_TOOLS - {"triage_log"}:
        annotations = tools[name].annotations
        assert annotations is not None and annotations.read_only_hint is True
    assert all(t.output_schema for t in tools.values())
    assert all(t.description for t in tools.values())


async def test_record_fix_needs_the_write_flag(env: Env) -> None:
    async with connect(env, enable_write_tools=True) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == READ_TOOLS | {"record_fix"}
    annotations = tools["record_fix"].annotations
    assert annotations is not None and annotations.read_only_hint is False


async def test_unregistered_write_tool_cannot_be_called(env: Env) -> None:
    async with connect(env) as client:
        args = {"run_id": "r", "category": "infrastructure", "fix": "x"}
        res = await client.call_tool("record_fix", args)
    assert res.is_error
    assert env.repo.feedback == []


# --- triage_log -----------------------------------------------------------------------------------


async def test_triage_log_from_path(env: Env) -> None:
    path = str(REDIS_LOG.relative_to(ROOT))  # relative paths resolve against the first root
    async with connect(env) as client:
        out = _ok(await client.call_tool("triage_log", {"log_path": path}))
    record = TriageRecord.model_validate(out)
    assert record.run_id == REDIS_LOG.stem
    assert record.outcome.cached and record.outcome.report.category == "infrastructure"
    assert env.repo.triages[0].run_id == REDIS_LOG.stem


async def test_triage_log_from_text(env: Env) -> None:
    env.llm.replies.append(_call(evidence_lines=[KAFKA_LINE]))
    args = {"log_text": KAFKA_LOG, "source": "github", "use_cache": False}
    async with connect(env) as client:
        record = TriageRecord.model_validate(_ok(await client.call_tool("triage_log", args)))
    assert record.run_id == "pasted-log" and record.source == "github"
    assert record.outcome.report.evidence_lines == [KAFKA_LINE]
    assert len(env.llm.requests) == 1


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({}, "exactly one"),
        ({"log_path": "a.log", "log_text": "x"}, "exactly one"),
        ({"log_text": "   "}, "empty"),
        ({"log_path": "/etc/passwd"}, "outside the allowed"),
        ({"log_path": "../../../../etc/passwd"}, "outside the allowed"),
        ({"log_path": "data/sample_logs/missing.log"}, "no such log file"),
    ],
)
async def test_triage_log_rejects(env: Env, args: dict[str, Any], message: str) -> None:
    async with connect(env) as client:
        assert message in _error(await client.call_tool("triage_log", args))
    assert env.repo.triages == []


async def test_triage_failure_is_a_readable_tool_error(env: Env) -> None:
    env.llm.replies.extend([_call(category="nope")] * 3)
    async with connect(env) as client:
        text = _error(await client.call_tool("triage_log", {"log_text": KAFKA_LOG}))
    assert "triage failed" in text


# --- read tools -----------------------------------------------------------------------------------


async def test_search_similar_failures(env: Env) -> None:
    async with connect(env) as client:
        hybrid = _ok(await client.call_tool("search_similar_failures", {"query": "redis refused"}))
        bm25 = _ok(
            await client.call_tool(
                "search_similar_failures", {"query": "NullPointerException", "k": 1, "mode": "bm25"}
            )
        )
    assert len(hybrid["result"]) == 5
    assert all(r["incident"]["incident_id"] for r in hybrid["result"])
    assert len(bm25["result"]) == 1 and bm25["result"][0]["vector_rank"] is None


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"query": "x", "k": 0}, "between 1 and 20"),
        ({"query": "x", "k": 50}, "between 1 and 20"),
        ({"query": "x", "mode": "magic"}, "Input should be"),  # Literal -> schema enum,
    ],
)
async def test_search_validation(env: Env, args: dict[str, Any], message: str) -> None:
    async with connect(env) as client:
        assert message in _error(await client.call_tool("search_similar_failures", args))


async def test_search_without_knowledge_base(tmp_path: Path) -> None:
    async with connect(Env(tmp_path, retrieval=False)) as client:
        text = _error(await client.call_tool("search_similar_failures", {"query": "redis"}))
    assert "logsage seed" in text


async def test_get_run_log_excerpt(env: Env) -> None:
    async with connect(env) as client:
        out = _ok(await client.call_tool("get_run_log_excerpt", {"log_path": str(REDIS_LOG)}))
    assert "ConnectionError" in out["primary_signature"]
    assert 0 < out["clean_lines"] <= out["raw_lines"]
    assert any("Connection refused" in b["text"] for b in out["blocks"])


async def test_history_tools(env: Env) -> None:
    async with connect(env) as client:
        assert _ok(await client.call_tool("list_recent_failures", {}))["result"] == []
        assert "triage_log first" in _error(await client.call_tool("get_triage", {"run_id": "r1"}))

        await client.call_tool("triage_log", {"log_path": str(REDIS_LOG), "run_id": "r1"})
        env.clock.advance(minutes=1)
        await client.call_tool("triage_log", {"log_path": str(REDIS_LOG), "run_id": "r2"})
        recent = _ok(await client.call_tool("list_recent_failures", {"limit": 5}))["result"]
        one = _ok(await client.call_tool("get_triage", {"run_id": "r1"}))
        bad = _error(await client.call_tool("list_recent_failures", {"limit": 0}))
    assert [r["run_id"] for r in recent] == ["r2", "r1"]
    assert recent[0]["category"] == "infrastructure"
    assert TriageRecord.model_validate(one).run_id == "r1"
    assert "limit" in bad


# --- record_fix -----------------------------------------------------------------------------------


async def test_record_fix_feeds_the_next_triage(env: Env) -> None:
    env.llm.replies.append(_call(category="flaky_test", evidence_lines=[KAFKA_LINE]))
    async with connect(env, enable_write_tools=True) as client:
        await client.call_tool("triage_log", {"log_text": KAFKA_LOG, "run_id": "gh-1"})
        fix = {"run_id": "gh-1", "category": "infrastructure", "fix": "  Start kafka first.  "}
        out = _ok(await client.call_tool("record_fix", fix))
        again = _ok(await client.call_tool("triage_log", {"log_text": KAFKA_LOG, "run_id": "gh-2"}))
    assert out["incident_id"] == feedback_incident_id("gh-1")
    assert again["outcome"]["cached"]
    assert again["outcome"]["report"]["suggested_fix"] == "Start kafka first."
    assert len(env.llm.requests) == 1


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"run_id": "ghost", "category": "infrastructure", "fix": "x"}, "not been triaged"),
        ({"run_id": "ghost", "category": "infrastructure", "fix": "  "}, "must not be empty"),
        ({"run_id": "ghost", "category": "bogus", "fix": "x"}, "Input should be"),
    ],
)
async def test_record_fix_errors(env: Env, args: dict[str, Any], message: str) -> None:
    async with connect(env, enable_write_tools=True) as client:
        assert message in _error(await client.call_tool("record_fix", args))
    assert env.repo.feedback == []


# --- plumbing -------------------------------------------------------------------------------------


async def test_service_is_built_once(env: Env) -> None:
    calls: list[int] = []

    async def factory() -> LogSageService:
        calls.append(1)
        return env.service

    server = create_server(factory, _settings())
    async with Client(server) as client:
        assert not calls  # built lazily, on the first tool call
        await client.call_tool("list_recent_failures", {})
        await client.call_tool("list_recent_failures", {})
    assert len(calls) == 1


def test_log_roots_refuse_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "logs"
    root.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("secret")
    (root / "link.log").symlink_to(secret)
    (root / "ok.log").write_text("ERROR boom")
    roots = LogRoots([root])
    assert roots.read("ok.log") == "ERROR boom"
    with pytest.raises(Exception, match="outside the allowed"):
        roots.read("link.log")
    with pytest.raises(Exception, match="no such log file"):
        roots.read(str(root))
