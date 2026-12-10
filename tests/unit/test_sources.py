"""Phase 9: fetching failed-run logs from Jenkins, GitHub Actions and Orchestrix (HTTP mocked)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from logsage import cli
from logsage.config import Settings
from logsage.ingest.sources import (
    GitHubActionsSource,
    JenkinsSource,
    LogSourceError,
    OrchestrixSource,
)
from logsage.models import TriageRecord
from tests.unit.test_triage import REDIS_LOG

Handler = Callable[[httpx.Request], httpx.Response]


def _client(routes: dict[str, httpx.Response], seen: list[httpx.Request] | None = None) -> Any:
    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        key = request.url.copy_with(query=None).raw_path.decode()
        return routes.get(key, httpx.Response(404))

    return httpx.Client(transport=httpx.MockTransport(handle))


# --- Jenkins --------------------------------------------------------------------------------------


def test_jenkins_job_path() -> None:
    assert JenkinsSource.job_path("nightly") == "/job/nightly"
    assert JenkinsSource.job_path("team/api build/main") == "/job/team/job/api%20build/job/main"
    with pytest.raises(LogSourceError, match="JOB_NAME"):
        JenkinsSource.job_path(" / ")


def test_jenkins_fetch() -> None:
    routes = {"/jenkins/job/team/job/api/42/consoleText": httpx.Response(200, text="ERROR boom")}
    src = JenkinsSource("https://ci.example.com/jenkins/", _client(routes))
    log = src.fetch("team/api", "42")
    assert (log.source, log.run_id, log.text) == ("jenkins", "team/api#42", "ERROR boom")
    assert log.metadata["url"] == "https://ci.example.com/jenkins/job/team/job/api/42/"


@pytest.mark.parametrize(
    ("status", "message"), [(401, "access denied"), (404, "not found"), (500, "HTTP 500")]
)
def test_jenkins_http_errors(status: int, message: str) -> None:
    routes = {"/job/x/1/consoleText": httpx.Response(status)}
    with pytest.raises(LogSourceError, match=message):
        JenkinsSource("https://ci", _client(routes)).fetch("x", "1")


def test_jenkins_network_error() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    src = JenkinsSource("https://ci", httpx.Client(transport=httpx.MockTransport(boom)))
    with pytest.raises(LogSourceError, match="could not fetch"):
        src.fetch("x", "1")


def test_jenkins_from_settings() -> None:
    with pytest.raises(LogSourceError, match="LOGSAGE_JENKINS_URL"):
        JenkinsSource.from_settings(Settings(_env_file=None))
    settings = Settings(
        _env_file=None,
        jenkins_url="https://ci",
        jenkins_user="bot",
        jenkins_token=SecretStr("t0ken"),
    )
    src = JenkinsSource.from_settings(settings)
    assert src.client.auth is not None


# --- GitHub Actions -------------------------------------------------------------------------------


def _jobs(*jobs: tuple[int, str, str]) -> httpx.Response:
    return httpx.Response(
        200, json={"jobs": [{"id": i, "name": n, "conclusion": c} for i, n, c in jobs]}
    )


def test_github_fetches_only_failed_jobs() -> None:
    base = "/repos/acme/app/actions"
    routes = {
        f"{base}/runs/7/jobs": _jobs((1, "lint", "success"), (2, "test", "failure")),
        f"{base}/jobs/2/logs": httpx.Response(200, text="FAILED tests/test_x.py::test_y"),
    }
    seen: list[httpx.Request] = []
    log = GitHubActionsSource(_client(routes, seen)).fetch("acme/app", "7")
    assert log.run_id == "acme/app#7" and log.metadata["jobs"] == "test"
    assert "===== job test (failure) =====" in log.text and "test_y" in log.text
    assert not any("/jobs/1/logs" in str(r.url) for r in seen)


def test_github_all_jobs_when_none_failed() -> None:
    base = "/repos/acme/app/actions"
    routes = {
        f"{base}/runs/7/jobs": _jobs((1, "build", "success")),
        f"{base}/jobs/1/logs": httpx.Response(200, text="ok"),
    }
    assert GitHubActionsSource(_client(routes)).fetch("acme/app", "7").metadata["jobs"] == "build"


def test_github_errors() -> None:
    src = GitHubActionsSource(_client({"/repos/a/b/actions/runs/1/jobs": _jobs()}))
    with pytest.raises(LogSourceError, match="no jobs"):
        src.fetch("a/b", "1")
    with pytest.raises(LogSourceError, match="owner/name"):
        src.fetch("just-a-name", "1")
    with pytest.raises(LogSourceError, match="LOGSAGE_GITHUB_TOKEN"):
        GitHubActionsSource.from_settings(Settings(_env_file=None))


def test_github_token_header() -> None:
    settings = Settings(_env_file=None, github_token=SecretStr("ghp_x"))
    src = GitHubActionsSource.from_settings(settings)
    assert src.client.headers["Authorization"] == "Bearer ghp_x"


# --- Orchestrix -----------------------------------------------------------------------------------


def _run_view(*tasks: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200, json={"suite_name": "smoke", "commit": "abc123", "tasks": list(tasks)}
    )


def test_orchestrix_fetches_failed_task_logs() -> None:
    routes = {
        "/runs/r1": _run_view(
            {"task_id": "t-ok", "plugin": "pytest_suite", "last_status": "passed"},
            {"task_id": "t-bad", "plugin": "pytest_suite", "last_status": "failed"},
            {
                "task_id": "t-slow",
                "plugin": "shell",
                "last_status": "timeout",
                "stdout_tail": "still waiting",
                "error": "timed out after 60s",
            },
        ),
        "/runs/r1/tasks/t-bad/log": httpx.Response(200, text="AssertionError: 1 != 2"),
    }
    log = OrchestrixSource("http://orx:8000", _client(routes)).fetch("r1")
    assert log.source == "orchestrix" and log.run_id == "r1"
    assert log.metadata == {"suite": "smoke", "commit": "abc123", "failed_tasks": "t-bad, t-slow"}
    assert "task t-bad plugin=pytest_suite (failed)" in log.text
    assert "AssertionError: 1 != 2" in log.text
    # no stored output for t-slow: falls back to the run view's tail and error
    assert "still waiting\ntimed out after 60s" in log.text
    assert "t-ok" not in log.text


def test_orchestrix_errors() -> None:
    src = OrchestrixSource("http://orx", _client({"/runs/r1": _run_view()}))
    with pytest.raises(LogSourceError, match="no failed tasks"):
        src.fetch("r1")
    with pytest.raises(LogSourceError, match="not found"):
        src.fetch("missing")
    with pytest.raises(LogSourceError, match="LOGSAGE_ORCHESTRIX_URL"):
        OrchestrixSource.from_settings(Settings(_env_file=None))


# --- CLI ------------------------------------------------------------------------------------------


@pytest.fixture
def cli_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Settings:
    """CLI settings with no KB or Claude; sources are patched to serve REDIS_LOG."""
    settings = Settings(
        _env_file=None, chroma_dir=tmp_path / "chroma", embedder_dir=tmp_path / "none"
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    def fetch(self: JenkinsSource, job: str, build: str) -> Any:
        from logsage.ingest.sources import FetchedLog

        return FetchedLog("jenkins", f"{job}#{build}", REDIS_LOG.read_text(), {"job": job})

    monkeypatch.setattr(JenkinsSource, "fetch", fetch)
    return settings


def test_cli_triage_needs_exactly_one_input(cli_env: Settings) -> None:
    res = CliRunner().invoke(cli.app, ["triage"])
    assert res.exit_code == 1 and "one of them" in res.output
    res = CliRunner().invoke(cli.app, ["triage", str(REDIS_LOG), "--run", "1"])
    assert res.exit_code == 1 and "one of them" in res.output


def test_cli_run_needs_a_remote_source(cli_env: Settings) -> None:
    res = CliRunner().invoke(cli.app, ["triage", "--run", "1"])
    assert res.exit_code == 1 and "--source jenkins, github or orchestrix" in res.output


def test_cli_source_not_configured(cli_env: Settings) -> None:
    res = CliRunner().invoke(cli.app, ["triage", "--source", "orchestrix", "--run", "1"])
    assert res.exit_code == 1 and "LOGSAGE_ORCHESTRIX_URL" in res.output
    # GitHub runners set GITHUB_REPOSITORY, which --repo defaults to: unset it here.
    res = CliRunner().invoke(
        cli.app, ["triage", "--source", "github", "--run", "1"], env={"GITHUB_REPOSITORY": None}
    )
    assert res.exit_code == 1 and "--repo" in res.output


def test_cli_jenkins_run_reaches_triage(cli_env: Settings, tmp_path: Path) -> None:
    # No KB and no Claude credentials here, so the triage itself fails cleanly after the fetch;
    # the cached end-to-end path is covered by test_cli_out_and_store below.
    cli_env.jenkins_url = "https://ci"
    res = CliRunner().invoke(
        cli.app,
        ["triage", "--source", "jenkins", "--run", "42", "--job", "nightly"],
        env={"ANTHROPIC_API_KEY": ""},
    )
    assert res.exit_code == 1
    assert "credentials" in res.output or "authentication" in res.output.lower()


def test_cli_out_and_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cli_env: Settings
) -> None:
    from logsage.llm.triage import TriageService
    from logsage.models import TriageOutcome, TriageReport

    report = TriageReport(
        run_id="nightly#42", category="infrastructure", confidence=0.95, summary="s",
        probable_root_cause="r", suggested_fix="f", needs_human=False,
    )  # fmt: skip

    async def fake_triage(self: TriageService, raw: str, **kw: Any) -> TriageOutcome:
        assert "redis" in raw
        return TriageOutcome(report=report, cached=True, signature="sig")

    stored: list[TriageRecord] = []

    async def fake_store(settings: Settings, record: TriageRecord) -> None:
        stored.append(record)

    monkeypatch.setattr(TriageService, "triage", fake_triage)
    monkeypatch.setattr(cli, "_store", fake_store)
    cli_env.jenkins_url = "https://ci"
    out = tmp_path / "artifacts" / "triage.json"
    res = CliRunner().invoke(
        cli.app,
        ["triage", "--source", "jenkins", "--run", "42", "--out", str(out), "--store"],
        env={"JOB_NAME": "nightly"},
    )
    assert res.exit_code == 0, res.output
    record = TriageRecord.model_validate(json.loads(out.read_text()))
    assert record.run_id == "nightly#42" and record.source == "jenkins"
    assert record.metadata == {"job": "nightly"}
    assert stored == [record]
    assert "infrastructure" in res.output
