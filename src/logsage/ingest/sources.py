"""Fetch failed-run logs from CI systems: Jenkins, GitHub Actions and Orchestrix.

Each source returns a ``FetchedLog``: the text to triage plus a run id and metadata (job,
build, URL, ...). Credentials come from settings (env vars); none are logged. Only the failing
parts are fetched where the CI system can tell which parts failed (GitHub jobs, Orchestrix
tasks), which keeps the log, and the prompt, small.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import quote

import httpx

from logsage.config import Settings
from logsage.models import Source

TIMEOUT_S = 30.0
GITHUB_API = "https://api.github.com"
FAILED_CONCLUSIONS = frozenset({"failure", "timed_out", "cancelled"})
ORCHESTRIX_FAILED = frozenset({"failed", "error", "timeout"})


class LogSourceError(RuntimeError):
    """The log could not be fetched (not configured, not found, auth or network error)."""


@dataclass(frozen=True)
class FetchedLog:
    source: Source
    run_id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


def _get(client: httpx.Client, url: str, what: str) -> httpx.Response:
    try:
        resp = client.get(url)
    except httpx.HTTPError as exc:
        raise LogSourceError(f"could not fetch {what}: {exc}") from exc
    if resp.status_code in (401, 403):
        raise LogSourceError(f"{what}: access denied (HTTP {resp.status_code}); check credentials")
    if resp.status_code == 404:
        raise LogSourceError(f"{what}: not found")
    if resp.is_error:
        raise LogSourceError(f"{what}: HTTP {resp.status_code}")
    return resp


def _section(title: str, body: str) -> str:
    return f"===== {title} =====\n{body.rstrip()}\n"


class JenkinsSource:
    """``consoleText`` of a build. Folder jobs use slashes: ``team/project/main``."""

    def __init__(self, base_url: str, client: httpx.Client) -> None:
        self.base_url = base_url.rstrip("/")
        self.client = client

    @classmethod
    def from_settings(cls, settings: Settings) -> JenkinsSource:
        if not settings.jenkins_url:
            raise LogSourceError("set LOGSAGE_JENKINS_URL (Jenkins sets JENKINS_URL in builds)")
        auth = None
        if settings.jenkins_user and settings.jenkins_token:
            auth = (settings.jenkins_user, settings.jenkins_token.get_secret_value())
        return cls(settings.jenkins_url, httpx.Client(auth=auth, timeout=TIMEOUT_S))

    @staticmethod
    def job_path(job: str) -> str:
        parts = [p.strip() for p in job.split("/") if p.strip()]
        if not parts:
            raise LogSourceError("Jenkins job name is empty (pass --job or set JOB_NAME)")
        return "".join(f"/job/{quote(p, safe='')}" for p in parts)

    def build_url(self, job: str, build: str) -> str:
        return f"{self.base_url}{self.job_path(job)}/{quote(build, safe='')}/"

    def fetch(self, job: str, build: str) -> FetchedLog:
        url = self.build_url(job, build)
        text = _get(self.client, url + "consoleText", f"Jenkins {job} #{build}").text
        return FetchedLog(
            source="jenkins",
            run_id=f"{job}#{build}",
            text=text,
            metadata={"job": job, "build": build, "url": url},
        )


class GitHubActionsSource:
    """Logs of the failed jobs of a workflow run (all jobs if none is marked failed)."""

    def __init__(self, client: httpx.Client, *, api_url: str = GITHUB_API) -> None:
        self.client = client
        self.api_url = api_url.rstrip("/")

    @classmethod
    def from_settings(cls, settings: Settings) -> GitHubActionsSource:
        if settings.github_token is None:
            raise LogSourceError("set LOGSAGE_GITHUB_TOKEN (needs actions:read on the repo)")
        headers = {
            "Authorization": f"Bearer {settings.github_token.get_secret_value()}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        return cls(httpx.Client(headers=headers, timeout=TIMEOUT_S, follow_redirects=True))

    def fetch(self, repo: str, run: str) -> FetchedLog:
        if repo.count("/") != 1:
            raise LogSourceError(f"GitHub repo must be owner/name, got {repo!r}")
        base = f"{self.api_url}/repos/{repo}/actions"
        jobs = _get(self.client, f"{base}/runs/{run}/jobs?per_page=100", f"{repo} run {run}")
        listed = jobs.json().get("jobs", [])
        failed = [j for j in listed if j.get("conclusion") in FAILED_CONCLUSIONS] or listed
        if not failed:
            raise LogSourceError(f"{repo} run {run} has no jobs")
        parts = [
            _section(
                f"job {j['name']} ({j.get('conclusion')})",
                _get(self.client, f"{base}/jobs/{j['id']}/logs", f"log of job {j['name']}").text,
            )
            for j in failed
        ]
        return FetchedLog(
            source="github",
            run_id=f"{repo}#{run}",
            text="\n".join(parts),
            metadata={
                "repo": repo,
                "run": run,
                "jobs": ", ".join(j["name"] for j in failed),
                "url": f"https://github.com/{repo}/actions/runs/{run}",
            },
        )


class OrchestrixSource:
    """Stored output of the failed tasks of an Orchestrix run (controller REST API)."""

    def __init__(self, base_url: str, client: httpx.Client) -> None:
        self.base_url = base_url.rstrip("/")
        self.client = client

    @classmethod
    def from_settings(cls, settings: Settings) -> OrchestrixSource:
        if not settings.orchestrix_url:
            raise LogSourceError(
                "set LOGSAGE_ORCHESTRIX_URL (the Orchestrix controller, e.g. http://localhost:8000)"
            )
        return cls(settings.orchestrix_url, httpx.Client(timeout=TIMEOUT_S))

    def fetch(self, run: str) -> FetchedLog:
        run_q = quote(run, safe="")
        view = _get(self.client, f"{self.base_url}/runs/{run_q}", f"Orchestrix run {run}").json()
        tasks = [t for t in view.get("tasks", []) if t.get("last_status") in ORCHESTRIX_FAILED]
        if not tasks:
            raise LogSourceError(f"Orchestrix run {run} has no failed tasks")
        parts = []
        for task in tasks:
            task_id = task["task_id"]
            url = f"{self.base_url}/runs/{run_q}/tasks/{quote(task_id, safe='')}/log"
            try:
                body = _get(self.client, url, f"log of task {task_id}").text
            except LogSourceError:
                # No stored output (Mongo off or expired): use what the run view keeps.
                body = "\n".join(filter(None, [task.get("stdout_tail", ""), task.get("error")]))
            title = f"task {task_id} plugin={task.get('plugin', '?')} ({task['last_status']})"
            parts.append(_section(title, body))
        return FetchedLog(
            source="orchestrix",
            run_id=run,
            text="\n".join(parts),
            metadata={
                "suite": str(view.get("suite_name", "")),
                "commit": str(view.get("commit") or ""),
                "failed_tasks": ", ".join(t["task_id"] for t in tasks),
            },
        )
