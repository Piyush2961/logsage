"""Phase 6: REST API, history storage and the feedback loop (in-memory store, LLM mocked)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import anthropic
import pytest
from fastapi.testclient import TestClient
from pymongo.errors import ServerSelectionTimeoutError
from typer.testing import CliRunner

from logsage import cli
from logsage.api import create_app
from logsage.config import Settings, get_settings
from logsage.llm.triage import TriageService
from logsage.models import Incident, TriageRecord
from logsage.retrieval.hybrid import HybridRetriever
from logsage.retrieval.knowledge_base import load_seed_incidents
from logsage.retrieval.vector_store import IncidentStore
from logsage.service import LogSageService, build_service, feedback_incident_id
from logsage.storage.repository import InMemoryRepository
from tests.unit.test_retrieval import FakeEmbedder
from tests.unit.test_triage import REDIS_LOG, SAMPLES, FakeLLM, _call

T0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)

# A failure that is not in the seeded knowledge base.
KAFKA_LINE = "kafka.errors.NoBrokersAvailable: NoBrokersAvailable"
KAFKA_LOG = "\n".join(
    [
        "Run pytest tests/integration",
        "collected 12 items",
        "Traceback (most recent call last):",
        '  File "/app/worker/consumer.py", line 41, in connect',
        "    self.consumer = KafkaConsumer(bootstrap_servers=BROKERS)",
        KAFKA_LINE,
        "Error: Process completed with exit code 1.",
    ]
)


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kw: float) -> None:
        self.now += timedelta(**kw)


class Env:
    def __init__(self, tmp_path: Path, *, retrieval: bool = True, token: str | None = None):
        self.settings = Settings(_env_file=None, api_token=token)
        self.llm = FakeLLM()
        self.repo = InMemoryRepository()
        self.clock = Clock()
        self.retriever: HybridRetriever | None = None
        if retrieval:
            store = IncidentStore(tmp_path / "chroma", "api-kb", FakeEmbedder())
            self.retriever = HybridRetriever(store)
            self.retriever.add(load_seed_incidents(SAMPLES))
        self.service = LogSageService(
            triage=TriageService(self.settings, llm=self.llm, retriever=self.retriever),
            repo=self.repo,
            retriever=self.retriever,
            clock=self.clock,
        )

    def client(self) -> TestClient:
        return TestClient(create_app(self.service, self.settings))


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


@pytest.fixture
def client(env: Env) -> Iterator[TestClient]:
    with env.client() as c:
        yield c


def _triage(client: TestClient, log: str, run_id: str, **extra: Any) -> dict[str, Any]:
    res = client.post("/triage", json={"log": log, "run_id": run_id, **extra})
    assert res.status_code == 200, res.text
    body: dict[str, Any] = res.json()
    return body


# --- triage + history ------------------------------------------------------------------------


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["storage"] == "ok" and body["incidents"] == 32


def test_post_triage_cached_and_stored(client: TestClient, env: Env) -> None:
    body = _triage(client, REDIS_LOG.read_text(encoding="utf-8"), "orx-1", source="orchestrix")
    record = TriageRecord.model_validate(body)
    assert record.outcome.cached and record.source == "orchestrix"
    assert record.outcome.report.run_id == "orx-1"
    assert "Connection refused" in record.outcome.excerpt
    assert env.llm.requests == []
    assert client.get("/triage/orx-1").json() == body


def test_post_triage_calls_llm(client: TestClient, env: Env) -> None:
    env.llm.replies.append(_call(evidence_lines=[KAFKA_LINE], category="infrastructure"))
    body = _triage(client, KAFKA_LOG, "gh-9", source="github", metadata={"branch": "main"})
    assert not body["outcome"]["cached"] and body["outcome"]["attempts"] == 1
    assert body["outcome"]["report"]["evidence_lines"] == [KAFKA_LINE]
    assert body["metadata"] == {"branch": "main"}
    assert "branch: main" in env.llm.requests[0][0]["content"]


@pytest.mark.parametrize(
    "payload",
    [
        {"log": "", "run_id": "r"},
        {"log": "x", "run_id": ""},
        {"log": "x", "run_id": "r", "source": "svn"},
        {"run_id": "r"},
    ],
)
def test_post_triage_rejects_bad_bodies(client: TestClient, payload: dict[str, Any]) -> None:
    assert client.post("/triage", json=payload).status_code == 422


def test_triage_error_is_422(client: TestClient, env: Env) -> None:
    env.llm.replies.extend([_call(category="nope"), _call(category="nope")])
    res = client.post("/triage", json={"log": KAFKA_LOG, "run_id": "r"})
    assert res.status_code == 422 and "no valid report" in res.json()["detail"]
    assert env.repo.triages == []


class _RaisingLLM:
    model = "x"

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    async def complete(self, **_: Any) -> Any:
        raise self.exc


def test_llm_not_configured_is_503(env: Env) -> None:
    env.service.triage_service.llm = _RaisingLLM(anthropic.AnthropicError("no credentials"))
    with env.client() as c:
        res = c.post("/triage", json={"log": KAFKA_LOG, "run_id": "r"})
    assert res.status_code == 503 and "not configured" in res.json()["detail"]


def test_history_unavailable_is_503(env: Env) -> None:
    async def boom(*_: Any, **__: Any) -> None:
        raise ServerSelectionTimeoutError("no mongo")

    env.repo.save_triage = boom  # type: ignore[method-assign]
    env.repo.ping = boom  # type: ignore[method-assign]
    with env.client() as c:
        res = c.post("/triage", json={"log": REDIS_LOG.read_text(encoding="utf-8"), "run_id": "r"})
        assert res.status_code == 503 and "history" in res.json()["detail"]
        assert c.get("/health").json()["storage"].startswith("error")


def test_get_unknown_run_is_404(client: TestClient) -> None:
    assert client.get("/triage/nope").status_code == 404


def test_recent_triages(client: TestClient, env: Env) -> None:
    raw = REDIS_LOG.read_text(encoding="utf-8")
    _triage(client, raw, "old")
    env.clock.advance(hours=30)
    _triage(client, raw, "new-1")
    env.clock.advance(minutes=5)
    _triage(client, raw, "new-2")
    ids = [r["run_id"] for r in client.get("/triage").json()]
    assert ids == ["new-2", "new-1"]
    assert [r["run_id"] for r in client.get("/triage?since_hours=48").json()][-1] == "old"
    assert len(client.get("/triage?since_hours=48&limit=1").json()) == 1
    assert client.get("/triage?limit=0").status_code == 422


def test_latest_triage_wins(client: TestClient, env: Env) -> None:
    raw = REDIS_LOG.read_text(encoding="utf-8")
    _triage(client, raw, "r", metadata={"try": "1"})
    env.clock.advance(minutes=1)
    _triage(client, raw, "r", metadata={"try": "2"})
    assert client.get("/triage/r").json()["metadata"] == {"try": "2"}


# --- feedback loop -----------------------------------------------------------------------------


def test_feedback_creates_incident_used_by_next_triage(client: TestClient, env: Env) -> None:
    env.llm.replies.append(
        _call(category="flaky_test", evidence_lines=[KAFKA_LINE], confidence=0.5)
    )
    first = _triage(client, KAFKA_LOG, "gh-100")
    assert first["outcome"]["report"]["category"] == "flaky_test"

    res = client.post(
        "/feedback",
        json={
            "run_id": "gh-100",
            "correct_category": "infrastructure",
            "actual_fix": "Start the kafka service before the integration stage.",
            "root_cause": "Kafka broker container was not started on the runner.",
        },
    )
    assert res.status_code == 201, res.text
    incident_id = res.json()["incident_id"]
    assert incident_id == feedback_incident_id("gh-100")

    incidents = {i["incident_id"]: i for i in client.get("/incidents?limit=1000").json()}
    assert len(incidents) == 33
    new = Incident.model_validate(incidents[incident_id])
    assert new.category == "infrastructure" and new.is_resolved
    assert new.signature == first["outcome"]["signature"]
    assert KAFKA_LINE in new.excerpt

    # Same failure again: answered from the new incident, no LLM call.
    second = _triage(client, KAFKA_LOG, "gh-101")
    assert second["outcome"]["cached"]
    report = second["outcome"]["report"]
    assert report["category"] == "infrastructure"
    assert report["suggested_fix"] == "Start the kafka service before the integration stage."
    assert report["similar_incidents"] == [incident_id]
    assert len(env.llm.requests) == 1

    assert env.repo.feedback[0].incident_id == incident_id


def test_feedback_without_fix_only_stores(client: TestClient, env: Env) -> None:
    _triage(client, REDIS_LOG.read_text(encoding="utf-8"), "r")
    res = client.post("/feedback", json={"run_id": "r", "correct_category": "flaky_test"})
    assert res.status_code == 201 and res.json()["incident_id"] is None
    assert len(client.get("/incidents?limit=1000").json()) == 32
    assert env.repo.feedback[0].feedback.correct_category == "flaky_test"


def test_feedback_root_cause_defaults_to_report(client: TestClient, env: Env) -> None:
    env.llm.replies.append(_call(evidence_lines=[KAFKA_LINE], probable_root_cause="broker down"))
    _triage(client, KAFKA_LOG, "r")
    iid = client.post(
        "/feedback", json={"run_id": "r", "correct_category": "infrastructure", "actual_fix": "f"}
    ).json()["incident_id"]
    assert env.retriever is not None
    assert env.retriever.store.get([iid])[0].root_cause == "broker down"


def test_repeated_feedback_updates_the_same_incident(client: TestClient, env: Env) -> None:
    _triage(client, REDIS_LOG.read_text(encoding="utf-8"), "r")
    for fix in ("first fix", "second fix"):
        env.clock.advance(minutes=1)
        body = {"run_id": "r", "correct_category": "infrastructure", "actual_fix": fix}
        assert client.post("/feedback", json=body).status_code == 201
    assert env.retriever is not None and env.retriever.store.count() == 33
    # Newer than the seed incident with the same signature, so it now wins the cache.
    again = _triage(client, REDIS_LOG.read_text(encoding="utf-8"), "r2")
    assert again["outcome"]["report"]["suggested_fix"] == "second fix"


def test_feedback_for_unknown_run_is_404(client: TestClient) -> None:
    res = client.post("/feedback", json={"run_id": "ghost", "correct_category": "unknown"})
    assert res.status_code == 404


def test_feedback_validation(client: TestClient) -> None:
    bad = {"run_id": "r", "correct_category": "infrastructure", "actual_fix": ""}
    assert client.post("/feedback", json=bad).status_code == 422
    wrong = {"run_id": "r", "correct_category": "x"}
    assert client.post("/feedback", json=wrong).status_code == 422


def test_incidents_filter(client: TestClient) -> None:
    flaky = client.get("/incidents?category=flaky_test").json()
    assert flaky and all(i["category"] == "flaky_test" for i in flaky)
    assert len(client.get("/incidents?limit=3").json()) == 3
    assert client.get("/incidents?category=nope").status_code == 422


def test_feedback_incident_id() -> None:
    assert feedback_incident_id("orchestrix-nightly#1202") == feedback_incident_id(
        "orchestrix-nightly#1202"
    )
    assert feedback_incident_id("a/b") != feedback_incident_id("a-b")
    assert feedback_incident_id("Jenkins #12").startswith("fb-jenkins-12-")
    assert feedback_incident_id("###").startswith("fb-run-")


# --- no knowledge base, auth, wiring -----------------------------------------------------------


def test_without_knowledge_base(tmp_path: Path) -> None:
    env = Env(tmp_path, retrieval=False)
    env.llm.replies.append(_call(evidence_lines=[KAFKA_LINE]))
    with env.client() as c:
        assert c.get("/health").json()["incidents"] is None
        assert c.get("/incidents").status_code == 503
        _triage(c, KAFKA_LOG, "r")
        fix = {"run_id": "r", "correct_category": "infrastructure", "actual_fix": "f"}
        assert c.post("/feedback", json=fix).status_code == 503
        no_fix = {"run_id": "r", "correct_category": "infrastructure"}
        assert c.post("/feedback", json=no_fix).status_code == 201


def test_bearer_token(tmp_path: Path) -> None:
    env = Env(tmp_path, token="s3cret")
    body = {"log": REDIS_LOG.read_text(encoding="utf-8"), "run_id": "r"}
    with env.client() as c:
        assert c.get("/health").status_code == 200
        assert c.post("/triage", json=body).status_code == 401
        bad = {"Authorization": "Bearer nope"}
        assert c.post("/triage", json=body, headers=bad).status_code == 401
        good = {"Authorization": "Bearer s3cret"}
        assert c.post("/triage", json=body, headers=good).status_code == 200
        assert c.get("/incidents", headers=good).status_code == 200
        assert c.get("/triage/r").status_code == 401


async def test_build_service_without_mongo_or_embedder(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        mongo_url="memory",
        embedder_dir=tmp_path / "no-model",
        chroma_dir=tmp_path / "chroma",
    )
    svc = await build_service(settings)
    assert isinstance(svc.repo, InMemoryRepository)
    assert svc.retriever is None and svc.triage_service.retriever is None


def test_cli_serve_warns_on_public_bind(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("uvicorn.run", lambda *a, **kw: calls.append(kw))
    monkeypatch.delenv("LOGSAGE_API_TOKEN", raising=False)
    get_settings.cache_clear()
    try:
        res = CliRunner().invoke(cli.app, ["serve", "--host", "0.0.0.0", "--port", "9001"])
    finally:
        get_settings.cache_clear()
    assert res.exit_code == 0, res.output
    assert "LOGSAGE_API_TOKEN" in res.output
    assert calls == [{"factory": True, "host": "0.0.0.0", "port": 9001, "reload": False}]


def test_search(client: TestClient) -> None:
    res = client.get("/search", params={"q": "redis connection refused", "k": 3})
    assert res.status_code == 200
    hits = res.json()
    assert len(hits) == 3 and all(h["incident"]["incident_id"] for h in hits)
    bm25 = client.get("/search", params={"q": "NullPointerException", "k": 1, "mode": "bm25"})
    assert bm25.json()[0]["vector_rank"] is None


@pytest.mark.parametrize(
    "params", [{}, {"q": ""}, {"q": "x", "k": 0}, {"q": "x", "k": 21}, {"q": "x", "mode": "magic"}]
)
def test_search_validation(client: TestClient, params: dict[str, Any]) -> None:
    assert client.get("/search", params=params).status_code == 422


def test_search_without_knowledge_base(tmp_path: Path) -> None:
    with Env(tmp_path, retrieval=False).client() as c:
        assert c.get("/search", params={"q": "redis"}).status_code == 503
