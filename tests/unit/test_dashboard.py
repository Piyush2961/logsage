"""Phase 10: the dashboard's API client against the real app, and the Streamlit UI (headless)."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import httpx
import pytest
import uvicorn
from streamlit.testing.v1 import AppTest

from logsage.api import create_app
from logsage.dashboard import client as dash
from logsage.dashboard.client import ApiError, DashboardClient
from logsage.models import Feedback, TriageRequest
from tests.unit.test_api import KAFKA_LINE, KAFKA_LOG, Env
from tests.unit.test_triage import REDIS_LOG, _call

APP = Path(dash.__file__).parent / "app.py"


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


@pytest.fixture
def api(env: Env) -> Iterator[DashboardClient]:
    with env.client() as test_client:
        yield DashboardClient("http://testserver", client=cast(httpx.Client, test_client))


def _redis(run_id: str) -> TriageRequest:
    return TriageRequest(log=REDIS_LOG.read_text(), run_id=run_id, source="jenkins")


def test_client_round_trip(api: DashboardClient, env: Env) -> None:
    health = api.health()
    assert health.status == "ok" and health.incidents == 32

    record = api.triage(_redis("r1"))
    assert record.outcome.cached and record.outcome.report.category == "infrastructure"
    env.clock.advance(minutes=1)
    env.llm.replies.append(_call(category="flaky_test", evidence_lines=[KAFKA_LINE]))
    api.triage(TriageRequest(log=KAFKA_LOG, run_id="r2", source="github"))

    recent = api.recent()
    assert [r.run_id for r in recent] == ["r2", "r1"]
    assert dash.category_counts(recent) == {
        "infrastructure": 1, "flaky_test": 1, "test_bug": 0, "product_regression": 0, "unknown": 0,
    }  # fmt: skip
    assert dash.kpis(recent)["cache hits"] == "50%"
    rows = dash.triage_rows(recent)
    assert rows[0]["run"] == "r2" and rows[1]["cached"] is True

    res = api.feedback(Feedback(run_id="r2", correct_category="infrastructure", actual_fix="x"))
    assert res.incident_id
    assert len(api.incidents()) == 33
    assert {i.category for i in api.incidents("infrastructure")} == {"infrastructure"}
    hits = api.search("redis connection refused", k=2)
    assert len(hits) == 2
    assert dash.incident_rows([hits[0].incident])[0]["incident"] == hits[0].incident.incident_id


def test_client_errors(api: DashboardClient) -> None:
    with pytest.raises(ApiError) as err:
        api.feedback(Feedback(run_id="ghost", correct_category="unknown"))
    assert err.value.status == 404 and "ghost" in err.value.detail

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    offline = DashboardClient("http://x", client=httpx.Client(transport=httpx.MockTransport(boom)))
    with pytest.raises(ApiError, match="cannot reach"):
        offline.health()


def test_client_sends_token() -> None:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"status": "ok", "version": "x", "storage": "ok",
                                         "incidents": None})  # fmt: skip

    c = DashboardClient("http://api", "s3cret")
    c.http._transport = httpx.MockTransport(handle)
    assert c.health().incidents is None
    assert seen[0].headers["Authorization"] == "Bearer s3cret"
    assert dash.kpis([])["runs"] == "0"


# --- the Streamlit app, against a real server -----------------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


@pytest.fixture
def server(env: Env) -> Iterator[str]:
    port = _free_port()
    config = uvicorn.Config(
        create_app(env.service, env.settings), host="127.0.0.1", port=port, log_level="warning"
    )
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not srv.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert srv.started
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    thread.join(5)


def _app(url: str, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setenv("LOGSAGE_DASHBOARD_API_URL", url)
    monkeypatch.delenv("LOGSAGE_API_TOKEN", raising=False)
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def test_app_renders_and_triages(server: str, env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    DashboardClient(server).triage(_redis("seen-run"))
    at = _app(server, monkeypatch)
    assert any("storage ok" in s.value for s in at.sidebar.success)
    assert [t.label for t in at.tabs] == ["Recent failures", "Triage a log", "Knowledge base"]
    assert {m.label: m.value for m in at.metric}["runs"] == "1"

    # triage a pasted log from the second tab
    at.text_area[0].input(REDIS_LOG.read_text()).run()
    run_inputs = [t for t in at.text_input if t.label == "Run id"]
    run_inputs[0].input("from-ui").run()
    next(b for b in at.button if b.label == "Triage").click().run()
    assert not at.exception, at.exception
    assert any(m.label == "category" and m.value == "infrastructure" for m in at.metric)
    assert env.repo.triages[-1].run_id == "from-ui"

    # knowledge base search
    search = next(t for t in at.text_input if t.label == "Search similar failures")
    search.input("redis connection refused").run()
    assert not at.exception, at.exception
    assert len(at.dataframe) >= 2


def test_app_reports_unreachable_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOGSAGE_DASHBOARD_API_URL", f"http://127.0.0.1:{_free_port()}")
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.run()
    assert any("cannot reach" in e.value for e in at.sidebar.error)
