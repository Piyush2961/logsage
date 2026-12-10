"""Phase 8: the evaluation harness (LLM mocked; labels here are test fixtures, not the eval set)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from anthropic.types import Message, MessageParam
from typer.testing import CliRunner

from logsage import cli
from logsage.config import Settings
from logsage.eval import run_eval as ev
from logsage.llm.client import LLMNotConfiguredError
from logsage.llm.triage import TriageService
from logsage.models import Category
from logsage.retrieval.hybrid import HybridRetriever
from logsage.retrieval.knowledge_base import incident_id_for, load_seed_incidents
from logsage.retrieval.vector_store import IncidentStore
from tests.unit.test_retrieval import FakeEmbedder
from tests.unit.test_triage import REDIS_LINE, REDIS_LOG, SAMPLES, _call

DISK_LOG = SAMPLES / "02_jenkins_disk_full_docker_build.log"
DISK_LINE = "ERROR: failed to solve: failed to copy files: copy file range failed"


class ScriptedLLM:
    """Answers by run id (found in the prompt), so results don't depend on call order."""

    model = "fake-model"

    def __init__(self, answers: dict[str, dict[str, Any]]) -> None:
        self.answers = answers
        self.prompts: list[str] = []

    async def complete(self, *, system: str, messages: list[MessageParam]) -> Message:
        prompt = str(messages[0]["content"])
        self.prompts.append(prompt)
        for run_id, payload in self.answers.items():
            if run_id in prompt:
                return _call(**payload)
        raise AssertionError("no scripted answer for this prompt")


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, llm_max_retries=0)


@pytest.fixture
def seeded(tmp_path: Path) -> HybridRetriever:
    r = HybridRetriever(IncidentStore(tmp_path / "chroma", "eval-kb", FakeEmbedder()))
    r.add(load_seed_incidents(SAMPLES))
    return r


def _line(path: Path, category: Category, **extra: Any) -> str:
    return json.dumps({"log_path": str(path), "true_category": category, **extra})


def _labeled(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "labeled.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --- labeled data ---------------------------------------------------------------------------------


def test_load_cases(tmp_path: Path) -> None:
    path = _labeled(
        tmp_path,
        "# comment",
        _line(REDIS_LOG, "infrastructure", true_root_cause="redis down"),
        "",
        _line(DISK_LOG, "infrastructure", exclude_incidents=["seed-99-x"]),
    )
    cases = ev.load_cases(path)
    assert [c.path for c in cases] == [REDIS_LOG, DISK_LOG]
    assert cases[0].excluded == {incident_id_for(str(REDIS_LOG))}
    assert cases[1].excluded == {incident_id_for(str(DISK_LOG)), "seed-99-x"}


@pytest.mark.parametrize(
    ("line", "message"),
    [
        (_line(REDIS_LOG, "nonsense"), ":2: "),  # type: ignore[arg-type]
        (json.dumps({"log_path": str(REDIS_LOG)}), "true_category"),
        (_line(REDIS_LOG, "infrastructure", extra_field=1), "extra_field"),
        (_line(SAMPLES / "missing.log", "infrastructure"), "no such log file"),
        ("{not json", ":2: "),
    ],
)
def test_load_cases_errors_name_the_line(tmp_path: Path, line: str, message: str) -> None:
    path = _labeled(tmp_path, _line(REDIS_LOG, "infrastructure"), line)
    with pytest.raises(ev.EvalDataError, match=message):
        ev.load_cases(path)


def test_empty_labeled_file(tmp_path: Path) -> None:
    with pytest.raises(ev.EvalDataError, match="no labeled cases"):
        ev.load_cases(_labeled(tmp_path, "# nothing yet"))


def test_check_setups() -> None:
    assert ev.check_setups(["llm", "hybrid", "llm"]) == ["llm", "hybrid"]
    with pytest.raises(ValueError, match="setups must be from"):
        ev.check_setups(["magic"])
    with pytest.raises(ValueError):
        ev.check_setups([])


# --- leave-one-out --------------------------------------------------------------------------------


async def test_triage_exclude_hides_incidents(settings: Settings, seeded: HybridRetriever) -> None:
    own = incident_id_for(REDIS_LOG.name)
    svc = TriageService(settings, llm=None, retriever=seeded)
    raw = REDIS_LOG.read_text(encoding="utf-8")
    ex = svc.extract(raw)
    assert own in [i.incident_id for i in svc.similar(ex)]
    hidden = svc.similar(ex, exclude={own})
    assert own not in [i.incident_id for i in hidden]
    assert len(hidden) == settings.top_k
    # the signature cache also skips an excluded incident
    assert (await svc.triage(raw, run_id="r")).cached
    with pytest.raises(Exception, match="no LLM client"):
        await svc.triage(raw, run_id="r", exclude={own})


# --- running --------------------------------------------------------------------------------------


async def test_run_eval_metrics(
    tmp_path: Path, settings: Settings, seeded: HybridRetriever
) -> None:
    cases = ev.load_cases(
        _labeled(
            tmp_path,
            _line(REDIS_LOG, "infrastructure"),
            _line(DISK_LOG, "infrastructure"),
        )
    )
    llm = ScriptedLLM(
        {
            REDIS_LOG.stem: {"evidence_lines": [REDIS_LINE, "this line is made up"]},
            DISK_LOG.stem: {"category": "test_bug", "evidence_lines": [DISK_LINE]},
        }
    )
    report = await ev.run_eval(
        cases, settings=settings, llm=llm, retriever=seeded, setups=["llm", "hybrid"]
    )
    assert report.cases == 2 and report.model == "fake-model"
    assert len(report.results) == 4 and not any(r.error for r in report.results)

    by_setup = {s.setup: s for s in report.summaries}
    for summary in by_setup.values():
        assert summary.accuracy == 0.5
        assert summary.confusion == {"infrastructure": {"infrastructure": 1, "test_bug": 1}}
        assert summary.grounding_rate == pytest.approx(2 / 3)  # 1 of 3 quoted lines made up
        assert summary.mean_input_tokens == 100 and summary.mean_output_tokens == 20
        assert summary.cost_per_triage_usd is None  # fake-model has no price

    # leave-one-out: no prompt contains the incident built from its own log
    for prompt in llm.prompts:
        for case in cases:
            if case.path.stem in prompt:
                assert not any(i in prompt for i in case.excluded)
    hybrid = [r for r in report.results if r.setup == "hybrid"]
    assert all(r.retrieved for r in hybrid)
    assert not any(r.retrieved for r in report.results if r.setup == "llm")


async def test_run_eval_cost_with_known_prices(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, llm_input_usd_per_mtok=3, llm_output_usd_per_mtok=15)
    cases = ev.load_cases(_labeled(tmp_path, _line(REDIS_LOG, "infrastructure")))
    report = await ev.run_eval(
        cases, settings=settings, llm=ScriptedLLM({REDIS_LOG.stem: {}}), retriever=None,
        setups=["llm"],
    )  # fmt: skip
    summary = report.summaries[0]
    assert summary.accuracy == 1 and summary.grounding_rate == 1
    assert summary.cost_per_triage_usd == pytest.approx((100 * 3 + 20 * 15) / 1e6)


async def test_failed_case_counts_as_wrong(tmp_path: Path, settings: Settings) -> None:
    cases = ev.load_cases(_labeled(tmp_path, _line(REDIS_LOG, "infrastructure")))
    llm = ScriptedLLM({REDIS_LOG.stem: {"category": "bogus"}})
    report = await ev.run_eval(cases, settings=settings, llm=llm, retriever=None, setups=["llm"])
    result, summary = report.results[0], report.summaries[0]
    assert result.error and "TriageError" in result.error
    assert summary.errors == 1 and summary.accuracy == 0
    assert summary.confusion == {"infrastructure": {"error": 1}}
    assert summary.grounding_rate is None and summary.cost_per_triage_usd is None


class _NoCredentials:
    model = "fake-model"

    async def complete(self, *, system: str, messages: list[MessageParam]) -> Message:
        raise LLMNotConfiguredError("no Anthropic credentials")


async def test_missing_credentials_stop_the_run(tmp_path: Path, settings: Settings) -> None:
    cases = ev.load_cases(_labeled(tmp_path, _line(REDIS_LOG, "infrastructure")))
    with pytest.raises(LLMNotConfiguredError):
        await ev.run_eval(
            cases, settings=settings, llm=_NoCredentials(), retriever=None, setups=["llm"]
        )


async def test_retrieval_setup_needs_a_knowledge_base(tmp_path: Path, settings: Settings) -> None:
    cases = ev.load_cases(_labeled(tmp_path, _line(REDIS_LOG, "infrastructure")))
    with pytest.raises(ValueError, match="logsage seed"):
        await ev.run_eval(cases, settings=settings, llm=ScriptedLLM({}), retriever=None)


# --- dry run, report ------------------------------------------------------------------------------


def test_dry_run(tmp_path: Path, settings: Settings, seeded: HybridRetriever) -> None:
    cases = ev.load_cases(_labeled(tmp_path, _line(REDIS_LOG, "infrastructure")))
    plan = ev.dry_run(cases, settings=settings, retriever=seeded)
    (c,) = plan
    own = incident_id_for(str(REDIS_LOG))
    assert c.excluded == [own]
    assert set(c.prompt_tokens) == {"llm", "vector", "hybrid"}
    assert c.retrieved["llm"] == [] and own not in c.retrieved["hybrid"]
    assert c.prompt_tokens["llm"] < c.prompt_tokens["hybrid"] <= settings.max_prompt_tokens
    assert ev.dry_run_cost(plan, settings) is not None  # default model has a known price
    assert ev.dry_run_cost(plan, Settings(_env_file=None, anthropic_model="other")) is None


def test_markdown_and_files(tmp_path: Path) -> None:
    results = [
        ev.CaseResult(
            setup="hybrid", log_path="a.log", true_category="infrastructure",
            predicted="infrastructure", evidence_total=2, evidence_grounded=2,
            input_tokens=1000, output_tokens=200, latency_s=2.0, cost_usd=0.004,
        ),
        ev.CaseResult(
            setup="hybrid", log_path="b.log", true_category="flaky_test", error="boom",
        ),
    ]  # fmt: skip
    summary = ev.summarize("hybrid", results)
    assert summary.accuracy == 0.5 and summary.errors == 1
    assert summary.total_cost_usd == pytest.approx(0.004)
    report = ev.EvalReport(
        model="m",
        created_at=datetime(2026, 12, 11, tzinfo=UTC),
        labeled_file="x",
        cases=2,
        summaries=[summary],
        results=results,
    )
    md = ev.render_markdown(report)
    assert "| hybrid | 50% | 100% |" in md
    assert "| true \\ predicted | infrastructure | error |" in md
    assert "| flaky_test | 0 | 1 |" in md
    latest_json, latest_md = ev.write_report(report, tmp_path / "out")
    assert latest_md.read_text() == md
    assert ev.EvalReport.model_validate_json(latest_json.read_text()) == report
    assert (tmp_path / "out" / "20261211T000000Z.json").exists()


def test_token_prices() -> None:
    assert Settings(_env_file=None, anthropic_model="claude-opus-5-5").token_prices() == (4, 20)
    custom = Settings(_env_file=None, anthropic_model="other", llm_input_usd_per_mtok=1)
    assert custom.token_prices() is None
    assert custom.token_prices("claude-haiku-5-5") == (1, 0.5)


# --- CLI ------------------------------------------------------------------------------------------


def test_cli_eval_dry_run_llm_only(tmp_path: Path) -> None:
    path = _labeled(tmp_path, _line(REDIS_LOG, "infrastructure"))
    res = CliRunner().invoke(cli.app, ["eval", str(path), "--setups", "llm", "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "1 cases x 1 setups = 1 triages" in res.output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["eval", "nope.jsonl"], "no labeled file"),
        (["eval", "LABELED", "--setups", "magic"], "setups must be from"),
    ],
)
def test_cli_eval_errors(tmp_path: Path, args: list[str], message: str) -> None:
    path = _labeled(tmp_path, _line(REDIS_LOG, "infrastructure"))
    args = [str(path) if a == "LABELED" else a for a in args]
    res = CliRunner().invoke(cli.app, args)
    assert res.exit_code == 1 and message in res.output
