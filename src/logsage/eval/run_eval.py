"""Evaluation harness: category accuracy, confusion matrix, evidence grounding, cost and latency.

Runs every labeled log through up to four setups (LLM alone, + vector, + BM25, + hybrid
retrieval) so the README can compare them on the same cases.

Two rules keep the numbers honest:
- the signature cache is off: a cache hit would return a stored answer, not a triage;
- leave-one-out: the seed incident built from the same log file (``seed-<file stem>``) and any
  ``exclude_incidents`` of the case are hidden from retrieval, otherwise the knowledge base would
  hand the model the answer to the very log it is grading.

Labeled file (JSON Lines, ``#`` comments allowed)::

    {"log_path": "data/sample_logs/04_jenkins_oom_killed_worker.log",
     "true_category": "infrastructure", "true_root_cause": "..."}

``log_path`` is absolute or relative to the working directory.
"""

from __future__ import annotations

import asyncio
import json
import statistics
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import anthropic
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from logsage.config import Settings
from logsage.llm.client import LLMClient, LLMNotConfiguredError, estimate_tokens
from logsage.llm.prompts import SYSTEM_PROMPT
from logsage.llm.triage import TriageError, TriageService
from logsage.models import CATEGORIES, Category
from logsage.retrieval.hybrid import HybridRetriever, Mode
from logsage.retrieval.knowledge_base import incident_id_for

# Setup name -> retrieval mode (None = the LLM alone).
SETUPS: dict[str, Mode | None] = {
    "llm": None,
    "vector": "vector",
    "bm25": "bm25",
    "hybrid": "hybrid",
}
DEFAULT_SETUPS = ("llm", "vector", "hybrid")
ERROR = "error"  # confusion-matrix column for cases that produced no report
# Dry-run cost assumption: output tokens per triage (a report is usually a few hundred).
ASSUMED_OUTPUT_TOKENS = 1_000


class EvalDataError(ValueError):
    """The labeled file is malformed or points at missing logs."""


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    log_path: str = Field(min_length=1)
    true_category: Category
    true_root_cause: str = ""
    exclude_incidents: list[str] = Field(default_factory=list)

    @property
    def path(self) -> Path:
        return Path(self.log_path)

    @property
    def excluded(self) -> set[str]:
        return {incident_id_for(self.log_path), *self.exclude_incidents}


class CaseResult(BaseModel):
    setup: str
    log_path: str
    true_category: Category
    predicted: Category | None = None
    confidence: float | None = None
    needs_human: bool | None = None
    evidence_total: int = 0
    evidence_grounded: int = 0
    attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float | None = None
    retrieved: list[str] = Field(default_factory=list)
    error: str | None = None

    @property
    def correct(self) -> bool:
        return self.predicted == self.true_category


class SetupSummary(BaseModel):
    setup: str
    cases: int
    errors: int
    accuracy: float  # errors count as wrong
    grounding_rate: float | None  # grounded / quoted evidence lines, pooled over cases
    needs_human_rate: float
    mean_latency_s: float
    mean_input_tokens: float
    mean_output_tokens: float
    cost_per_triage_usd: float | None
    total_cost_usd: float | None
    confusion: dict[str, dict[str, int]]  # true category -> predicted (or "error") -> count


class EvalReport(BaseModel):
    model: str
    created_at: datetime
    labeled_file: str
    cases: int
    summaries: list[SetupSummary]
    results: list[CaseResult]


class DryRunCase(BaseModel):
    log_path: str
    signature: str
    excluded: list[str]
    prompt_tokens: dict[str, int]  # setup -> estimated input tokens
    retrieved: dict[str, list[str]]  # setup -> incident ids that would be shown


# --- labeled data ---------------------------------------------------------------------------------


def load_cases(path: Path) -> list[EvalCase]:
    """Parse the labeled JSONL file; every error names the line."""
    cases: list[EvalCase] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        try:
            case = EvalCase.model_validate_json(text)
        except ValidationError as exc:
            raise EvalDataError(f"{path}:{lineno}: {exc}") from exc
        if not case.path.is_file():
            raise EvalDataError(f"{path}:{lineno}: no such log file: {case.log_path}")
        cases.append(case)
    if not cases:
        raise EvalDataError(f"{path}: no labeled cases")
    return cases


def check_setups(names: Sequence[str]) -> list[str]:
    unknown = [n for n in names if n not in SETUPS]
    if unknown or not names:
        raise ValueError(f"setups must be from {', '.join(SETUPS)}; got {', '.join(names)}")
    return list(dict.fromkeys(names))


# --- running --------------------------------------------------------------------------------------


def _cost(settings: Settings, model: str | None, tokens_in: int, tokens_out: int) -> float | None:
    prices = settings.token_prices(model)
    if prices is None:
        return None
    return (tokens_in * prices[0] + tokens_out * prices[1]) / 1_000_000


async def run_case(
    service: TriageService, case: EvalCase, setup: str, settings: Settings
) -> CaseResult:
    result = CaseResult(setup=setup, log_path=case.log_path, true_category=case.true_category)
    raw = case.path.read_text(encoding="utf-8", errors="replace")
    try:
        outcome = await service.triage(
            raw, run_id=case.path.stem, use_cache=False, exclude=case.excluded
        )
    except (LLMNotConfiguredError, anthropic.AuthenticationError):
        raise  # every other case would fail the same way: stop the run
    except (TriageError, anthropic.AnthropicError) as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        return result
    report = outcome.report
    kept, dropped = len(report.evidence_lines), len(outcome.dropped_evidence)
    return result.model_copy(
        update={
            "predicted": report.category,
            "confidence": report.confidence,
            "needs_human": report.needs_human,
            "evidence_total": kept + dropped,
            "evidence_grounded": kept,
            "attempts": outcome.attempts,
            "input_tokens": outcome.input_tokens,
            "output_tokens": outcome.output_tokens,
            "latency_s": outcome.latency_s,
            "cost_usd": _cost(settings, outcome.model, outcome.input_tokens, outcome.output_tokens),
            "retrieved": outcome.retrieved,
        }
    )


def _service(
    settings: Settings, llm: LLMClient | None, retriever: HybridRetriever | None, setup: str
) -> TriageService:
    mode = SETUPS[setup]
    if mode is not None and retriever is None:
        raise ValueError(f"setup {setup!r} needs the knowledge base (run `logsage seed`)")
    return TriageService(settings, llm=llm, retriever=retriever if mode else None, mode=mode)


async def run_eval(
    cases: Sequence[EvalCase],
    *,
    settings: Settings,
    llm: LLMClient,
    retriever: HybridRetriever | None,
    setups: Sequence[str] = DEFAULT_SETUPS,
    concurrency: int = 4,
    labeled_file: str = "",
) -> EvalReport:
    setups = check_setups(setups)
    services = {s: _service(settings, llm, retriever, s) for s in setups}
    gate = asyncio.Semaphore(max(1, concurrency))

    async def one(case: EvalCase, setup: str) -> CaseResult:
        async with gate:
            return await run_case(services[setup], case, setup, settings)

    results = await asyncio.gather(*(one(c, s) for s in setups for c in cases))
    return EvalReport(
        model=llm.model,
        created_at=datetime.now(UTC),
        labeled_file=labeled_file,
        cases=len(cases),
        summaries=[summarize(s, [r for r in results if r.setup == s]) for s in setups],
        results=list(results),
    )


def dry_run(
    cases: Sequence[EvalCase],
    *,
    settings: Settings,
    retriever: HybridRetriever | None,
    setups: Sequence[str] = DEFAULT_SETUPS,
) -> list[DryRunCase]:
    """Build every prompt without calling the LLM: checks the data and sizes the run."""
    setups = check_setups(setups)
    services = {s: _service(settings, None, retriever, s) for s in setups}
    out: list[DryRunCase] = []
    for case in cases:
        raw = case.path.read_text(encoding="utf-8", errors="replace")
        tokens: dict[str, int] = {}
        retrieved: dict[str, list[str]] = {}
        signature = ""
        for setup, svc in services.items():
            ex = svc.extract(raw)
            assert ex.primary is not None
            signature = ex.primary.signature
            prompt, shown = svc.build_prompt(
                ex,
                svc.similar(ex, exclude=case.excluded),
                run_id=case.path.stem,
                source="file",
                metadata={},
            )
            tokens[setup] = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(prompt)
            retrieved[setup] = [i.incident_id for i in shown]
        out.append(
            DryRunCase(
                log_path=case.log_path,
                signature=signature,
                excluded=sorted(case.excluded),
                prompt_tokens=tokens,
                retrieved=retrieved,
            )
        )
    return out


def dry_run_cost(plan: Sequence[DryRunCase], settings: Settings) -> float | None:
    """Rough cost of the real run: estimated input + ASSUMED_OUTPUT_TOKENS per triage."""
    prices = settings.token_prices()
    if prices is None:
        return None
    total_in = sum(sum(c.prompt_tokens.values()) for c in plan)
    calls = sum(len(c.prompt_tokens) for c in plan)
    return (total_in * prices[0] + calls * ASSUMED_OUTPUT_TOKENS * prices[1]) / 1_000_000


# --- metrics --------------------------------------------------------------------------------------


def summarize(setup: str, results: Sequence[CaseResult]) -> SetupSummary:
    n = len(results)
    ok = [r for r in results if r.error is None]
    quoted = sum(r.evidence_total for r in ok)
    costs = [r.cost_usd for r in ok]
    known_cost = bool(ok) and all(c is not None for c in costs)
    total_cost = sum(c for c in costs if c is not None) if known_cost else None
    confusion: dict[str, dict[str, int]] = {}
    pairs = Counter((r.true_category, r.predicted or ERROR) for r in results)
    for (true, predicted), count in sorted(pairs.items()):
        confusion.setdefault(true, {})[predicted] = count

    def mean(values: list[float]) -> float:
        return statistics.fmean(values) if values else 0.0

    return SetupSummary(
        setup=setup,
        cases=n,
        errors=n - len(ok),
        accuracy=sum(r.correct for r in results) / n if n else 0.0,
        grounding_rate=sum(r.evidence_grounded for r in ok) / quoted if quoted else None,
        needs_human_rate=sum(bool(r.needs_human) for r in ok) / len(ok) if ok else 0.0,
        mean_latency_s=mean([r.latency_s for r in ok]),
        mean_input_tokens=mean([float(r.input_tokens) for r in ok]),
        mean_output_tokens=mean([float(r.output_tokens) for r in ok]),
        cost_per_triage_usd=total_cost / len(ok) if total_cost is not None else None,
        total_cost_usd=total_cost,
        confusion=confusion,
    )


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _usd(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def render_markdown(report: EvalReport) -> str:
    lines = [
        f"Model `{report.model}`, {report.cases} labeled logs, "
        f"{report.created_at:%Y-%m-%d}. Cache off, leave-one-out retrieval.",
        "",
        "| Setup | Accuracy | Evidence grounding | Needs human | Mean latency "
        "| Mean tokens in / out | Cost per triage | Errors |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in report.summaries:
        lines.append(
            f"| {s.setup} | {_pct(s.accuracy)} | {_pct(s.grounding_rate)} "
            f"| {_pct(s.needs_human_rate)} | {s.mean_latency_s:.1f}s "
            f"| {s.mean_input_tokens:,.0f} / {s.mean_output_tokens:,.0f} "
            f"| {_usd(s.cost_per_triage_usd)} | {s.errors} |"
        )
    for s in report.summaries:
        cols = [c for c in (*CATEGORIES, ERROR) if any(c in row for row in s.confusion.values())]
        lines += [
            "",
            f"Confusion matrix, `{s.setup}` (rows: true, columns: predicted)",
            "",
            "| true \\ predicted | " + " | ".join(cols) + " |",
            "|---|" + "---|" * len(cols),
        ]
        for true in (c for c in CATEGORIES if c in s.confusion):
            row = s.confusion[true]
            lines.append(f"| {true} | " + " | ".join(str(row.get(c, 0)) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def write_report(report: EvalReport, out_dir: Path) -> tuple[Path, Path]:
    """Write ``<stamp>.json`` and ``<stamp>.md`` plus ``latest.*`` copies; returns the latest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = report.created_at.strftime("%Y%m%dT%H%M%SZ")
    payload = json.dumps(report.model_dump(mode="json"), indent=2) + "\n"
    markdown = render_markdown(report)
    for name in (stamp, "latest"):
        (out_dir / f"{name}.json").write_text(payload, encoding="utf-8")
        (out_dir / f"{name}.md").write_text(markdown, encoding="utf-8")
    return out_dir / "latest.json", out_dir / "latest.md"
