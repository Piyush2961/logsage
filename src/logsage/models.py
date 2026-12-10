"""Core data models shared by ingestion, retrieval, the LLM layer, storage and the APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

Category = Literal["infrastructure", "flaky_test", "test_bug", "product_regression", "unknown"]
CATEGORIES: tuple[str, ...] = get_args(Category)

Source = Literal["jenkins", "github", "orchestrix", "file"]


class LogChunk(BaseModel):
    """A cleaned error block extracted from a CI log."""

    model_config = ConfigDict(frozen=True)

    source: Source
    run_id: str
    text: str = Field(min_length=1)
    signature: str = Field(min_length=1)  # e.g. "ConnectionRefusedError: redis:<NUM>"


class Incident(BaseModel):
    """A known past failure and its fix: what the knowledge base stores."""

    incident_id: str
    signature: str
    excerpt: str
    category: Category
    root_cause: str
    fix: str
    resolved_at: datetime | None = None

    @property
    def is_resolved(self) -> bool:
        return self.resolved_at is not None


class TriageReport(BaseModel):
    """Structured triage result. Its JSON schema is also the LLM tool's input schema."""

    run_id: str
    category: Category
    confidence: float = Field(
        ge=0, le=1, description="Probability from 0 to 1 that the category is right"
    )
    summary: str = Field(description="1-2 sentences, plain English")
    probable_root_cause: str
    suggested_fix: str
    evidence_lines: list[str] = Field(
        default_factory=list, description="Lines quoted verbatim from the log"
    )
    similar_incidents: list[str] = Field(
        default_factory=list, description="incident_ids that informed this triage"
    )
    needs_human: bool


class TriageOutcome(BaseModel):
    """A report plus how it was produced (for the CLI, the API and the eval)."""

    report: TriageReport
    cached: bool = False
    model: str | None = None
    attempts: int = 0
    signature: str
    excerpt: str = ""  # primary error block, kept so feedback can turn it into an Incident
    retrieved: list[str] = Field(default_factory=list)
    dropped_evidence: list[str] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


class Feedback(BaseModel):
    """A human correction to a triage report; a confirmed fix becomes a new Incident."""

    run_id: str = Field(min_length=1)
    correct_category: Category
    actual_fix: str | None = Field(default=None, min_length=1)
    root_cause: str | None = Field(default=None, min_length=1)


# --- storage records and API payloads ---------------------------------------------------------

MAX_LOG_CHARS = 5_000_000


class TriageRequest(BaseModel):
    """``POST /triage`` body: the raw log text plus run identity."""

    log: str = Field(min_length=1, max_length=MAX_LOG_CHARS)
    run_id: str = Field(min_length=1, max_length=200)
    source: Source = "file"
    metadata: dict[str, str] = Field(default_factory=dict)
    use_cache: bool = True


class TriageRecord(BaseModel):
    """One stored triage of one run (a run may be triaged more than once)."""

    run_id: str
    source: Source
    metadata: dict[str, str] = Field(default_factory=dict)
    outcome: TriageOutcome
    created_at: datetime


class FeedbackRecord(BaseModel):
    """Stored feedback, with the incident it created (if any)."""

    feedback: Feedback
    incident_id: str | None = None
    created_at: datetime


class FeedbackResponse(BaseModel):
    run_id: str
    stored: bool = True
    incident_id: str | None = None


# --- MCP tool results ---------------------------------------------------------------------------


class SimilarFailure(BaseModel):
    incident: Incident
    score: float
    vector_rank: int | None = None
    bm25_rank: int | None = None


class ErrorBlockView(BaseModel):
    kind: str
    signature: str
    text: str


class LogExcerpt(BaseModel):
    """A log reduced to its error blocks."""

    primary_signature: str
    raw_lines: int
    clean_lines: int
    blocks: list[ErrorBlockView]


class RecentFailure(BaseModel):
    run_id: str
    source: Source
    category: Category
    confidence: float
    needs_human: bool
    summary: str
    created_at: datetime
