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


class Feedback(BaseModel):
    """A human correction to a triage report; a confirmed fix becomes a new Incident."""

    run_id: str
    correct_category: Category
    actual_fix: str | None = None
    root_cause: str | None = None
