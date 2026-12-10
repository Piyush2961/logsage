"""Typed REST client and table helpers for the dashboard (no Streamlit here, so it's testable).

The dashboard only talks to the REST API: it holds no Claude key and no database connection,
so it can run anywhere the API is reachable.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import httpx
from pydantic import BaseModel, TypeAdapter

from logsage.models import (
    CATEGORIES,
    Feedback,
    FeedbackResponse,
    Incident,
    SimilarFailure,
    TriageRecord,
    TriageRequest,
)

TIMEOUT_S = 180.0  # an uncached triage waits for Claude


class ApiError(RuntimeError):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HTTP {status}: {detail}" if status else detail)
        self.status = status
        self.detail = detail


class Health(BaseModel):
    status: str
    version: str
    storage: str
    incidents: int | None


_records = TypeAdapter(list[TriageRecord])
_incidents = TypeAdapter(list[Incident])
_hits = TypeAdapter(list[SimilarFailure])


class DashboardClient:
    def __init__(
        self, base_url: str, token: str | None = None, *, client: httpx.Client | None = None
    ) -> None:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.http = client or httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=TIMEOUT_S
        )

    def _request(self, method: str, path: str, **kw: Any) -> Any:
        try:
            resp = self.http.request(method, path, **kw)
        except httpx.HTTPError as exc:
            raise ApiError(0, f"cannot reach the LogSage API: {exc}") from exc
        if resp.is_error:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            raise ApiError(resp.status_code, str(detail))
        return resp.json()

    def health(self) -> Health:
        return Health.model_validate(self._request("GET", "/health"))

    def recent(self, *, since_hours: float = 24, limit: int = 100) -> list[TriageRecord]:
        params = {"since_hours": since_hours, "limit": limit}
        return _records.validate_python(self._request("GET", "/triage", params=params))

    def triage(self, request: TriageRequest) -> TriageRecord:
        body = request.model_dump(mode="json")
        return TriageRecord.model_validate(self._request("POST", "/triage", json=body))

    def feedback(self, feedback: Feedback) -> FeedbackResponse:
        body = feedback.model_dump(mode="json", exclude_none=True)
        return FeedbackResponse.model_validate(self._request("POST", "/feedback", json=body))

    def incidents(self, category: str | None = None) -> list[Incident]:
        params: dict[str, Any] = {"limit": 1000}
        if category:
            params["category"] = category
        return _incidents.validate_python(self._request("GET", "/incidents", params=params))

    def search(self, query: str, *, k: int = 5, mode: str = "hybrid") -> list[SimilarFailure]:
        params = {"q": query, "k": k, "mode": mode}
        return _hits.validate_python(self._request("GET", "/search", params=params))


# --- table helpers --------------------------------------------------------------------------------


def triage_rows(records: Sequence[TriageRecord]) -> list[dict[str, Any]]:
    rows = []
    for r in records:
        report = r.outcome.report
        rows.append(
            {
                "time": r.created_at.strftime("%Y-%m-%d %H:%M"),
                "run": r.run_id,
                "source": r.source,
                "category": report.category,
                "confidence": round(report.confidence, 2),
                "needs human": report.needs_human,
                "cached": r.outcome.cached,
                "summary": report.summary,
            }
        )
    return rows


def category_counts(records: Sequence[TriageRecord]) -> dict[str, int]:
    """Runs per category, every category listed (zeros included) in a fixed order."""
    counts: Counter[str] = Counter(r.outcome.report.category for r in records)
    return {c: counts.get(c, 0) for c in CATEGORIES}


def kpis(records: Sequence[TriageRecord]) -> dict[str, str]:
    n = len(records)
    if not n:
        return {"runs": "0", "needs human": "-", "cache hits": "-", "mean confidence": "-"}
    human = sum(r.outcome.report.needs_human for r in records)
    cached = sum(r.outcome.cached for r in records)
    confidence = sum(r.outcome.report.confidence for r in records) / n
    return {
        "runs": str(n),
        "needs human": f"{human / n:.0%}",
        "cache hits": f"{cached / n:.0%}",
        "mean confidence": f"{confidence:.2f}",
    }


def incident_rows(incidents: Sequence[Incident]) -> list[dict[str, Any]]:
    return [
        {
            "incident": i.incident_id,
            "category": i.category,
            "signature": i.signature,
            "root cause": i.root_cause,
            "fix": i.fix,
            "resolved": i.resolved_at.strftime("%Y-%m-%d") if i.resolved_at else "",
        }
        for i in incidents
    ]
