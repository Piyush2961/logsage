"""LogSage dashboard: recent failures, run details + feedback, ad-hoc triage, knowledge base.

Run with ``logsage dashboard`` (or ``streamlit run src/logsage/dashboard/app.py``). Talks to the
REST API at ``LOGSAGE_DASHBOARD_API_URL`` (default http://127.0.0.1:8000), sending
``LOGSAGE_API_TOKEN`` as a bearer token when it is set.
"""

from __future__ import annotations

import os

import streamlit as st

from logsage.dashboard.client import (
    ApiError,
    DashboardClient,
    category_counts,
    incident_rows,
    kpis,
    triage_rows,
)
from logsage.models import CATEGORIES, Feedback, TriageRecord, TriageRequest

DEFAULT_API = "http://127.0.0.1:8000"
SOURCES = ["file", "jenkins", "github", "orchestrix"]


@st.cache_resource
def _client(url: str, token: str) -> DashboardClient:
    return DashboardClient(url, token or None)


def _show_record(record: TriageRecord) -> None:
    report, outcome = record.outcome.report, record.outcome
    cols = st.columns(4)
    cols[0].metric("category", report.category)
    cols[1].metric("confidence", f"{report.confidence:.2f}")
    cols[2].metric("needs human", "yes" if report.needs_human else "no")
    cols[3].metric("source", "cache" if outcome.cached else (outcome.model or "Claude"))
    st.markdown(f"**Summary.** {report.summary}")
    st.markdown(f"**Probable root cause.** {report.probable_root_cause}")
    st.markdown(f"**Suggested fix.** {report.suggested_fix}")
    if report.evidence_lines:
        st.markdown("**Evidence** (quoted from the log)")
        st.code("\n".join(report.evidence_lines), language="text")
    if report.similar_incidents:
        st.markdown(
            "**Similar incidents:** " + ", ".join(f"`{i}`" for i in report.similar_incidents)
        )
    if outcome.dropped_evidence:
        st.warning(f"{len(outcome.dropped_evidence)} evidence line(s) not found in the log")
    st.caption(
        f"signature `{outcome.signature}` · {outcome.attempts} attempt(s) · "
        f"{outcome.input_tokens:,} in / {outcome.output_tokens:,} out tokens · "
        f"{outcome.latency_s:.2f}s"
    )


def _feedback_form(api: DashboardClient, record: TriageRecord) -> None:
    report = record.outcome.report
    with st.form(f"feedback-{record.run_id}"):
        st.markdown("**Correct this triage.** A confirmed fix becomes a knowledge-base incident.")
        category = st.selectbox("Correct category", CATEGORIES, CATEGORIES.index(report.category))
        fix = st.text_area("Actual fix (optional)")
        cause = st.text_input("Root cause (optional; defaults to the report's)")
        if st.form_submit_button("Save feedback"):
            try:
                res = api.feedback(
                    Feedback(
                        run_id=record.run_id,
                        correct_category=category,  # one of CATEGORIES; pydantic validates
                        actual_fix=fix.strip() or None,
                        root_cause=cause.strip() or None,
                    )
                )
            except ApiError as exc:
                st.error(str(exc))
            else:
                done = f"; added incident `{res.incident_id}`" if res.incident_id else ""
                st.success(f"Feedback saved{done}.")


def _recent_tab(api: DashboardClient) -> None:
    left, right = st.columns([1, 1])
    since = left.selectbox("Window", [1, 24, 24 * 7, 24 * 30], 1, format_func=_window)
    limit = right.number_input("Max runs", 10, 500, 100, step=10)
    try:
        records = api.recent(since_hours=since, limit=int(limit))
    except ApiError as exc:
        st.error(str(exc))
        return
    for col, (label, value) in zip(st.columns(4), kpis(records).items(), strict=True):
        col.metric(label, value)
    if not records:
        st.info("No triaged runs in this window. Triage a log in the next tab.")
        return
    counts = category_counts(records)
    st.bar_chart(
        {"category": list(counts), "runs": list(counts.values())},
        x="category",
        y="runs",
        horizontal=True,
        height=220,
    )
    event = st.dataframe(
        triage_rows(records),
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="recent",
    )
    picked = event.selection.rows if hasattr(event, "selection") else []
    if not picked:
        st.caption("Select a row to see the full report and give feedback.")
        return
    record = records[picked[0]]
    st.subheader(record.run_id)
    if record.metadata:
        st.caption(" · ".join(f"{k}: {v}" for k, v in record.metadata.items()))
    _show_record(record)
    _feedback_form(api, record)


def _window(hours: int) -> str:
    return {1: "last hour", 24: "last 24 hours", 168: "last 7 days", 720: "last 30 days"}[hours]


def _triage_tab(api: DashboardClient) -> None:
    upload = st.file_uploader("Log file", type=None)
    pasted = st.text_area("…or paste a log", height=200)
    cols = st.columns(3)
    run_id = cols[0].text_input("Run id", value=upload.name if upload else "")
    source = cols[1].selectbox("Source", SOURCES)
    use_cache = cols[2].checkbox("Use the signature cache", value=True)
    if not st.button("Triage", type="primary"):
        return
    text = upload.getvalue().decode("utf-8", errors="replace") if upload else pasted
    if not text.strip() or not run_id.strip():
        st.error("Give a log and a run id.")
        return
    with st.spinner("Triaging…"):
        try:
            record = api.triage(
                TriageRequest(
                    log=text,
                    run_id=run_id.strip(),
                    source=source,  # one of SOURCES; pydantic validates
                    use_cache=use_cache,
                )
            )
        except ApiError as exc:
            st.error(str(exc))
            return
    _show_record(record)


def _knowledge_tab(api: DashboardClient) -> None:
    query = st.text_input("Search similar failures", placeholder="redis connection refused")
    cols = st.columns(2)
    mode = cols[0].selectbox("Mode", ["hybrid", "vector", "bm25"])
    category = cols[1].selectbox("Category filter (list)", ["all", *CATEGORIES])
    try:
        if query.strip():
            hits = api.search(query, k=10, mode=mode)
            st.dataframe(
                [
                    {
                        "score": round(h.score, 4),
                        "vector rank": h.vector_rank,
                        "bm25 rank": h.bm25_rank,
                        **incident_rows([h.incident])[0],
                    }
                    for h in hits
                ],
                hide_index=True,
            )
        else:
            found = api.incidents(None if category == "all" else category)
            st.caption(f"{len(found)} incidents")
            st.dataframe(incident_rows(found), hide_index=True)
    except ApiError as exc:
        st.error(str(exc))


def main() -> None:
    st.set_page_config(page_title="LogSage", page_icon="🩺", layout="wide")
    with st.sidebar:
        st.title("LogSage")
        st.caption("CI-failure triage")
        url = st.text_input("API URL", os.environ.get("LOGSAGE_DASHBOARD_API_URL", DEFAULT_API))
        token = os.environ.get("LOGSAGE_API_TOKEN", "")
        api = _client(url, token)
        try:
            health = api.health()
        except ApiError as exc:
            st.error(str(exc))
            st.stop()
        st.success(f"API {health.version} · storage {health.storage}")
        kb = "not available" if health.incidents is None else f"{health.incidents} incidents"
        st.caption(f"knowledge base: {kb}")

    recent, triage, knowledge = st.tabs(["Recent failures", "Triage a log", "Knowledge base"])
    with recent:
        _recent_tab(api)
    with triage:
        _triage_tab(api)
    with knowledge:
        _knowledge_tab(api)


main()
