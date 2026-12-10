"""Phase 4: BM25, RRF, the Chroma incident store, hybrid search and seeding (no model needed)."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from logsage import cli
from logsage.config import get_settings
from logsage.embeddings.onnx_embedder import Vectors, l2_normalize
from logsage.models import Incident
from logsage.retrieval.bm25 import BM25Index, tokenize
from logsage.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from logsage.retrieval.knowledge_base import (
    EXCERPT_MAX_LINES,
    incident_id_for,
    load_seed_incidents,
)
from logsage.retrieval.vector_store import IncidentStore, index_text

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "data" / "sample_logs"

# A toy "semantic" space: synonyms share a dimension, other words hash into the rest.
_CONCEPTS = {
    "database": "db",
    "mongo": "db",
    "postgres": "db",
    "connect": "conn",
    "connection": "conn",
    "refused": "conn",
    "unreachable": "conn",
}


class FakeEmbedder:
    """Deterministic bag-of-concepts embedder, so store and retriever tests skip ONNX."""

    dim = 64

    def embed(self, texts: Sequence[str]) -> Vectors:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokenize(text):
                key = _CONCEPTS.get(tok, tok)
                out[row, int(hashlib.md5(key.encode()).hexdigest(), 16) % self.dim] += 1.0
            if not out[row].any():
                out[row, 0] = 1.0
        return l2_normalize(out)


def _incident(iid: str, signature: str, root_cause: str = "rc", **kw: object) -> Incident:
    data: dict[str, object] = {
        "incident_id": iid,
        "signature": signature,
        "excerpt": signature,
        "category": "infrastructure",
        "root_cause": root_cause,
        "fix": f"fix for {iid}",
        "resolved_at": datetime(2026, 1, 1, tzinfo=UTC),
    }
    data.update(kw)
    return Incident.model_validate(data)


INCIDENTS = [
    _incident(
        "redis", "redis ConnectionError: Error 111 connecting to redis:6379. Connection refused."
    ),
    _incident("mongo", "pymongo ServerSelectionTimeoutError mongo:27017 Connection refused"),
    _incident("oom", "Killed worker exit code 137 OOMKilled", category="flaky_test"),
    _incident("npe", "java.lang.NullPointerException at Config.getTimeouts", resolved_at=None),
]


@pytest.fixture
def store(tmp_path: Path) -> IncidentStore:
    return IncidentStore(tmp_path / "chroma", "test-incidents", FakeEmbedder())


@pytest.fixture
def retriever(store: IncidentStore) -> HybridRetriever:
    r = HybridRetriever(store, candidates=10)
    r.add(INCIDENTS)
    return r


# --- tokenizer / BM25 -------------------------------------------------------------------


def test_tokenize_splits_identifiers_and_keeps_numbers() -> None:
    toks = tokenize("ConnectionRefusedError: redis:6379 in the worker_pool")
    assert {"connectionrefusederror", "connection", "refused", "error"} <= set(toks)
    assert {"redis", "6379", "worker_pool", "worker", "pool"} <= set(toks)
    assert "the" not in toks and "in" not in toks


def test_tokenize_acronyms() -> None:
    assert {"oomkilled", "oom", "killed"} <= set(tokenize("OOMKilled"))


def test_bm25_ranks_exact_tokens_and_skips_non_matches() -> None:
    idx = BM25Index(["a", "b", "c"], ["redis 6379 refused", "mongo 27017 refused", "disk full"])
    hits = idx.search("redis refused", 5)
    assert [i for i, _ in hits] == ["a", "b"]
    assert hits[0][1] > hits[1][1] > 0
    assert idx.search("nothing matches", 5) == []
    assert idx.search("refused", 1)[0][0] in {"a", "b"}


def test_bm25_empty_corpus_and_bad_args() -> None:
    assert BM25Index([], []).search("redis", 3) == []
    with pytest.raises(ValueError):
        BM25Index(["a"], [])
    with pytest.raises(ValueError):
        BM25Index(["a"], ["x"]).search("x", 0)


# --- RRF ----------------------------------------------------------------------------------


def test_rrf_scores_follow_formula() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)


def test_rrf_prefers_agreement_and_is_deterministic() -> None:
    fused = reciprocal_rank_fusion([["x", "both"], ["y", "both"]])
    assert fused[0][0] == "both"
    assert [i for i, _ in fused[1:]] == ["x", "y"]  # tie broken by id


def test_rrf_ignores_duplicates_and_validates_k() -> None:
    assert dict(reciprocal_rank_fusion([["a", "a"]]))["a"] == pytest.approx(1 / 61)
    assert reciprocal_rank_fusion([[], []]) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)


# --- vector store -------------------------------------------------------------------------


def test_store_roundtrip_preserves_fields(store: IncidentStore) -> None:
    assert store.upsert(INCIDENTS) == 4
    assert store.count() == 4
    got = store.get(["npe", "missing", "redis"])
    assert [i.incident_id for i in got] == ["npe", "redis"]
    assert got[0] == INCIDENTS[3] and got[0].resolved_at is None
    assert got[1] == INCIDENTS[0]
    assert [i.incident_id for i in store.all()] == ["mongo", "npe", "oom", "redis"]


def test_store_upsert_is_idempotent_and_replaces(store: IncidentStore) -> None:
    store.upsert(INCIDENTS)
    store.upsert([_incident("redis", "changed signature")])
    assert store.count() == 4
    assert store.get(["redis"])[0].signature == "changed signature"
    assert store.upsert([]) == 0


def test_store_query_returns_cosine_similarity(store: IncidentStore) -> None:
    store.upsert(INCIDENTS)
    hits = store.query(index_text(INCIDENTS[2]), 2)
    assert hits[0][0] == "oom"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-4)
    assert hits[0][1] >= hits[1][1]
    assert len(store.query("x", 50)) == 4  # capped at collection size


def test_store_reset_and_empty_query(store: IncidentStore) -> None:
    store.upsert(INCIDENTS)
    store.reset()
    assert store.count() == 0
    assert store.query("redis", 3) == []


def test_store_persists_across_instances(tmp_path: Path) -> None:
    IncidentStore(tmp_path, "persist-test", FakeEmbedder()).upsert(INCIDENTS)
    assert IncidentStore(tmp_path, "persist-test", FakeEmbedder()).count() == 4


# --- hybrid retriever ---------------------------------------------------------------------


def test_hybrid_finds_exact_token_match_first(retriever: HybridRetriever) -> None:
    hits = retriever.search("redis connection refused", 3)
    assert hits[0].incident.incident_id == "redis"
    assert hits[0].vector_rank is not None and hits[0].bm25_rank is not None
    assert hits[0].similarity is not None


def test_vector_mode_matches_synonyms_bm25_cannot(retriever: HybridRetriever) -> None:
    query = "database unreachable"
    assert retriever.search(query, 4, mode="bm25") == []  # no shared tokens
    vec = retriever.search(query, 1, mode="vector")
    assert vec[0].incident.incident_id == "mongo"
    assert vec[0].bm25_rank is None
    hybrid = retriever.search(query, 1)
    assert hybrid[0].incident.incident_id == "mongo"


def test_bm25_mode_scores_and_hybrid_scores_are_rrf(retriever: HybridRetriever) -> None:
    bm = retriever.search("NullPointerException", 2, mode="bm25")
    assert [h.incident.incident_id for h in bm] == ["npe"]
    assert bm[0].vector_rank is None
    hy = retriever.search("NullPointerException", 2)
    assert hy[0].incident.incident_id == "npe"
    assert hy[0].score <= 2 / (retriever.rrf_k + 1)


def test_search_validates_and_handles_blank(retriever: HybridRetriever) -> None:
    assert retriever.search("   ", 3) == []
    with pytest.raises(ValueError):
        retriever.search("redis", 0)
    with pytest.raises(ValueError):
        retriever.search("redis", 3, mode="fuzzy")  # type: ignore[arg-type]


def test_add_rebuilds_bm25(retriever: HybridRetriever) -> None:
    assert retriever.search("segfault", 3, mode="bm25") == []
    retriever.add([_incident("segv", "Fatal Python error: Segmentation fault segfault")])
    assert retriever.search("segfault", 3, mode="bm25")[0].incident.incident_id == "segv"
    assert len(retriever.bm25) == 5


# --- seeding --------------------------------------------------------------------------------


def test_seed_incidents_from_sample_logs() -> None:
    incidents = load_seed_incidents(SAMPLES)
    assert len(incidents) == 32
    assert len({i.incident_id for i in incidents}) == 32
    for inc in incidents:
        assert inc.signature and inc.excerpt and inc.fix
        assert len(inc.excerpt.splitlines()) <= EXCERPT_MAX_LINES
        assert inc.is_resolved == (inc.category != "unknown")
    redis = next(i for i in incidents if "redis" in i.incident_id)
    assert "Connection refused" in redis.signature


def test_seed_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_seed_incidents(tmp_path)


def test_incident_id_for() -> None:
    assert incident_id_for("01_orchestrix_redis.log") == "seed-01-orchestrix-redis"


# --- CLI ----------------------------------------------------------------------------------


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("LOGSAGE_CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(cli, "_load_embedder", lambda settings: FakeEmbedder())
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_cli_search_before_seed_fails(cli_env: None) -> None:
    res = CliRunner().invoke(cli.app, ["search", "redis"])
    assert res.exit_code == 1
    assert "logsage seed" in res.output


def test_cli_seed_then_search(cli_env: None) -> None:
    runner = CliRunner()
    res = runner.invoke(cli.app, ["seed", "--log-dir", str(SAMPLES)])
    assert res.exit_code == 0, res.output
    assert "seeded 32 incidents" in res.output
    res = runner.invoke(cli.app, ["seed", "--log-dir", str(SAMPLES), "--reset"])
    assert "32 total" in res.output

    res = runner.invoke(cli.app, ["search", "redis connection refused", "-k", "3"])
    assert res.exit_code == 0, res.output
    assert "1. seed-01-orchestrix-redis-connection-refused" in res.output

    res = runner.invoke(cli.app, ["search", "redis", "-k", "2", "--json"])
    assert res.exit_code == 0, res.output
    assert '"incident_id": "seed-01-orchestrix-redis-connection-refused"' in res.output


def test_cli_search_rejects_bad_mode_and_k(cli_env: None) -> None:
    runner = CliRunner()
    assert runner.invoke(cli.app, ["search", "x", "--mode", "fuzzy"]).exit_code == 1
    assert runner.invoke(cli.app, ["search", "x", "-k", "0"]).exit_code == 1


def test_cli_seed_missing_dir(cli_env: None, tmp_path: Path) -> None:
    res = CliRunner().invoke(cli.app, ["seed", "--log-dir", str(tmp_path)])
    assert res.exit_code == 1
    assert "manifest.jsonl" in res.output
