"""Phase 3 done-when: the exported ONNX MiniLM matches PyTorch (cosine > 0.99).

The reference vectors in ``tests/fixtures/minilm_reference.json`` were computed with
sentence-transformers (PyTorch) by ``scripts/export_embedder_onnx.py --write-reference``,
so this check runs without torch. Skipped when the model hasn't been exported locally.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from logsage.cli import app
from logsage.config import Settings
from logsage.embeddings.onnx_embedder import MODEL_FILE, OnnxEmbedder, cosine, load_embedder

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / Settings(_env_file=None).embedder_dir
FIXTURE = ROOT / "tests" / "fixtures" / "minilm_reference.json"
SAMPLES = ROOT / "data" / "sample_logs"

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(
        not (MODEL_DIR / MODEL_FILE).is_file(),
        reason="ONNX embedder not exported (run scripts/export_embedder_onnx.py)",
    ),
]


@pytest.fixture(scope="module")
def embedder() -> OnnxEmbedder:
    return load_embedder(Settings(_env_file=None))


@pytest.fixture(scope="module")
def reference() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return data


def test_matches_pytorch_reference(embedder: OnnxEmbedder, reference: dict[str, Any]) -> None:
    items = reference["items"]
    got = embedder.embed([i["text"] for i in items])
    ref = np.array([i["embedding"] for i in items], dtype=np.float32)
    sims = [cosine(g, r) for g, r in zip(got, ref, strict=True)]
    assert min(sims) > 0.99, dict(zip([i["text"][:40] for i in items], sims, strict=True))


def test_dimension_and_unit_norm(embedder: OnnxEmbedder) -> None:
    vecs = embedder.embed(["KeyError: 'result'", "java.lang.OutOfMemoryError: Java heap space"])
    assert embedder.dim == 384
    assert vecs.shape == (2, 384)
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, rtol=1e-5)


def test_similar_errors_score_higher_than_unrelated(embedder: OnnxEmbedder) -> None:
    a, b, c = embedder.embed(
        [
            "redis.exceptions.ConnectionError: Error 111 connecting to localhost:6379. "
            "Connection refused.",
            "ConnectionRefusedError: [Errno 111] Connection refused",
            "AssertionError: assert 'Alice' == 'alice'",
        ]
    )
    assert cosine(a, b) > cosine(a, c) + 0.2


def test_batching_does_not_change_results(embedder: OnnxEmbedder) -> None:
    texts = ["short", "a much longer error message " * 20, "KeyError: 'x'"]
    together = embedder.embed(texts)
    separate = np.stack([embedder.embed_one(t) for t in texts])
    np.testing.assert_allclose(together, separate, atol=1e-5)


def test_cli_similarity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    log = str(SAMPLES / "01_orchestrix_redis_connection_refused.log")
    result = CliRunner().invoke(app, ["similarity", log, log])
    assert result.exit_code == 0, result.output
    assert float(result.output.strip()) == pytest.approx(1.0, abs=1e-4)


def test_hybrid_search_on_seeded_kb(embedder: OnnxEmbedder, tmp_path: Path) -> None:
    """Phase 4 done-when, with the real model: paraphrased queries find the right incident."""
    from logsage.retrieval.hybrid import HybridRetriever
    from logsage.retrieval.knowledge_base import load_seed_incidents
    from logsage.retrieval.vector_store import IncidentStore

    retriever = HybridRetriever(IncidentStore(tmp_path, "model-test", embedder))
    retriever.add(load_seed_incidents(SAMPLES))
    expected = {
        "redis connection refused": "seed-01-orchestrix-redis-connection-refused",
        "no space left on device": "seed-02-jenkins-disk-full-docker-build",
        "worker killed out of memory": "seed-04-jenkins-oom-killed-worker",
        "toomanyrequests docker hub pull limit": "seed-05-github-docker-pull-rate-limit",
        "address already in use": "seed-11-orchestrix-port-already-in-use",
        "NullPointerException": "seed-24-jenkins-java-null-pointer",
    }
    for query, incident_id in expected.items():
        top = [h.incident.incident_id for h in retriever.search(query, 3)]
        assert incident_id in top[:1], (query, top)
