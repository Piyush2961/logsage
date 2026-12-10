"""OnnxEmbedder logic with a fake ONNX session and a tiny word-level tokenizer (no model needed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from typer.testing import CliRunner

from logsage.cli import app
from logsage.config import get_settings
from logsage.embeddings.onnx_embedder import (
    EmbedderNotFoundError,
    OnnxEmbedder,
    cosine,
    l2_normalize,
    mean_pool,
)

VOCAB = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "error": 4, "timeout": 5, "redis": 6}
DIM = len(VOCAB)


def _tokenizer() -> Tokenizer:
    tok = Tokenizer(WordLevel(VOCAB, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    return tok


class _Node:
    def __init__(self, name: str, shape: list[Any]) -> None:
        self.name = name
        self.shape = shape


class FakeSession:
    """Mimics ort.InferenceSession: the 'hidden state' of each token is its one-hot id."""

    def __init__(self, inputs: tuple[str, ...] = ("input_ids", "attention_mask")) -> None:
        self._inputs = inputs
        self.calls: list[dict[str, NDArray[np.int64]]] = []

    def get_inputs(self) -> list[_Node]:
        return [_Node(n, ["batch", "seq"]) for n in self._inputs]

    def get_outputs(self) -> list[_Node]:
        return [_Node("last_hidden_state", ["batch", "seq", DIM])]

    def run(self, _names: Any, feeds: dict[str, NDArray[np.int64]]) -> list[NDArray[np.float32]]:
        self.calls.append(feeds)
        assert set(feeds) == set(self._inputs)
        ids = feeds["input_ids"]
        return [np.eye(DIM, dtype=np.float32)[ids]]


def _embedder(session: FakeSession | None = None, /, **kw: Any) -> OnnxEmbedder:
    return OnnxEmbedder(session or FakeSession(), _tokenizer(), **kw)


def test_mean_pool_ignores_padding() -> None:
    hidden = np.array([[[1.0, 0.0], [3.0, 2.0], [100.0, 100.0]]])
    mask = np.array([[1, 1, 0]])
    np.testing.assert_allclose(mean_pool(hidden, mask), [[2.0, 1.0]])


def test_mean_pool_all_masked_is_zero_not_nan() -> None:
    out = mean_pool(np.ones((1, 2, 3)), np.zeros((1, 2)))
    assert np.all(out == 0)


def test_l2_normalize_unit_rows_and_zero_rows() -> None:
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.0, 0.0]])
    assert out.dtype == np.float32


def test_cosine() -> None:
    assert cosine(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(1.0)
    assert cosine(np.array([1.0, 0.0]), np.array([0.0, 2.0])) == pytest.approx(0.0)
    assert cosine(np.zeros(2), np.array([1.0, 0.0])) == 0.0


def test_embed_shape_dtype_and_unit_norm() -> None:
    vecs = _embedder().embed(["redis error", "timeout", "unknown words here"])
    assert vecs.shape == (3, DIM)
    assert vecs.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, rtol=1e-6)


def test_embed_is_mean_of_token_vectors() -> None:
    vec = _embedder().embed_one("redis error")
    expected = np.zeros(DIM)
    expected[[VOCAB["redis"], VOCAB["error"]]] = 1.0
    np.testing.assert_allclose(vec, expected / np.linalg.norm(expected), rtol=1e-6)


def test_padding_does_not_change_embedding() -> None:
    emb = _embedder()
    alone = emb.embed(["error"])[0]
    batched = emb.embed(["error", "redis redis redis redis timeout error"])[0]
    np.testing.assert_allclose(alone, batched, rtol=1e-6)


def test_order_preserved_across_length_sorted_batches() -> None:
    texts = ["redis redis redis", "error", "timeout timeout", "redis", "error error error error"]
    session = FakeSession()
    batched = _embedder(session, batch_size=2).embed(texts)
    assert len(session.calls) == 3
    one_by_one = np.stack([_embedder().embed_one(t) for t in texts])
    np.testing.assert_allclose(batched, one_by_one, rtol=1e-6)


def test_truncation_to_max_length() -> None:
    session = FakeSession()
    _embedder(session, max_length=4).embed([" ".join(["error"] * 50)])
    assert session.calls[0]["input_ids"].shape == (1, 4)


def test_token_type_ids_fed_only_when_model_takes_them() -> None:
    with_types = FakeSession(("input_ids", "attention_mask", "token_type_ids"))
    _embedder(with_types).embed(["error"])
    assert "token_type_ids" in with_types.calls[0]
    # FakeSession asserts the feed set matches its declared inputs exactly.
    _embedder(FakeSession()).embed(["error"])


def test_empty_input_and_dim() -> None:
    emb = _embedder()
    assert emb.dim == DIM
    assert emb.embed([]).shape == (0, DIM)


def test_bare_string_rejected() -> None:
    with pytest.raises(TypeError, match="embed_one"):
        _embedder().embed("error")


@pytest.mark.parametrize(
    ("kw", "msg"), [({"max_length": 1}, "max_length"), ({"batch_size": 0}, "batch_size")]
)
def test_invalid_params(kw: dict[str, int], msg: str) -> None:
    with pytest.raises(ValueError, match=msg):
        _embedder(**kw)


def test_from_dir_missing_files_explains_export(tmp_path: Path) -> None:
    with pytest.raises(
        EmbedderNotFoundError, match=r"model\.onnx, tokenizer\.json.*export_embedder_onnx"
    ):
        OnnxEmbedder.from_dir(tmp_path)


def test_cli_similarity_without_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOGSAGE_EMBEDDER_DIR", str(tmp_path / "nope"))
    get_settings.cache_clear()
    log = tmp_path / "a.log"
    log.write_text("ERROR: boom\n", encoding="utf-8")
    try:
        result = CliRunner().invoke(app, ["similarity", str(log), str(log)])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 1
    assert "export_embedder_onnx" in result.output
