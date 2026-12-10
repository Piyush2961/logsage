"""Local sentence embeddings with ONNX Runtime.

Pipeline: tokenize (HF ``tokenizers``) -> ``InferenceSession.run`` -> mean-pool the token
vectors over the attention mask -> L2-normalize. With unit-length vectors, cosine
similarity is a dot product.

The model files (``model.onnx`` + ``tokenizer.json``) are produced once by
``scripts/export_embedder_onnx.py``; at runtime only onnxruntime, tokenizers and numpy are
needed (no torch).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from tokenizers import Tokenizer

if TYPE_CHECKING:
    from logsage.config import Settings

MODEL_FILE = "model.onnx"
TOKENIZER_FILE = "tokenizer.json"
DEFAULT_MAX_LENGTH = 256  # all-MiniLM-L6-v2 was trained with max_seq_length=256
DEFAULT_BATCH_SIZE = 32

Vectors = NDArray[np.float32]


class Embedder(Protocol):
    """Anything that turns texts into unit-length vectors (the ONNX model, or a fake in tests)."""

    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> Vectors: ...


class EmbedderNotFoundError(FileNotFoundError):
    """The exported model files are missing."""


def mean_pool(hidden: NDArray[Any], mask: NDArray[Any]) -> Vectors:
    """Average token vectors ``(batch, seq, dim)`` over real tokens (``mask == 1``)."""
    m = mask.astype(np.float32)[:, :, None]
    summed = (hidden.astype(np.float32) * m).sum(axis=1)
    counts = np.clip(m.sum(axis=1), 1e-9, None)
    return (summed / counts).astype(np.float32)


def l2_normalize(x: NDArray[Any]) -> Vectors:
    """Scale each row to unit length (zero rows stay zero)."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    unit: Vectors = (x / np.clip(norms, 1e-12, None)).astype(np.float32)
    return unit


def cosine(a: NDArray[Any], b: NDArray[Any]) -> float:
    """Cosine similarity of two 1-D vectors."""
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else 0.0


class OnnxEmbedder:
    """Embed texts with an exported sentence-transformer running on ONNX Runtime (CPU)."""

    def __init__(
        self,
        session: ort.InferenceSession,
        tokenizer: Tokenizer,
        *,
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        if max_length < 2:
            raise ValueError("max_length must be >= 2 (room for [CLS] and [SEP])")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self._session = session
        self._tokenizer = tokenizer
        self._input_names = {i.name for i in session.get_inputs()}
        self.max_length = max_length
        self.batch_size = batch_size
        tokenizer.enable_truncation(max_length=max_length)
        if tokenizer.padding is None:
            pad_id = tokenizer.token_to_id("[PAD]")
            if pad_id is None:
                raise ValueError("tokenizer has no padding config and no [PAD] token")
            tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]")
        self._dim: int | None = None

    @classmethod
    def from_dir(
        cls,
        model_dir: Path | str,
        *,
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
        threads: int | None = None,
    ) -> OnnxEmbedder:
        """Load ``model.onnx`` + ``tokenizer.json`` from ``model_dir``."""
        model_dir = Path(model_dir)
        model_path, tok_path = model_dir / MODEL_FILE, model_dir / TOKENIZER_FILE
        missing = [p.name for p in (model_path, tok_path) if not p.is_file()]
        if missing:
            raise EmbedderNotFoundError(
                f"{', '.join(missing)} not found in {model_dir}. "
                "Export the model first: uv sync --group export && "
                "uv run python scripts/export_embedder_onnx.py"
            )
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        return cls(
            session,
            Tokenizer.from_file(str(tok_path)),
            max_length=max_length,
            batch_size=batch_size,
        )

    @property
    def dim(self) -> int:
        if self._dim is None:
            shape = self._session.get_outputs()[0].shape
            last = shape[-1] if shape else None
            self._dim = last if isinstance(last, int) else int(self._run(["x"]).shape[1])
        return self._dim

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Return a ``(len(texts), dim)`` float32 array of unit-length vectors."""
        if isinstance(texts, str):
            raise TypeError("embed() takes a sequence of texts; use embed_one() for a string")
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        # Batch texts of similar length together to minimise padding, then restore order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        parts: list[Vectors] = []
        for start in range(0, len(order), self.batch_size):
            batch = [texts[i] for i in order[start : start + self.batch_size]]
            parts.append(self._run(batch))
        stacked = np.concatenate(parts, axis=0)
        out = np.empty_like(stacked)
        out[np.asarray(order)] = stacked
        return out

    def embed_one(self, text: str) -> Vectors:
        """Embed a single text; returns a ``(dim,)`` vector."""
        result: Vectors = self.embed([text])[0]
        return result

    def _run(self, batch: list[str]) -> Vectors:
        encodings = self._tokenizer.encode_batch(batch)
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
        feeds = {k: v for k, v in feeds.items() if k in self._input_names}
        output = np.asarray(self._session.run(None, feeds)[0])
        pooled = mean_pool(output, mask) if output.ndim == 3 else output.astype(np.float32)
        return l2_normalize(pooled)


def load_embedder(settings: Settings) -> OnnxEmbedder:
    """Build the embedder described by ``settings`` (model dir, max length, batch size)."""
    return OnnxEmbedder.from_dir(
        settings.embedder_dir,
        max_length=settings.embed_max_length,
        batch_size=settings.embed_batch_size,
    )
