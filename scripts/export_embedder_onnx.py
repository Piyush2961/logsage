"""Export a Hugging Face sentence-transformer to ONNX for ``OnnxEmbedder``.

Writes ``model.onnx`` (token embeddings, ``last_hidden_state``), ``tokenizer.json`` and
``embedder.json`` (metadata) into the output directory, then checks that the ONNX
embeddings match the PyTorch sentence-transformers ones (cosine > 0.99 for every text).

Needs the ``export`` dependency group (torch, transformers, sentence-transformers, onnx):

    uv sync --group export
    uv run python scripts/export_embedder_onnx.py
    uv run python scripts/export_embedder_onnx.py --write-reference   # refresh test fixture

Only this script needs torch; the runtime uses onnxruntime + tokenizers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from logsage.config import get_settings
from logsage.embeddings.onnx_embedder import (
    DEFAULT_MAX_LENGTH,
    MODEL_FILE,
    TOKENIZER_FILE,
    OnnxEmbedder,
)
from logsage.ingest.extractor import extract

DEFAULT_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
OPSET = 18
MIN_COSINE = 0.99
ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data" / "sample_logs"
REFERENCE_FIXTURE = ROOT / "tests" / "fixtures" / "minilm_reference.json"

# Fixed texts for the committed reference fixture: short signatures, multi-line blocks,
# non-ASCII, and one longer than max_length so truncation is checked too.
REFERENCE_TEXTS = [
    "redis.exceptions.ConnectionError: Error 111 connecting to localhost:6379. Connection refused.",
    "ConnectionRefusedError: [Errno 111] Connection refused",
    "AssertionError: expected status 200, got 503",
    "java.lang.OutOfMemoryError: Java heap space",
    "E       KeyError: 'result'",
    "FAILED tests/test_api.py::test_create_user - TimeoutError: timed out after 30s",
    "npm ERR! code ERESOLVE\nnpm ERR! ERESOLVE unable to resolve dependency tree",
    "Traceback (most recent call last):\n"
    '  File "/app/worker.py", line 42, in run\n'
    "    payload = job.result['data']\n"
    "KeyError: 'data'",
    "Fehler: Verbindung zum Server fehlgeschlagen — 接続に失敗しました",
    "the build passed and all tests are green",
    "",
    "\n".join(
        f"  at com.example.service.Handler{i}.process(Handler{i}.java:{i * 7})" for i in range(80)
    )
    + "\nCaused by: java.net.SocketTimeoutException: Read timed out",
]


def _load_torch_model(model_id: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(model_id, attn_implementation="eager")
    model.eval()

    class TokenEmbeddings(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: Any, attention_mask: Any, token_type_ids: Any) -> Any:
            out = self.inner(
                input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
            )
            return out.last_hidden_state

    return torch, TokenEmbeddings(model).eval()


def export(model_id: str, out_dir: Path) -> None:
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    torch, wrapper = _load_torch_model(model_id)

    hf_tok = AutoTokenizer.from_pretrained(model_id)
    sample = hf_tok(
        ["a short text", "a somewhat longer second text for the batch"],
        padding=True,
        return_tensors="pt",
    )
    args = (sample["input_ids"], sample["attention_mask"], sample["token_type_ids"])
    batch, seq = torch.export.Dim("batch"), torch.export.Dim("seq", max=512)
    dyn = {name: {0: batch, 1: seq} for name in ("input_ids", "attention_mask", "token_type_ids")}

    model_path = out_dir / MODEL_FILE
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            args,
            str(model_path),
            input_names=["input_ids", "attention_mask", "token_type_ids"],
            output_names=["last_hidden_state"],
            dynamic_shapes=dyn,
            opset_version=OPSET,
            dynamo=True,
            external_data=False,
        )

    # Save the fast tokenizer with padding/truncation cleared; OnnxEmbedder sets its own.
    tok = hf_tok.backend_tokenizer
    tok.no_padding()
    tok.no_truncation()
    tok.save(str(out_dir / TOKENIZER_FILE))

    meta = {
        "model_id": model_id,
        "dim": int(wrapper.inner.config.hidden_size),
        "max_length": DEFAULT_MAX_LENGTH,
        "pooling": "mean",
        "normalize": True,
        "opset": OPSET,
        "torch": torch.__version__,
    }
    (out_dir / "embedder.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    size_mb = model_path.stat().st_size / 1e6
    print(f"exported {model_id} -> {model_path} ({size_mb:.1f} MB, dim={meta['dim']})")


def _verification_texts() -> list[str]:
    """Reference texts plus the extracted error block of every sample log."""
    texts = list(REFERENCE_TEXTS)
    for log in sorted(SAMPLE_DIR.glob("*.log")):
        texts.append(extract(log.read_text(encoding="utf-8")).text)
    return texts


def verify(model_id: str, out_dir: Path) -> float:
    """Compare ONNX vs PyTorch embeddings; return the minimum cosine similarity."""
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model_id, device="cpu")
    st.max_seq_length = DEFAULT_MAX_LENGTH
    texts = _verification_texts()
    ref = st.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    got = OnnxEmbedder.from_dir(out_dir).embed(texts)
    cos = np.sum(ref * got, axis=1)
    worst = int(np.argmin(cos))
    print(
        f"verified {len(texts)} texts: cosine min={cos.min():.6f} mean={cos.mean():.6f} "
        f"(worst: {texts[worst][:60]!r})"
    )
    return float(cos.min())


def write_reference(model_id: str) -> None:
    """Store PyTorch embeddings of REFERENCE_TEXTS so tests can check ONNX without torch."""
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model_id, device="cpu")
    st.max_seq_length = DEFAULT_MAX_LENGTH
    vecs = st.encode(REFERENCE_TEXTS, normalize_embeddings=True, convert_to_numpy=True)
    payload = {
        "model_id": model_id,
        "max_length": DEFAULT_MAX_LENGTH,
        "items": [
            {"text": t, "embedding": [round(float(x), 6) for x in v]}
            for t, v in zip(REFERENCE_TEXTS, vecs, strict=True)
        ],
    }
    REFERENCE_FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE_FIXTURE.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(f"wrote {len(REFERENCE_TEXTS)} reference embeddings -> {REFERENCE_FIXTURE}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--out", type=Path, default=get_settings().embedder_dir)
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument(
        "--write-reference",
        action="store_true",
        help=f"also refresh {REFERENCE_FIXTURE.relative_to(ROOT)}",
    )
    args = parser.parse_args(argv)

    export(args.model_id, args.out)
    if args.write_reference:
        write_reference(args.model_id)
    if not args.skip_verify:
        worst = verify(args.model_id, args.out)
        if worst <= MIN_COSINE:
            print(f"FAIL: min cosine {worst:.6f} <= {MIN_COSINE}", file=sys.stderr)
            return 1
        print(f"OK: ONNX matches PyTorch (min cosine {worst:.6f} > {MIN_COSINE})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
