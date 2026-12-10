# LogSage

GenAI CI-failure triage agent: reads failed CI/automation logs, retrieves similar past
failures with hybrid RAG (ONNX MiniLM embeddings + BM25, fused with RRF), and asks Claude to
classify the failure, explain the root cause and suggest a fix. Exposed as a CLI, a FastAPI
service and an MCP server (Claude Desktop / Claude Code / Cursor).

> Status: **Phase 3**: local ONNX embeddings (MiniLM) on top of log extraction and error signatures.

## Quick start

```bash
uv sync
uv run pytest
uv run logsage config
uv run logsage extract data/sample_logs/01_orchestrix_redis_connection_refused.log
uv run python scripts/generate_sample_logs.py   # regenerate data/sample_logs/

# one-off: export the embedder to models/ (needs torch, only for this step)
uv sync --group export
uv run python scripts/export_embedder_onnx.py
uv run logsage similarity data/sample_logs/01_*.log data/sample_logs/06_*.log
```

## Log extraction (phase 2)

`logsage extract <file>` cleans a raw console log and keeps only the parts that explain the
failure. It works in three steps:

1. **Clean** (`ingest/cleaner.py`): strip ANSI codes, timestamps and INFO logger prefixes;
   resolve `\r` progress-bar overwrites and drop the bars; collapse repeated lines into
   `line [×N]`.
2. **Extract** (`ingest/extractor.py`): score lines that indicate a failure (Python
   tracebacks, Java stack traces, pytest `E`/`FAILED`, ERROR/FATAL, exit status). Take a
   ±30-line window around each one, always keeping whole tracebacks, then merge the
   windows and drop noise (passing tests, pip output). Keep the best blocks within a
   300-line budget, eliding the middle of very long blocks.
3. **Sign** (`ingest/signature.py`): pick the block's main error line and replace numbers,
   hex addresses, SHAs, UUIDs and temp paths with placeholders. If two runs have the same
   signature, they hit the same error.

On the sample logs, every log (including the ~10k-line ones) extracts to at most 17 lines.
The main error line survives extraction in all 32 logs.

## Embeddings (phase 3)

Error blocks are embedded locally with `all-MiniLM-L6-v2` running on **ONNX Runtime** (CPU,
no GPU, no paid embedding API, nothing leaves the machine).

- `scripts/export_embedder_onnx.py` exports the Hugging Face model with `torch.onnx.export`
  (dynamo exporter, dynamic batch and sequence axes) to `models/all-MiniLM-L6-v2/model.onnx`
  plus `tokenizer.json`. It then checks that the ONNX output matches the PyTorch
  sentence-transformers output on 44 texts (fixed snippets plus every sample log's extracted
  block). Result: **min cosine 1.000000** (threshold 0.99).
- `embeddings/onnx_embedder.py`: `OnnxEmbedder.embed(texts)` tokenizes with `tokenizers`
  (truncated at 256 tokens like the original model), runs the `InferenceSession`, mean-pools
  over the attention mask and L2-normalizes, so cosine similarity is a dot product. Texts
  are batched by length to cut padding, and results come back in the input order.
- torch is only needed for the one-off export (`export` dependency group). The runtime
  uses just onnxruntime, tokenizers and numpy. The model loads in about 30 ms, and the 32
  sample error blocks embed in about 260 ms (roughly 8 ms each on an Apple-silicon laptop).
- `tests/fixtures/minilm_reference.json` holds PyTorch reference vectors, so the
  "matches PyTorch" test runs without torch. It is skipped if the model hasn't been
  exported.

## Configuration

| Env var | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API key (env only, never committed) |
| `ANTHROPIC_MODEL` | Claude model id, switchable without code changes |
| `LOGSAGE_MONGO_URL`, `LOGSAGE_MONGO_DB` | triage history + feedback |
| `LOGSAGE_CONFIDENCE_THRESHOLD` | below this, `needs_human=true` |
| `LOGSAGE_EMBEDDER_DIR` | exported ONNX model dir (default `models/all-MiniLM-L6-v2`) |
| `LOGSAGE_ENABLE_WRITE_TOOLS` | opt-in for `record_fix` / GitHub comments |

See `src/logsage/config.py` for the full list.

## Sample data

`data/sample_logs/` holds 32 synthetic failure logs (Jenkins, GitHub Actions, Orchestrix)
across all five categories, wrapped in realistic noise: ANSI colours, timestamps, progress
bars, thousands of passing tests and repeated warnings. `manifest.jsonl` records their
synthetic ground truth. The hand-labelled eval set (`data/eval/labeled.jsonl`) is built
separately from real failures.
