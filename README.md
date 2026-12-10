# LogSage

GenAI CI-failure triage agent: reads failed CI/automation logs, retrieves similar past
failures with hybrid RAG (ONNX MiniLM embeddings + BM25, fused with RRF), and asks Claude to
classify the failure, explain the root cause and suggest a fix. Exposed as a CLI, a FastAPI
service and an MCP server (Claude Desktop / Claude Code / Cursor).

> Status: **Phase 4**: hybrid retrieval (ChromaDB vectors + BM25, fused with RRF) over a seeded
> knowledge base, on top of local ONNX embeddings, log extraction and error signatures.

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

# knowledge base: load the 32 sample incidents, then search
uv run logsage seed                      # or: uv run python scripts/seed_knowledge_base.py
uv run logsage search "redis connection refused"
uv run logsage search "NullPointerException" --mode bm25 -k 3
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

## Hybrid retrieval (phase 4)

Past incidents (signature, excerpt, category, root cause, fix) live in an embedded
**ChromaDB** collection under `.chroma/` (git-ignored, telemetry off). Chroma stores the
vectors we compute with the ONNX embedder, so it never downloads a model of its own.

- `retrieval/vector_store.py`: `IncidentStore` upserts incidents by id and answers
  cosine-similarity queries. The indexed text is `signature + root cause + excerpt`, with
  the short fields first so they survive the 256-token cut.
- `retrieval/bm25.py`: Okapi BM25 (`rank_bm25`) with a log-aware tokenizer. It keeps numbers
  (`6379`, `137`) and indexes identifiers both whole and split
  (`ConnectionRefusedError` → `connection`, `refused`, `error`). The index is rebuilt in
  memory from Chroma's documents, so Chroma stays the only store.
- `retrieval/hybrid.py`: takes the top 20 from each and merges them with **Reciprocal Rank
  Fusion**, `score = Σ 1/(60 + rank)`. RRF uses ranks only, so cosine and BM25 scores never
  need calibrating. `--mode vector|bm25` runs either side alone (used for the phase 7
  comparison).
- `logsage seed` turns each sample log into an incident: its primary error block (≤ 40
  lines) and signature from the extractor, plus the label from `manifest.jsonl`. Seeding is
  idempotent; `--reset` clears the collection first. `unknown` incidents are stored
  unresolved.

The two sides find different things. `"NullPointerException"` is an exact token that BM25
ranks first. `"could not connect to database"` shares almost no tokens with the Mongo
incident, but vector search ranks it #1. Fusion has a cost too. For that query, BM25
rewards the generic words "could not" (which match the DNS incident's "Could not find a
version"), so the hybrid ranking drops Mongo to #3. Phase 7 measures whether hybrid helps
overall instead of assuming it does. On the seeded base, `logsage search "redis
connection refused"` ranks the Redis incident #1 in both lists, and the command takes about
0.4 s end to end. A model test checks six such queries.

Note: the knowledge base is seeded from the same sample logs used during development. The
phase 7 eval uses the separately written `data/eval/labeled.jsonl`, so retrieval isn't
scored against its own seed data.

## Configuration

| Env var | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API key (env only, never committed) |
| `ANTHROPIC_MODEL` | Claude model id, switchable without code changes |
| `LOGSAGE_MONGO_URL`, `LOGSAGE_MONGO_DB` | triage history + feedback |
| `LOGSAGE_CONFIDENCE_THRESHOLD` | below this, `needs_human=true` |
| `LOGSAGE_EMBEDDER_DIR` | exported ONNX model dir (default `models/all-MiniLM-L6-v2`) |
| `LOGSAGE_CHROMA_DIR`, `LOGSAGE_CHROMA_COLLECTION` | knowledge base location (default `.chroma`, `incidents`) |
| `LOGSAGE_TOP_K`, `LOGSAGE_RRF_K` | results per search (5) and the RRF constant (60) |
| `LOGSAGE_ENABLE_WRITE_TOOLS` | opt-in for `record_fix` / GitHub comments |

See `src/logsage/config.py` for the full list.

## Sample data

`data/sample_logs/` holds 32 synthetic failure logs (Jenkins, GitHub Actions, Orchestrix)
across all five categories, wrapped in realistic noise: ANSI colours, timestamps, progress
bars, thousands of passing tests and repeated warnings. `manifest.jsonl` records their
synthetic ground truth. The hand-labelled eval set (`data/eval/labeled.jsonl`) is built
separately from real failures.
