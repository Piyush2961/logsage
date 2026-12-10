# LogSage

GenAI CI-failure triage agent: reads failed CI/automation logs, retrieves similar past
failures with hybrid RAG (ONNX MiniLM embeddings + BM25, fused with RRF), and asks Claude to
classify the failure, explain the root cause and suggest a fix. Exposed as a CLI, a FastAPI
service and an MCP server (Claude Desktop / Claude Code / Cursor).

> Status: **Phase 2** — log cleaning, error-block extraction and error signatures.

## Quick start

```bash
uv sync
uv run pytest
uv run logsage config
uv run logsage extract data/sample_logs/01_orchestrix_redis_connection_refused.log
uv run python scripts/generate_sample_logs.py   # regenerate data/sample_logs/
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

## Configuration

| Env var | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API key (env only, never committed) |
| `ANTHROPIC_MODEL` | Claude model id, switchable without code changes |
| `LOGSAGE_MONGO_URL`, `LOGSAGE_MONGO_DB` | triage history + feedback |
| `LOGSAGE_CONFIDENCE_THRESHOLD` | below this, `needs_human=true` |
| `LOGSAGE_ENABLE_WRITE_TOOLS` | opt-in for `record_fix` / GitHub comments |

See `src/logsage/config.py` for the full list.

## Sample data

`data/sample_logs/` holds 32 synthetic failure logs (Jenkins, GitHub Actions, Orchestrix)
across all five categories, wrapped in realistic noise: ANSI colours, timestamps, progress
bars, thousands of passing tests and repeated warnings. `manifest.jsonl` records their
synthetic ground truth. The hand-labelled eval set (`data/eval/labeled.jsonl`) is built
separately from real failures.
