# LogSage

GenAI CI-failure triage agent: reads failed CI/automation logs, retrieves similar past
failures with hybrid RAG (ONNX MiniLM embeddings + BM25, fused with RRF), and asks Claude to
classify the failure, explain the root cause and suggest a fix. Exposed as a CLI, a FastAPI
service and an MCP server (Claude Desktop / Claude Code / Cursor).

> Status: **Phase 1** — skeleton, config, data models, 32 sample logs.

## Quick start

```bash
uv sync
uv run pytest
uv run logsage config
uv run python scripts/generate_sample_logs.py   # regenerate data/sample_logs/
```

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
