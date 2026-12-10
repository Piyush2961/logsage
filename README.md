# LogSage

GenAI CI-failure triage agent: reads failed CI/automation logs, retrieves similar past
failures with hybrid RAG (ONNX MiniLM embeddings + BM25, fused with RRF), and asks Claude to
classify the failure, explain the root cause and suggest a fix. Exposed as a CLI, a FastAPI
service, an MCP server (Claude Desktop / Claude Code / Cursor) and a Streamlit dashboard.

> Status: **all 10 phases built.** Log extraction, local ONNX embeddings, hybrid retrieval
> (ChromaDB + BM25 + RRF), Claude triage with guardrails, a REST API with triage history and
> a feedback loop in MongoDB, the MCP server, an evaluation harness, CI integrations (Jenkins,
> GitHub Actions, Orchestrix), Docker + compose, GitHub Actions CI and a dashboard.
> **Still open:** the hand-labeled eval set and its results table (see *Evaluation*), which
> need a human labeler and an Anthropic API key.

![LogSage dashboard: recent failures by category](docs/dashboard.png)

## What has been verified

| Path | How |
|---|---|
| Unit suite (355 tests, LLM always mocked; 5 live tests skip without credentials) | `uv run pytest`, also in GitHub Actions on every push |
| REST API, feedback loop, MCP over stdio | Docker compose stack (API + Mongo); MCP via `docker run -i` |
| Dashboard | compose stack; screenshot above; headless Streamlit tests in `tests/unit/test_dashboard.py` |
| Jenkins source + `--store` | a stub Jenkins (`consoleText`) and a real MongoDB |
| GitHub Actions source | a real failed workflow run of this repo, via the GitHub API |
| Orchestrix source | a real Orchestrix controller + worker running a failing suite |
| Live Claude calls | **not yet**: `uv run pytest -m integration` once `ANTHROPIC_API_KEY` is set |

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

# triage (needs ANTHROPIC_API_KEY unless the signature is a cache hit)
uv run logsage triage data/sample_logs/01_*.log            # cache hit: no LLM call
uv run logsage triage data/sample_logs/16_*.log --no-cache --meta branch=main --json
uv run pytest -m integration                                # live Claude + Mongo tests

# REST API (history in MongoDB; LOGSAGE_MONGO_URL=memory for a throwaway in-process store)
docker run -d --rm --name logsage-mongo -p 127.0.0.1:27017:27017 mongo:8
uv run logsage serve                                        # http://127.0.0.1:8000/docs

# evaluation on your hand-labeled set (format: data/eval/README.md)
uv run logsage eval --dry-run                               # no API calls: checks data, sizes the run
uv run logsage eval                                         # writes data/eval/results/latest.md

# fetch a failed run straight from CI and triage it (see "CI integrations")
uv run logsage triage --source jenkins --run 1300 --job nightly --out triage.json --store
uv run logsage triage --source github --run 123456789 --repo owner/name
uv run logsage triage --source orchestrix --run <orchestrix-run-id>

# dashboard (Streamlit) on top of the running API
uv run logsage dashboard                                    # http://127.0.0.1:8501

# Docker: API + Mongo + dashboard (mounts ./models for retrieval)
docker compose up -d --build

# MCP server over stdio (normally started by Claude Desktop / Claude Code / Cursor, see below)
uv run logsage mcp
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
  need calibrating. `--mode vector|bm25` runs either side alone (used for the phase 8
  comparison).
- `logsage seed` turns each sample log into an incident: its primary error block (≤ 40
  lines) and signature from the extractor, plus the label from `manifest.jsonl`. Seeding is
  idempotent; `--reset` clears the collection first. `unknown` incidents are stored
  unresolved.

The two sides find different things. `"NullPointerException"` is an exact token that BM25
ranks first. `"could not connect to database"` shares almost no tokens with the Mongo
incident, but vector search ranks it #1. Fusion has a cost too. For that query, BM25
rewards the generic words "could not" (which match the DNS incident's "Could not find a
version"), so the hybrid ranking drops Mongo to #3. Phase 8 measures whether hybrid helps
overall instead of assuming it does. On the seeded base, `logsage search "redis
connection refused"` ranks the Redis incident #1 in both lists, and the command takes about
0.4 s end to end. A model test checks six such queries.

Note: the knowledge base is seeded from the same sample logs used during development. The
phase 8 eval uses the separately written `data/eval/labeled.jsonl`, so retrieval isn't
scored against its own seed data.

## LLM triage (phase 5)

`logsage triage LOG` runs extract → signature cache → hybrid retrieval → Claude → guardrails
and prints a `TriageReport` (`--json` for the raw report).

- **Structured output.** Claude reports through a `submit_triage` tool whose input schema is
  `TriageReport`'s JSON schema (minus `run_id`, which LogSage fills in), sent with
  `strict: true`. The brief planned to force the call with `tool_choice={"type": "tool"}`,
  but current models (Claude Opus 5.5, Sonnet 5.5) reject forced tool choice with a 400. So the
  request uses `auto` and the prompt names the tool. A reply with no tool call counts as
  invalid and goes through the retry below. Strict mode doesn't support `minimum`/`maximum`,
  so pydantic re-checks `0 ≤ confidence ≤ 1`.
- **Retry with the error.** An invalid report is sent back as an `is_error` tool result with
  the pydantic error, and the model tries again (`LOGSAGE_LLM_MAX_RETRIES`, default 1).
- **Evidence grounding.** Every `evidence_lines` entry must appear inside one line of the log
  (after whitespace normalization). Ungrounded lines trigger a retry. If they survive the last
  attempt they are dropped and the report is marked `needs_human`.
- **Other checks.** `similar_incidents` keeps only ids the model was shown. `needs_human` is
  forced on for `unknown`, for confidence below `LOGSAGE_CONFIDENCE_THRESHOLD`, or when
  evidence was dropped.
- **Token budget.** The prompt is kept under `LOGSAGE_MAX_PROMPT_TOKENS` (about 3 chars per
  token, so the estimate errs high). Incidents are dropped from the bottom of the list first,
  then the middle of the log is elided.
- **Signature cache.** If the signature exactly matches a *resolved* incident, its fix is
  returned with confidence 0.95 and Claude is not called. `--no-cache` turns this off.
  Unresolved incidents never count as hits. Every seeded sample log is a cache hit for its own
  incident, so use `--no-cache` to exercise the LLM path on them.
- `--retrieval none|vector|bm25|hybrid` selects the retrieval setup, which is what the phase 8
  eval compares.

## REST API and feedback loop (phase 6)

`logsage serve` starts the FastAPI app (OpenAPI docs at `/docs`):

| Method | Path | Does |
|---|---|---|
| `POST` | `/triage` | body `{log, run_id, source, metadata, use_cache}` → triages, stores and returns a `TriageRecord` |
| `GET` | `/triage/{run_id}` | latest stored triage of a run |
| `GET` | `/triage?since_hours=24&limit=50` | recent triages, newest first |
| `POST` | `/feedback` | body `{run_id, correct_category, actual_fix?, root_cause?}` → stores the correction |
| `GET` | `/incidents?category=&limit=` | the knowledge base |
| `GET` | `/search?q=&k=5&mode=hybrid` | similar past failures (`hybrid`, `vector` or `bm25`) |
| `GET` | `/health` | storage status and incident count (no auth) |

```bash
curl -s localhost:8000/triage -H 'content-type: application/json' \
  -d "$(jq -n --rawfile log data/sample_logs/02_jenkins_disk_full_docker_build.log \
        '{log: $log, run_id: "nightly#1300", source: "jenkins"}')"
curl -s localhost:8000/feedback -H 'content-type: application/json' \
  -d '{"run_id": "nightly#1300", "correct_category": "infrastructure",
       "actual_fix": "Enable the nightly docker prune job on build agents."}'
```

- **Feedback loop.** Feedback with an `actual_fix` becomes a resolved `Incident` (`fb-<run>-<hash>`)
  built from the run's stored signature and error excerpt. Its root cause defaults to the
  report's. The next run with the same signature is then a cache hit returning the confirmed
  fix, since the newest resolved incident wins over older ones such as the seed. Similar runs
  retrieve it too. Repeated feedback for a run updates the same incident. Feedback without
  a fix is only stored.
- **Storage.** `triage_reports` and `feedback` collections, one document per triage and per
  correction. The brief names `motor`, but motor reached end of life in May 2026, so this uses
  PyMongo's built-in async client (`AsyncMongoClient`) instead. Incidents stay in Chroma, the
  knowledge base.
- **Errors.** No valid report → 422. Run not triaged yet → 404. Claude API failure → 502.
  Claude not configured, Mongo down or knowledge base missing → 503.
- **Auth.** Set `LOGSAGE_API_TOKEN` to require `Authorization: Bearer <token>` on every route
  except `/health`. `logsage serve` binds to 127.0.0.1 by default and warns if you bind it
  elsewhere without a token. Exposed without a token, anyone could spend API credits and
  write incidents.

## CI integrations, Docker and CI (phase 9)

`logsage triage --source <ci> --run <id>` fetches the failed run's log itself
(`ingest/sources.py`). Only the failing parts are fetched where the CI system says which parts
failed, which keeps prompts small.

| Source | Fetches | Config |
|---|---|---|
| `jenkins` | `<job>/<build>/consoleText`; folder jobs as `team/app/main` | `LOGSAGE_JENKINS_URL`, `_USER`, `_TOKEN`; `--job` defaults to `$JOB_NAME` |
| `github` | logs of the failed jobs of a workflow run (all jobs if none failed) | `LOGSAGE_GITHUB_TOKEN` (actions:read); `--repo` defaults to `$GITHUB_REPOSITORY` / `LOGSAGE_GITHUB_REPO` |
| `orchestrix` | stored output of the run's failed/error/timeout tasks from the Orchestrix controller (`GET /runs/{id}`, `/runs/{id}/tasks/{task}/log`), falling back to the task's `stdout_tail` | `LOGSAGE_ORCHESTRIX_URL` |

`--out FILE` writes the full record as JSON (a CI artifact). `--store` adds it to the MongoDB
history, so `GET /triage` and the MCP `list_recent_failures` tool show CI failures too.

- **Jenkins.** The [`Jenkinsfile`](Jenkinsfile) is LogSage's own pipeline (lint, mypy, tests).
  It is also the template for any job: its `post { failure { ... } }` block runs
  `logsage triage --source jenkins --run $BUILD_NUMBER --out ... --store` and archives the
  report. Credentials come from the Jenkins credential store, and a triage error never masks
  the original failure. Agents without uv can run the Docker image instead:
  `docker run --rm -e LOGSAGE_JENKINS_URL=$JENKINS_URL ... logsage:latest logsage triage ...`.
- **GitHub Actions.** [`ci.yml`](.github/workflows/ci.yml) runs ruff, mypy and the unit tests
  (LLM mocked) and builds the Docker image. Its eval job runs only on a manual trigger, because
  it costs API credits. [`triage.yml`](.github/workflows/triage.yml) triages every failed CI
  run through the GitHub API and writes the report to the run summary. It needs the
  `ANTHROPIC_API_KEY` repo secret and is skipped without it.
- **Orchestrix.** Point `LOGSAGE_ORCHESTRIX_URL` at the controller and triage any run id from
  `orx status`. Nothing needs to change in Orchestrix.
- **Docker.** One image runs both the API (default command) and the MCP server
  (`docker run -i --rm ... logsage:latest logsage mcp`). [`docker-compose.yml`](docker-compose.yml)
  adds MongoDB. The ONNX embedder isn't baked in, because exporting it needs torch, which the
  runtime image leaves out. Export it once on the host and compose mounts `./models` read-only.
  On start the container seeds the knowledge base (idempotent) into the `chroma` volume.
  Without the model it still triages, just without retrieval. The API is published on
  127.0.0.1 only.

## Dashboard (phase 10)

`logsage dashboard` runs a Streamlit app (`src/logsage/dashboard/`) that talks only to the
REST API, so it shows whatever the API stores: CLI `--store` runs, CI triages, MCP calls.

- **Recent failures:** run count, share needing a human, cache-hit rate and mean
  confidence; failures per category; a table of runs. Select a run to read its full report
  (root cause, evidence lines, suggested fix, similar incidents) and send feedback, which
  feeds the knowledge base like `POST /feedback`.
- **Triage a log:** upload or paste a log and triage it through the API.
- **Knowledge base:** hybrid / vector / BM25 search over past incidents, or browse them by
  category.

The API URL comes from `--api` (default `http://127.0.0.1:8000`) and the bearer token from
`LOGSAGE_API_TOKEN`. Streamlit lives in the `dashboard` dependency group, which `uv sync`
installs by default. The API image leaves it out; compose builds a separate `dashboard` image
(`UV_GROUPS="--group dashboard"`) and publishes it on 127.0.0.1:8501.

*Demo GIF:* not recorded. It needs a screen recording of a live session; the screenshot above
is from the compose stack with sample triages.

## Evaluation (phase 8)

`logsage eval` runs every log in `data/eval/labeled.jsonl` through three setups and reports
**category accuracy**, a **confusion matrix**, the **evidence-grounding rate** (share of quoted
lines found verbatim in the log), the share flagged **needs human**, and **latency, tokens and
cost per triage**. The setups are (a) Claude alone, (b) Claude + vector retrieval and (c) Claude
+ hybrid retrieval; `bm25` is available too.

To keep the comparison honest, the signature cache is off and retrieval is leave-one-out: the
incident seeded from the same log is hidden, so the knowledge base can't leak the answer.
Failed triages count as wrong. Details and the labeled-file format are in
[`data/eval/README.md`](data/eval/README.md). `--dry-run` builds every prompt without calling
Claude and estimates the cost. Per-model prices live in `config.py` and can be overridden with
`LOGSAGE_LLM_INPUT_USD_PER_MTOK` / `LOGSAGE_LLM_OUTPUT_USD_PER_MTOK`.

### Results

*Not run yet.* The eval set is hand-labeled on purpose (brief §12) and the run needs an
Anthropic API key. Once both exist, `uv run logsage eval` writes the table to
`data/eval/results/latest.md`; paste it here.

## MCP server (phase 7)

`logsage mcp` runs an MCP server over stdio, built on the official `mcp` SDK (in mcp 2.x,
`FastMCP` is called `MCPServer`). It shares the service layer with the REST API.

| Tool | Does |
|---|---|
| `triage_log(log_path? \| log_text?, run_id?, source?, use_cache?)` | triages a log file or pasted text, stores and returns the `TriageRecord` |
| `search_similar_failures(query, k=5, mode="hybrid")` | known incidents similar to an error message (`hybrid`, `vector` or `bm25`) |
| `get_run_log_excerpt(log_path)` | the extracted error blocks and signature of a log, with no LLM call |
| `list_recent_failures(since_hours=24, limit=20)` | recent triages, newest first |
| `get_triage(run_id)` | the full stored report of a run |
| `record_fix(run_id, category, fix, root_cause?)` | **write tool**, registered only with `LOGSAGE_ENABLE_WRITE_TOOLS=true`; feeds the knowledge base like `POST /feedback` |

- **Read-only by default.** Read tools carry `readOnlyHint`. `record_fix` doesn't exist unless
  the flag is set, so an agent can't call it by accident.
- **Log files.** `log_path` must be inside `LOGSAGE_MCP_LOG_ROOTS` (default: the working
  directory). Relative paths resolve against the first root. Anything outside, including
  through symlinks, is refused, so a prompt-injected agent can't read `~/.ssh` through the tool.
- **Storage.** The server uses MongoDB when it is reachable. Otherwise it falls back to an
  in-process store, so the tools still work, and the fallback is logged to stderr. Logs never
  go to stdout, which carries the protocol.
- **Errors** come back as tool errors the agent can read, for example "no Anthropic
  credentials", "run 'x' has not been triaged yet; call triage_log first" or "knowledge base is
  not available (export the embedder and run `logsage seed`)".

Register it (replace `/path/to/logsage`; the env vars are optional):

```bash
# Claude Code
claude mcp add logsage -e ANTHROPIC_API_KEY=sk-ant-... -- uv --directory /path/to/logsage run logsage mcp
```

```jsonc
// Claude Desktop: claude_desktop_config.json; Cursor: .cursor/mcp.json (same shape)
{
  "mcpServers": {
    "logsage": {
      "command": "uv",
      "args": ["--directory", "/path/to/logsage", "run", "logsage", "mcp"],
      "env": {
        "ANTHROPIC_API_KEY": "sk-ant-...",
        "LOGSAGE_MCP_LOG_ROOTS": "[\"/path/to/logsage\", \"/path/to/ci-logs\"]"
      }
    }
  }
}
```

Desktop apps often start servers with a minimal `PATH`. If `uv` isn't found, use its absolute
path (`which uv`). Then ask, for example: *"Triage data/sample_logs/04_jenkins_oom_killed_worker.log
and tell me if we've seen this before."*

## Configuration

| Env var | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API key (env only, never committed) |
| `ANTHROPIC_MODEL` | Claude model id, switchable without code changes |
| `LOGSAGE_MONGO_URL`, `LOGSAGE_MONGO_DB` | triage history + feedback (`memory` = in-process, lost on exit) |
| `LOGSAGE_API_TOKEN` | optional bearer token for the REST API (the dashboard sends it too) |
| `LOGSAGE_DASHBOARD_API_URL` | API URL for the dashboard (set by `logsage dashboard --api`) |
| `LOGSAGE_CONFIDENCE_THRESHOLD` | below this, `needs_human=true` |
| `LOGSAGE_EMBEDDER_DIR` | exported ONNX model dir (default `models/all-MiniLM-L6-v2`) |
| `LOGSAGE_CHROMA_DIR`, `LOGSAGE_CHROMA_COLLECTION` | knowledge base location (default `.chroma`, `incidents`) |
| `LOGSAGE_TOP_K`, `LOGSAGE_RRF_K` | results per search (5) and the RRF constant (60) |
| `LOGSAGE_MAX_PROMPT_TOKENS`, `LOGSAGE_LLM_MAX_RETRIES` | prompt budget (12000) and retries after an invalid report (1) |
| `LOGSAGE_LLM_EFFORT` | optional `low`…`max` effort; unset uses the model default |
| `LOGSAGE_LLM_INPUT_USD_PER_MTOK`, `LOGSAGE_LLM_OUTPUT_USD_PER_MTOK` | price overrides for the eval's cost column |
| `LOGSAGE_JENKINS_URL`, `LOGSAGE_JENKINS_USER`, `LOGSAGE_JENKINS_TOKEN` | Jenkins source (`--source jenkins`) |
| `LOGSAGE_GITHUB_TOKEN`, `LOGSAGE_GITHUB_REPO` | GitHub Actions source (`--source github`) |
| `LOGSAGE_ORCHESTRIX_URL` | Orchestrix controller (`--source orchestrix`) |
| `LOGSAGE_MCP_LOG_ROOTS` | JSON list of folders MCP `log_path` may read from (default `["."]`) |
| `LOGSAGE_ENABLE_WRITE_TOOLS` | opt-in for the MCP `record_fix` tool (and later GitHub comments) |

See `src/logsage/config.py` for the full list.

## Sample data

`data/sample_logs/` holds 32 synthetic failure logs (Jenkins, GitHub Actions, Orchestrix)
across all five categories, wrapped in realistic noise: ANSI colours, timestamps, progress
bars, thousands of passing tests and repeated warnings. `manifest.jsonl` records their
synthetic ground truth. The hand-labelled eval set (`data/eval/labeled.jsonl`) is built
separately from real failures.
