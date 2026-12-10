# Evaluation set

`labeled.jsonl` is the hand-labeled eval set: 30–50 failed CI logs, each with the category
and root cause a human assigned. It is deliberately **not** generated or written by an AI
assistant. Labeling it yourself is the part that shows you understand the failures (see the
project brief, §7 and §12).

## Format

One JSON object per line. Blank lines and lines starting with `#` are ignored.

```json
{"log_path": "data/eval/logs/orx-kill-redis-01.log", "true_category": "infrastructure", "true_root_cause": "Redis container stopped mid-run"}
```

| Field | Required | Meaning |
|---|---|---|
| `log_path` | yes | absolute, or relative to the directory you run `logsage eval` from |
| `true_category` | yes | `infrastructure`, `flaky_test`, `test_bug`, `product_regression` or `unknown` |
| `true_root_cause` | no | free text, kept for reading through the results |
| `exclude_incidents` | no | extra incident ids to hide from retrieval (for example an incident written from this very run) |

Unknown fields are rejected, so typos fail loudly with the line number.

## Getting realistic logs

Break things in Orchestrix on purpose and save the failed run's log: kill Redis, add a
`sleep` to trigger a timeout, assert a wrong value, add a randomly failing test. Put the logs
under `data/eval/logs/`. Logs from `data/sample_logs/` work too, but each one's own seed
incident is hidden from retrieval (leave-one-out, below), so they test the model and not
memorization.

## Running

```bash
uv run logsage eval --dry-run          # validates the file, builds every prompt, estimates cost
uv run logsage eval                    # llm, vector and hybrid setups (needs ANTHROPIC_API_KEY)
uv run logsage eval --setups hybrid --limit 5
```

Reports are written to `data/eval/results/` (`latest.md`, `latest.json` and timestamped
copies). The Markdown table is what goes into the project README.

How the numbers are kept honest:
- **Cache off.** An exact-signature cache hit returns a stored answer without asking Claude,
  so it would measure the knowledge base, not triage.
- **Leave-one-out.** The seed incident built from the same file (`seed-<file stem>`) is hidden
  from retrieval, so the knowledge base can't hand the model the answer.
- **Errors count as wrong.** A case with no valid report is counted against accuracy and shown
  in the `error` column of the confusion matrix.
- **Grounding** is the share of quoted evidence lines found verbatim in the log, measured
  *after* the guardrail retry. It shows what a user would see, not the model's first try.
