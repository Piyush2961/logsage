# One image for the REST API and the MCP server.
#
# The ONNX embedder is NOT baked in: exporting it needs torch (the `export` dependency group),
# which the runtime image deliberately leaves out. Export it once on the host
# (`uv run python scripts/export_embedder_onnx.py`) and mount models/ read-only; see
# docker-compose.yml. Without it the API still triages, just without retrieval.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH=/app/.venv/bin:$PATH

WORKDIR /app

# Extra dependency groups, e.g. `--build-arg UV_GROUPS="--group dashboard"` (see docker-compose.yml).
# Default groups (dev, dashboard) are never installed implicitly.
ARG UV_GROUPS=""

# Dependencies first (cached unless the lock file changes), then the project itself.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups $UV_GROUPS --no-install-project
COPY src ./src
RUN uv sync --frozen --no-default-groups $UV_GROUPS
COPY data/sample_logs ./data/sample_logs
COPY docker/entrypoint.sh /usr/local/bin/logsage-entrypoint

RUN useradd --create-home --uid 10001 logsage \
    && mkdir -p /app/models /app/.chroma \
    && chown -R logsage /app/.chroma
USER logsage

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

ENTRYPOINT ["logsage-entrypoint"]
CMD ["logsage", "serve", "--host", "0.0.0.0"]
