#!/bin/sh
# Seed the knowledge base on start (idempotent) when the embedder is mounted, then run the
# command. Seeding output goes to stderr so `docker run -i ... logsage mcp` keeps stdout clean
# for the MCP protocol.
set -e
if [ -f "${LOGSAGE_EMBEDDER_DIR:-models/all-MiniLM-L6-v2}/model.onnx" ]; then
    logsage seed >&2 || echo "logsage: seeding failed; continuing" >&2
else
    echo "logsage: no embedder mounted at ${LOGSAGE_EMBEDDER_DIR:-models/all-MiniLM-L6-v2}; retrieval disabled" >&2
fi
exec "$@"
