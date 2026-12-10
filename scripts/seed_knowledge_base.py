"""Load the sample incidents into the knowledge base (same as ``logsage seed``).

Usage: uv run python scripts/seed_knowledge_base.py [--log-dir data/sample_logs] [--reset]
"""

from __future__ import annotations

import sys

from logsage.cli import app

if __name__ == "__main__":
    app(["seed", *sys.argv[1:]])
