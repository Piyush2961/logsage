"""BM25 keyword search over incidents.

Embeddings blur exact tokens (error codes, ports, function names); BM25 ranks them
precisely. The index lives in memory and is rebuilt from the vector store's documents,
so Chroma remains the single place incidents are stored.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

# Identifiers (snake_case kept whole) and bare numbers such as 6379, 137, 111.
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    ]
)


def tokenize(text: str) -> list[str]:
    """Lowercased tokens, plus the parts of camelCase and snake_case identifiers.

    ``ConnectionRefusedError`` yields ``connectionrefusederror``, ``connection``,
    ``refused`` and ``error``, so both the exact class name and plain words match.
    """
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text):
        low = tok.lower()
        if low in _STOPWORDS:
            continue
        out.append(low)
        parts = [p.lower() for piece in tok.split("_") for p in _CAMEL_RE.findall(piece)]
        if len(parts) > 1:
            out.extend(p for p in parts if p not in _STOPWORDS)
    return out


class BM25Index:
    """Okapi BM25 over a fixed set of ``(id, text)`` documents."""

    def __init__(
        self, ids: Sequence[str], texts: Sequence[str], *, k1: float = 1.5, b: float = 0.75
    ) -> None:
        if len(ids) != len(texts):
            raise ValueError("ids and texts must have the same length")
        self._ids = list(ids)
        corpus = [tokenize(t) for t in texts]
        # rank_bm25 divides by the corpus size, so an empty corpus gets no model.
        self._bm25 = BM25Okapi(corpus, k1=k1, b=b) if corpus else None

    def __len__(self) -> int:
        return len(self._ids)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Top ``k`` ``(id, score)`` pairs, best first; docs sharing no term are left out."""
        if k <= 0:
            raise ValueError("k must be positive")
        terms = tokenize(query)
        if self._bm25 is None or not terms:
            return []
        scores = self._bm25.get_scores(terms)
        ranked = sorted(
            ((i, float(s)) for i, s in zip(self._ids, scores, strict=True) if s > 0),
            key=lambda pair: (-pair[1], pair[0]),
        )
        return ranked[:k]
