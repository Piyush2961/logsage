"""Hybrid retrieval: vector search + BM25, merged with Reciprocal Rank Fusion.

RRF scores each document by ``sum(1 / (k + rank))`` over the rankings it appears in.
It uses only ranks, so the two very different score scales (cosine vs BM25) never
need to be calibrated against each other.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from logsage.models import Incident
from logsage.retrieval.bm25 import BM25Index
from logsage.retrieval.vector_store import IncidentStore

Mode = Literal["hybrid", "vector", "bm25"]
MODES: tuple[str, ...] = get_args(Mode)
DEFAULT_RRF_K = 60
DEFAULT_CANDIDATES = 20


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], *, k: int = DEFAULT_RRF_K
) -> list[tuple[str, float]]:
    """Fuse ranked id lists (best first) into ``(id, score)`` pairs, best first.

    Ties are broken by id so results are deterministic.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(dict.fromkeys(ranking), start=1):  # drop duplicates
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


@dataclass(frozen=True)
class SearchHit:
    incident: Incident
    score: float  # RRF score in hybrid mode; cosine or BM25 score in single modes
    vector_rank: int | None = None  # 1-based rank in the vector list, if it appeared
    bm25_rank: int | None = None
    similarity: float | None = None  # cosine similarity to the query, if known


class HybridRetriever:
    """Searches an :class:`IncidentStore` by vector, BM25, or both fused with RRF."""

    def __init__(
        self,
        store: IncidentStore,
        *,
        rrf_k: int = DEFAULT_RRF_K,
        candidates: int = DEFAULT_CANDIDATES,
    ) -> None:
        if rrf_k <= 0 or candidates <= 0:
            raise ValueError("rrf_k and candidates must be positive")
        self.store = store
        self.rrf_k = rrf_k
        self.candidates = candidates
        self._bm25: BM25Index | None = None

    def add(self, incidents: Sequence[Incident]) -> int:
        """Store incidents and invalidate the BM25 index."""
        n = self.store.upsert(incidents)
        self._bm25 = None
        return n

    def refresh(self) -> None:
        """Rebuild the BM25 index on next search (call after writing to the store directly)."""
        self._bm25 = None

    @property
    def bm25(self) -> BM25Index:
        if self._bm25 is None:
            self._bm25 = BM25Index(*self.store.documents())
        return self._bm25

    def search(self, query: str, k: int = 5, *, mode: Mode = "hybrid") -> list[SearchHit]:
        """Top ``k`` incidents for ``query`` (a log excerpt or free text)."""
        if k <= 0:
            raise ValueError("k must be positive")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not query.strip():
            return []
        pool = max(k, self.candidates)
        vec = self.store.query(query, pool) if mode != "bm25" else []
        kw = self.bm25.search(query, pool) if mode != "vector" else []

        vec_rank = {doc_id: r for r, (doc_id, _) in enumerate(vec, start=1)}
        kw_rank = {doc_id: r for r, (doc_id, _) in enumerate(kw, start=1)}
        sims = dict(vec)
        if mode == "hybrid":
            fused = reciprocal_rank_fusion([[i for i, _ in vec], [i for i, _ in kw]], k=self.rrf_k)
        else:
            fused = vec if mode == "vector" else kw
        top = fused[:k]

        incidents = {inc.incident_id: inc for inc in self.store.get([i for i, _ in top])}
        return [
            SearchHit(
                incident=incidents[doc_id],
                score=score,
                vector_rank=vec_rank.get(doc_id),
                bm25_rank=kw_rank.get(doc_id),
                similarity=sims.get(doc_id),
            )
            for doc_id, score in top
            if doc_id in incidents
        ]
