"""ChromaDB wrapper that stores incidents with embeddings from our own ONNX embedder.

Chroma runs embedded (on-disk under ``LOGSAGE_CHROMA_DIR``). We pass vectors in
ourselves (``embedding_function=None``), so Chroma never downloads its default model,
and telemetry is off.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from logsage.config import Settings
from logsage.embeddings.onnx_embedder import Embedder
from logsage.models import Incident

_META_FIELDS = ("signature", "category", "root_cause", "fix", "excerpt")


def index_text(incident: Incident) -> str:
    """Text that is embedded and BM25-indexed for an incident.

    Signature and root cause come first so they survive the embedder's 256-token cut.
    """
    return f"{incident.signature}\n{incident.root_cause}\n{incident.excerpt}"


def _to_metadata(incident: Incident) -> dict[str, str]:
    meta = {f: str(getattr(incident, f)) for f in _META_FIELDS}
    # Chroma metadata values cannot be None.
    meta["resolved_at"] = incident.resolved_at.isoformat() if incident.resolved_at else ""
    return meta


def _from_metadata(incident_id: str, meta: Mapping[str, Any]) -> Incident:
    resolved = meta.get("resolved_at") or None
    return Incident.model_validate(
        {
            "incident_id": incident_id,
            **{f: meta[f] for f in _META_FIELDS},
            "resolved_at": datetime.fromisoformat(resolved) if resolved else None,
        }
    )


class IncidentStore:
    """Incidents in a Chroma collection (cosine space), searchable by vector."""

    def __init__(self, path: Path, collection: str, embedder: Embedder) -> None:
        self.embedder = embedder
        self._client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._name = collection
        self._collection = self._open()

    @classmethod
    def from_settings(cls, settings: Settings, embedder: Embedder) -> IncidentStore:
        return cls(settings.chroma_dir, settings.chroma_collection, embedder)

    def _open(self) -> Any:
        return self._client.get_or_create_collection(
            self._name,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedding_dim": self.embedder.dim},
        )

    def count(self) -> int:
        return int(self._collection.count())

    def upsert(self, incidents: Iterable[Incident]) -> int:
        """Insert or replace incidents by ``incident_id``; returns how many were written."""
        items = list(incidents)
        if not items:
            return 0
        docs = [index_text(i) for i in items]
        self._collection.upsert(
            ids=[i.incident_id for i in items],
            embeddings=self.embedder.embed(docs).tolist(),
            documents=docs,
            metadatas=[_to_metadata(i) for i in items],
        )
        return len(items)

    def reset(self) -> None:
        """Delete every incident (drops and recreates the collection)."""
        self._client.delete_collection(self._name)
        self._collection = self._open()

    def documents(self) -> tuple[list[str], list[str]]:
        """All ``(ids, index texts)``, used to build the BM25 index."""
        got = self._collection.get(include=["documents"])
        return list(got["ids"]), [d or "" for d in got["documents"] or []]

    def get(self, ids: Sequence[str]) -> list[Incident]:
        """Incidents for ``ids``, in the given order; unknown ids are skipped."""
        if not ids:
            return []
        got = self._collection.get(ids=list(ids), include=["metadatas"])
        by_id = {
            i: _from_metadata(i, m) for i, m in zip(got["ids"], got["metadatas"] or [], strict=True)
        }
        return [by_id[i] for i in ids if i in by_id]

    def find_by_signature(self, signature: str) -> list[Incident]:
        """Incidents whose signature equals ``signature`` exactly, sorted by id."""
        got = self._collection.get(where={"signature": signature}, include=["metadatas"])
        pairs = zip(got["ids"], got["metadatas"] or [], strict=True)
        return sorted((_from_metadata(i, m) for i, m in pairs), key=lambda x: x.incident_id)

    def all(self) -> list[Incident]:
        got = self._collection.get(include=["metadatas"])
        pairs = zip(got["ids"], got["metadatas"] or [], strict=True)
        return sorted((_from_metadata(i, m) for i, m in pairs), key=lambda x: x.incident_id)

    def query(self, text: str, k: int) -> list[tuple[str, float]]:
        """Top ``k`` ``(id, cosine similarity)`` pairs for ``text``, best first."""
        if k <= 0:
            raise ValueError("k must be positive")
        n = min(k, self.count())
        if n == 0:
            return []
        res = self._collection.query(
            query_embeddings=self.embedder.embed([text]).tolist(),
            n_results=n,
            include=["distances"],
        )
        # Chroma's cosine distance is 1 - cosine similarity.
        return [
            (i, 1.0 - float(d)) for i, d in zip(res["ids"][0], res["distances"][0], strict=True)
        ]
