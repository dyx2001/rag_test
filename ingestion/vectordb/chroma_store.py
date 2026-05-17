"""ChromaDB wrapper for vector storage and similarity search."""

from __future__ import annotations

import logging
from typing import Any

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)


class ChromaStore:
    """Thin wrapper around ChromaDB for chunk vector storage.

    Supports:
    - Persistent storage on disk.
    - Batch upsert with embeddings + metadata.
    - Cosine similarity search.
    - Metadata filtering.
    """

    def __init__(
        self,
        collection_name: str = "rag_chunks",
        persist_dir: str = "data/chroma",
    ) -> None:
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaDB ready: collection='%s', count=%d",
            collection_name,
            self._collection.count(),
        )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def upsert_chunks(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        contents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Insert or update chunks in one batch."""
        # ChromaDB only accepts str/int/float/bool metadata values.
        safe_metadatas = [_sanitize_meta(m) for m in metadatas]

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=contents,
            metadatas=safe_metadatas,
        )
        logger.info("Upserted %d chunk(s) into ChromaDB.", len(ids))

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Cosine similarity search, optionally filtered by *where* metadata."""
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)

        return _format_results(results)

    def hybrid_search(
        self,
        query_embedding: list[float],
        bm25_results: list[tuple[str, float]],
        top_k: int = 10,
        alpha: float = 0.5,
    ) -> list[dict[str, Any]]:
        """Combine vector + BM25 scores with weighted RRF.

        ``alpha`` controls the vector-vs-BM25 weight:
        - 1.0 = vector only
        - 0.0 = BM25 only
        - 0.5 = equal weight
        """
        # Get vector results with extra candidates for re-ranking.
        vector_results = self.search(query_embedding, top_k=max(top_k * 2, 20))

        # Build score maps.
        v_scores: dict[str, float] = {
            r["id"]: r["distance"] for r in vector_results
        }
        b_scores: dict[str, float] = {
            doc_id: score for doc_id, score in bm25_results
        }

        # Normalize to [0, 1].
        v_scores = _minmax_norm(v_scores)
        b_scores = _minmax_norm(b_scores)

        # Merge.
        all_ids = set(v_scores) | set(b_scores)
        merged: list[tuple[str, float]] = []
        for doc_id in all_ids:
            vs = v_scores.get(doc_id, 0.0)
            bs = b_scores.get(doc_id, 0.0)
            merged.append((doc_id, alpha * vs + (1 - alpha) * bs))

        merged.sort(key=lambda x: x[1], reverse=True)
        top_ids = [m[0] for m in merged[:top_k]]

        # Fetch full metadata from Chroma.
        if top_ids:
            fetched = self._collection.get(ids=top_ids)
            return _format_get_results(fetched)
        return []

    def count(self) -> int:
        return self._collection.count()


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _sanitize_meta(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """ChromaDB only supports str, int, float, bool values."""
    safe: dict[str, str | int | float | bool] = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            safe[k] = v
        elif isinstance(v, list):
            safe[k] = ", ".join(str(x) for x in v)
        elif v is None:
            continue
        else:
            safe[k] = str(v)
    return safe


def _format_results(results: dict) -> list[dict[str, Any]]:
    """Flatten Chroma query response into a list of dicts."""
    formatted: list[dict[str, Any]] = []
    ids = results.get("ids", [[]])[0]
    distances = results.get("distances", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    for i in range(len(ids)):
        formatted.append(
            {
                "id": ids[i],
                "distance": distances[i] if i < len(distances) else None,
                "document": documents[i] if i < len(documents) else None,
                "metadata": metadatas[i] if i < len(metadatas) else None,
            }
        )
    return formatted


def _format_get_results(results: dict) -> list[dict[str, Any]]:
    """Flatten Chroma get response."""
    formatted: list[dict[str, Any]] = []
    ids = results.get("ids", [])
    documents = results.get("documents", [])
    metadatas = results.get("metadatas", [])

    for i in range(len(ids)):
        formatted.append(
            {
                "id": ids[i],
                "document": documents[i] if i < len(documents) else None,
                "metadata": metadatas[i] if i < len(metadatas) else None,
            }
        )
    return formatted


def _minmax_norm(scores: dict[str, float]) -> dict[str, float]:
    """Normalize scores to [0, 1] range."""
    if not scores:
        return {}
    vals = list(scores.values())
    mn, mx = min(vals), max(vals)
    if mx == mn:
        return {k: 1.0 for k in scores}
    return {k: (v - mn) / (mx - mn) for k, v in scores.items()}
