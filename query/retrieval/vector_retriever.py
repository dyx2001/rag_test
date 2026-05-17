from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ingestion.config.config_loader import Config
from ingestion.embedding.ali_embedder import AliEmbedder
from ingestion.vectordb.chroma_store import ChromaStore

from .bm25_retriever import ScoredDoc

logger = logging.getLogger(__name__)


class VectorRetriever:
    """Retrieve chunks using embedding similarity via ChromaDB."""

    def __init__(self, config: Config, *, base_dir: str | Path | None = None) -> None:
        self._embedder = AliEmbedder(config)

        chroma_dir = Path(config.chroma_persist_dir)
        if base_dir and not chroma_dir.is_absolute():
            chroma_dir = Path(base_dir) / chroma_dir

        self._chroma = ChromaStore(
            collection_name=config.chroma_collection_name,
            persist_dir=str(chroma_dir),
        )
        logger.info(
            "Vector retriever ready: embedder=%s, collection='%s'",
            self._embedder.name,
            config.chroma_collection_name,
        )

    def search(self, query: str, top_k: int = 10) -> list[ScoredDoc]:
        """Embed *query* and return top-k ScoredDocs from ChromaDB."""
        if not query.strip():
            return []

        embedding = self._embedder.embed_single(query)
        hits = self._chroma.search(query_embedding=embedding, top_k=top_k)

        results: list[ScoredDoc] = []
        for hit in hits:
            results.append(
                ScoredDoc(
                    chunk_id=hit["id"],
                    score=hit.get("distance", 0.0),
                    content=hit.get("document", ""),
                    metadata=hit.get("metadata") or {},
                )
            )
        return results

    def embed_query(self, query: str) -> list[float]:
        """Expose single-query embedding for external use."""
        return self._embedder.embed_single(query)

    @property
    def embedder_name(self) -> str:
        return self._embedder.name
