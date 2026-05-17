from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ingestion.index.bm25 import BM25Index
from ingestion.index.bm25_storage import load_bm25

logger = logging.getLogger(__name__)


@dataclass
class ScoredDoc:
    """A single retrieved document / chunk with its score and provenance."""

    chunk_id: str
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    query_count: int = 0  # how many queries retrieved this doc
    content: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class BM25Retriever:
    """Retrieve chunks using the pre-built BM25 inverted index."""

    def __init__(self, index_path: str | Path, *, base_dir: str | Path | None = None) -> None:
        self._index_path = Path(index_path)
        if base_dir and not self._index_path.is_absolute():
            self._index_path = Path(base_dir) / self._index_path
        self._index: BM25Index | None = None

    def _ensure_loaded(self) -> BM25Index:
        if self._index is None:
            path = str(self._index_path)
            self._index = load_bm25(path)
            if self._index is None:
                raise FileNotFoundError(f"BM25 index not found: {path}")
            logger.info("BM25 retriever loaded index from %s", path)
        return self._index

    def search(self, query: str, top_k: int = 10) -> list[ScoredDoc]:
        """Return top-k ScoredDocs from BM25."""
        idx = self._ensure_loaded()
        hits = idx.search(query, top_k=top_k)
        return [
            ScoredDoc(chunk_id=doc_id, score=score)
            for doc_id, score in hits
        ]

    @property
    def is_loaded(self) -> bool:
        return self._index is not None
