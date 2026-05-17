"""Orchestrator: chunks → embeddings → BM25 index + ChromaDB."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from tqdm import tqdm

from config.config_loader import Config
from index.bm25 import BM25Index
from index.bm25_storage import load_bm25, save_bm25
from vectordb.chroma_store import ChromaStore
from .ali_embedder import AliEmbedder
from .embedder import BaseEmbedder

logger = logging.getLogger(__name__)


class EmbeddingPipeline:
    """Full embedding pipeline: index chunks into BM25 + ChromaDB.

    1. Build / load BM25 inverted index, persist to disk.
    2. Compute embeddings (with cache) and upsert into ChromaDB.
    3. Log cost summary.
    """

    def __init__(
        self,
        embedder: BaseEmbedder,
        config: Config,
        *,
        max_workers: int = 4,
    ) -> None:
        self._embedder = embedder
        self._config = config
        self._max_workers = max_workers

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        chunks: list[Any],
        *,
        bm25_path: str | None = None,
        chroma_collection: str = "rag_chunks",
        chroma_persist_dir: str = "data/chroma",
    ) -> dict[str, Any]:
        """Index *chunks* and return a summary dict.

        Returns:
            ``{"bm25": BM25Index, "chroma_store": ChromaStore, "chunk_count": int}``
        """
        if not chunks:
            logger.warning("No chunks to index.")
            return {"bm25": None, "chroma_store": None, "chunk_count": 0}

        logger.info("Indexing %d chunk(s) …", len(chunks))

        # ---- Stage 1: BM25 -----------------------------------------------
        bm25 = self._build_bm25(chunks, bm25_path)

        # ---- Stage 2: Vector embedding + ChromaDB -----------------------
        chroma_store = self._build_chroma(
            chunks, chroma_collection, chroma_persist_dir
        )

        # ---- Cost summary ------------------------------------------------
        if hasattr(self._embedder, "log_cost"):
            self._embedder.log_cost()  # type: ignore[union-attr]

        logger.info("Embedding pipeline complete — %d chunk(s) indexed.", len(chunks))
        return {
            "bm25": bm25,
            "chroma_store": chroma_store,
            "chunk_count": len(chunks),
        }

    # ------------------------------------------------------------------
    # BM25
    # ------------------------------------------------------------------

    def _build_bm25(
        self, chunks: list[Any], bm25_path: str | None
    ) -> BM25Index:
        bm25 = BM25Index()
        contents = [c.content for c in chunks]
        doc_ids = [c.id for c in chunks]
        bm25.index(contents, doc_ids)

        if bm25_path:
            save_bm25(bm25, bm25_path)

        return bm25

    # ------------------------------------------------------------------
    # ChromaDB
    # ------------------------------------------------------------------

    def _build_chroma(
        self,
        chunks: list[Any],
        collection_name: str,
        persist_dir: str,
    ) -> ChromaStore:
        store = ChromaStore(
            collection_name=collection_name,
            persist_dir=persist_dir,
        )

        # Compute embeddings.
        contents = [c.content for c in chunks]
        logger.info("Computing embeddings for %d chunk(s) …", len(contents))

        embeddings = self._embedder.embed(contents)

        ids = [c.id for c in chunks]
        metadatas = [_required_meta(c.metadata) for c in chunks]

        store.upsert_chunks(
            ids=ids,
            embeddings=embeddings,
            contents=contents,
            metadatas=metadatas,
        )

        return store


# ----------------------------------------------------------------------
# Metadata filter — only keep fields ChromaDB can use for filtering
# ----------------------------------------------------------------------


def _required_meta(meta: dict) -> dict:
    return {
        "doc_id": meta.get("doc_id", ""),
        "source": meta.get("source", ""),
        "chunk_index": meta.get("chunk_index", 0),
        "section": meta.get("section", ""),
        "subsection": meta.get("subsection", ""),
        "token_count": meta.get("token_count", 0),
        "summary": meta.get("summary", ""),
        "keywords": meta.get("keywords", ""),
        "context": meta.get("context", ""),
    }
