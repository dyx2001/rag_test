"""Retriever Pipeline — orchestrates the full hybrid retrieval flow.

Flow:
    For each query:
        1. BM25 search → top_k_bm25
        2. Vector search → top_k_vector
        3. RRF fusion → top_n_per_query
    Multi-Query fusion → final top_k
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ingestion.config.config_loader import Config

from .bm25_retriever import BM25Retriever, ScoredDoc
from .multi_query_fusion import multi_query_fuse
from .rrf_fusion import rrf_fuse
from .vector_retriever import VectorRetriever

logger = logging.getLogger(__name__)


class RetrieverPipeline:
    """Full hybrid retrieval pipeline: BM25 + Vector + RRF + Multi-Query fusion.

    Usage::

        config = load_config("ingestion/config/config.yaml")
        pipeline = RetrieverPipeline(config)
        results = pipeline.retrieve(["什么是P2P CDN", "P2P CDN 工作原理", ...])

        for doc in results:
            print(doc.chunk_id, doc.score, doc.content[:100])
    """

    def __init__(self, config: Config, *, ingestion_dir: str | Path = "ingestion") -> None:
        self._config = config
        self._ingestion_dir = Path(ingestion_dir)

        # Tunable parameters
        self._top_k_bm25 = config.retrieval_top_k_bm25
        self._top_k_vector = config.retrieval_top_k_vector
        self._top_n_per_query = config.retrieval_top_n_per_query
        self._rrf_k = config.retrieval_rrf_k
        self._alpha = config.retrieval_alpha
        self._final_top_k = config.retrieval_final_top_k

        # Engines — lazy init for BM25, eager for vector
        self._bm25: BM25Retriever | None = None
        self._vector: VectorRetriever | None = None

        logger.info(
            "RetrieverPipeline configured: top_k_bm25=%d, top_k_vector=%d, "
            "top_n_per_query=%d, rrf_k=%d, alpha=%.2f, final_top_k=%d",
            self._top_k_bm25,
            self._top_k_vector,
            self._top_n_per_query,
            self._rrf_k,
            self._alpha,
            self._final_top_k,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(self, queries: list[str]) -> list[ScoredDoc]:
        """Run the full retrieval pipeline over *queries*.

        Returns the final top-k deduplicated, re-ranked ScoredDocs.
        """
        if not queries:
            logger.warning("No queries provided for retrieval.")
            return []

        logger.info("Starting hybrid retrieval for %d query/queries …", len(queries))

        # ── Per-query RRF fusion ──────────────────────────────────
        per_query_results: list[list[ScoredDoc]] = []

        for i, query in enumerate(queries):
            logger.info(
                "Query [%d/%d]: %r", i + 1, len(queries), query
            )

            # Step 1 — BM25
            bm25_docs = self._get_bm25().search(query, top_k=self._top_k_bm25)
            logger.info(
                "  BM25:     %d hits  (top-3: %s)",
                len(bm25_docs),
                _fmt_top_ids(bm25_docs, 3),
            )

            # Step 2 — Vector
            vector_docs = self._get_vector().search(query, top_k=self._top_k_vector)
            logger.info(
                "  Vector:   %d hits  (top-3: %s)",
                len(vector_docs),
                _fmt_top_ids(vector_docs, 3),
            )

            # Step 3 — RRF fusion
            fused = rrf_fuse(
                bm25_docs,
                vector_docs,
                k=self._rrf_k,
                top_n=self._top_n_per_query,
            )
            # Backfill content for BM25-only docs from ChromaDB.
            self._enrich_content(fused)
            logger.info(
                "  RRF fuse: %d docs  (top-3: %s)",
                len(fused),
                _fmt_top_ids(fused, 3),
            )
            per_query_results.append(fused)

        # ── Multi-query fusion ────────────────────────────────────
        if len(per_query_results) == 1:
            logger.info("Single query — skipping multi-query fusion.")
            final = per_query_results[0][: self._final_top_k]
        else:
            logger.info(
                "Multi-query fusion: %d query results → final top %d …",
                len(per_query_results),
                self._final_top_k,
            )
            final = multi_query_fuse(
                per_query_results,
                alpha=self._alpha,
                top_n=self._final_top_k,
            )

        logger.info(
            "Retrieval complete: %d final documents (from %d queries)",
            len(final),
            len(queries),
        )
        return final

    def retrieve_single(self, query: str) -> list[ScoredDoc]:
        """Convenience: retrieve for a single query (with RRF, no multi-query fusion)."""
        return self.retrieve([query])

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_bm25(self) -> BM25Retriever:
        if self._bm25 is None:
            self._bm25 = BM25Retriever(
                self._config.bm25_save_path,
                base_dir=self._ingestion_dir,
            )
        return self._bm25

    def _get_vector(self) -> VectorRetriever:
        if self._vector is None:
            self._vector = VectorRetriever(
                self._config,
                base_dir=self._ingestion_dir,
            )
        return self._vector

    def _enrich_content(self, docs: list[ScoredDoc]) -> None:
        """Backfill content/metadata for docs missing it (BM25-only hits)."""
        missing_ids = [d.chunk_id for d in docs if not d.content]
        if not missing_ids:
            return
        try:
            chroma = self._get_vector()._chroma
            fetched = chroma._collection.get(ids=missing_ids)
            if fetched and fetched.get("ids"):
                id_to_doc = {}
                for i, cid in enumerate(fetched["ids"]):
                    id_to_doc[cid] = {
                        "document": (fetched.get("documents") or [""])[i] if fetched.get("documents") else "",
                        "metadata": (fetched.get("metadatas") or [{}])[i] if fetched.get("metadatas") else {},
                    }
                for doc in docs:
                    if not doc.content and doc.chunk_id in id_to_doc:
                        doc.content = id_to_doc[doc.chunk_id]["document"]
                        doc.metadata = id_to_doc[doc.chunk_id]["metadata"]
        except Exception:
            logger.debug("Content enrichment skipped.", exc_info=True)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _fmt_top_ids(docs: list[ScoredDoc], n: int) -> str:
    short_ids = [f"{d.chunk_id[:12]}…" for d in docs[:n]]
    return "[" + ", ".join(short_ids) + "]"
