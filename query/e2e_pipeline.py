"""End-to-end pipeline: Rewrite → Multi-Query → Retrieval → Record.

Connects the query processing and hybrid retrieval modules into a single
pipeline, saving the complete trace to query/data/{query_id}.json.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ingestion.config.config_loader import Config

from .generate import AnswerGenerator
from .query_pipeline import QueryPipeline
from .rerank import Reranker
from .retrieval.retriever_pipeline import RetrieverPipeline

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class E2ERecord:
    """Complete trace of one query through the full pipeline."""

    query_id: str
    query: str
    query_rewrite: str
    multi_query: list[str] = field(default_factory=list)
    retrieval_chunks: list[dict[str, Any]] = field(default_factory=list)
    rerank_chunks: list[dict[str, Any]] = field(default_factory=list)
    answer: str = ""
    timestamp: str = ""
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class E2EPipeline:
    """End-to-end RAG query pipeline.

    Usage::

        config = load_config("ingestion/config/config.yaml")
        e2e = E2EPipeline(config)
        record = e2e.run("什么是P2P CDN？")
        # → query/data/20260516_190000_a1b2c3d4.json
    """

    def __init__(
        self,
        config: Config,
        *,
        data_dir: str | Path = "query/data",
        ingestion_dir: str | Path = "ingestion",
    ) -> None:
        self._config = config
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)

        self._qp = QueryPipeline(config)
        self._rp = RetrieverPipeline(config, ingestion_dir=ingestion_dir)
        self._reranker = Reranker(config) if config.rerank_enabled else None
        self._generator = AnswerGenerator(config) if config.generate_enabled else None

        logger.info("E2E pipeline initialized — data dir: %s, rerank: %s",
                     self._data_dir,
                     f"{self._reranker.model} (top_k={self._reranker.top_k})" if self._reranker else "disabled")

    def run(self, query: str) -> E2ERecord:
        """Run the full pipeline and return the record (also saved to disk)."""
        t0 = time.perf_counter()
        now = datetime.now(timezone.utc)
        query_id = _generate_query_id(query, now)

        logger.info("E2E [%s] Starting pipeline for: %r", query_id, query)

        # ── Step 1: Query Processing ───────────────────────────────
        qr = self._qp.run(query)

        # ── Step 2: Retrieval ──────────────────────────────────────
        retrieval_queries = qr.all_queries
        logger.info(
            "E2E [%s] Retrieving with %d queries …", query_id, len(retrieval_queries)
        )
        docs = self._rp.retrieve(retrieval_queries)

        # ── Step 3: Rerank (optional) ──────────────────────────────
        rerank_results: list[dict[str, Any]] = []
        if self._reranker and docs:
            logger.info("E2E [%s] Reranking %d documents …", query_id, len(docs))
            doc_texts = [d.content for d in docs]
            raw_results = self._reranker.rerank(qr.rewritten, doc_texts)
            # Merge rerank scores back with full chunk info.
            for r in raw_results:
                idx = r["index"]
                if 0 <= idx < len(docs):
                    chunk_dict = _doc_to_dict(docs[idx])
                    chunk_dict["rerank_score"] = r["score"]
                    chunk_dict["rerank_index"] = r["index"]
                    rerank_results.append(chunk_dict)

        # ── Step 4: Generate answer (optional) ────────────────────────
        answer = ""
        if self._generator:
            answer_chunks = rerank_results if rerank_results else [_doc_to_dict(d) for d in docs]
            answer = self._generator.generate(qr.original, answer_chunks)

        # ── Step 5: Build record ───────────────────────────────────
        elapsed = (time.perf_counter() - t0) * 1000

        record = E2ERecord(
            query_id=query_id,
            query=qr.original,
            query_rewrite=qr.rewritten,
            multi_query=qr.multi_queries,
            retrieval_chunks=[_doc_to_dict(d) for d in docs],
            rerank_chunks=rerank_results,
            answer=answer,
            timestamp=now.isoformat(),
            elapsed_ms=round(elapsed, 1),
        )

        # ── Step 4: Save to disk ───────────────────────────────────
        self._save(record)

        logger.info(
            "E2E [%s] Complete — %d chunks in %.0f ms",
            query_id,
            len(record.retrieval_chunks),
            elapsed,
        )
        return record

    def _save(self, record: E2ERecord) -> None:
        path = self._data_dir / f"{record.query_id}.json"
        data = record.to_dict()
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("E2E [%s] Record saved → %s", record.query_id, path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _generate_query_id(query: str, now: datetime) -> str:
    """Generate a unique query_id: YYYYMMDD_HHMMSS_<8-char hash>."""
    ts = now.strftime("%Y%m%d_%H%M%S")
    # Short hash from (timestamp_ns + query) for uniqueness.
    raw = f"{now.timestamp()}_{query}"
    short_hash = hashlib.sha256(raw.encode()).hexdigest()[:8]
    return f"{ts}_{short_hash}"


def _doc_to_dict(doc: Any) -> dict[str, Any]:
    """Convert a ScoredDoc (or compatible object) to a plain dict."""
    return {
        "chunk_id": doc.chunk_id,
        "score": doc.score,
        "content": doc.content,
        "metadata": dict(doc.metadata) if doc.metadata else {},
        "bm25_rank": doc.bm25_rank,
        "vector_rank": doc.vector_rank,
        "query_count": doc.query_count,
    }
