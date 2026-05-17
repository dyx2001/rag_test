"""RRF (Reciprocal Rank Fusion) — fuse BM25 + Vector results for a single query.

Formula:
    RRF_score(d) = Σ 1 / (k + rank_i)

where *k* is a smoothing constant (default 60) and *rank_i* is the 1-indexed
rank of document *d* in the i-th result list.
"""

from __future__ import annotations

import logging

from .bm25_retriever import ScoredDoc

logger = logging.getLogger(__name__)


def rrf_fuse(
    bm25_docs: list[ScoredDoc],
    vector_docs: list[ScoredDoc],
    *,
    k: int = 60,
    top_n: int = 10,
) -> list[ScoredDoc]:
    """Fuse BM25 and vector results via RRF, return top-N ScoredDocs.

    Each input list is assumed to be already ranked (best first).

    Returns a single merged list sorted by descending RRF score. Documents
    that appear in only one list still get a contribution from that list.
    """
    rrf_scores: dict[str, float] = {}
    bm25_rank_map: dict[str, int] = {}
    vector_rank_map: dict[str, int] = {}

    # BM25 contribution
    for rank, doc in enumerate(bm25_docs, start=1):
        rrf = 1.0 / (k + rank)
        rrf_scores[doc.chunk_id] = rrf_scores.get(doc.chunk_id, 0.0) + rrf
        bm25_rank_map[doc.chunk_id] = rank

    # Vector contribution
    for rank, doc in enumerate(vector_docs, start=1):
        rrf = 1.0 / (k + rank)
        rrf_scores[doc.chunk_id] = rrf_scores.get(doc.chunk_id, 0.0) + rrf
        vector_rank_map[doc.chunk_id] = rank

    # Sort by RRF score descending
    sorted_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]

    # Build result docs, merging metadata from both sources
    docs_by_id: dict[str, ScoredDoc] = {}
    for doc in bm25_docs + vector_docs:
        if doc.chunk_id not in docs_by_id:
            docs_by_id[doc.chunk_id] = doc
        else:
            existing = docs_by_id[doc.chunk_id]
            # Prefer metadata/content from vector (richer)
            if doc.content:
                existing.content = doc.content
            if doc.metadata:
                existing.metadata = doc.metadata

    results: list[ScoredDoc] = []
    for chunk_id, rrf_score in sorted_ids:
        doc = docs_by_id.get(chunk_id, ScoredDoc(chunk_id=chunk_id, score=rrf_score))
        doc.score = rrf_score
        doc.bm25_rank = bm25_rank_map.get(chunk_id)
        doc.vector_rank = vector_rank_map.get(chunk_id)
        results.append(doc)

    logger.debug(
        "RRF fused: %d BM25 + %d Vector → %d results (k=%d)",
        len(bm25_docs),
        len(vector_docs),
        len(results),
        k,
    )
    return results
