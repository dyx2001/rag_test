"""Multi-Query Fusion — combine retrieval results from multiple queries.

Implements two fusion strategies:
1. **Weighted RRF**: Each query contributes its per-doc RRF score.
2. **Frequency Boost**: Documents retrieved by more queries get a bonus.

Final formula:
    final_score(d) = Σ query_rrf_score(d) + α × frequency(d)

where α controls the frequency-boost weight (default 0.3).
"""

from __future__ import annotations

import logging
from collections import Counter

from .bm25_retriever import ScoredDoc

logger = logging.getLogger(__name__)


def multi_query_fuse(
    per_query_results: list[list[ScoredDoc]],
    *,
    alpha: float = 0.3,
    top_n: int = 10,
) -> list[ScoredDoc]:
    """Fuse results from multiple queries into a single ranked list.

    Args:
        per_query_results: For each query, its ranked list of ScoredDocs
                           (already RRF-fused from BM25 + Vector).
        alpha: Frequency-boost coefficient. Higher = more weight on docs
               that appear across multiple queries.
        top_n: Number of final results to return.

    Returns:
        A single deduplicated, re-ranked list of ScoredDocs.
    """
    if not per_query_results:
        logger.warning("No query results to fuse.")
        return []

    if len(per_query_results) == 1:
        logger.debug("Single query — skipping multi-query fusion.")
        return per_query_results[0][:top_n]

    # --- Step 1: aggregate per-doc stats across queries ---
    doc_scores: dict[str, float] = {}       # accumulated RRF sum
    doc_query_count: Counter[str] = Counter()  # in how many queries
    doc_best: dict[str, ScoredDoc] = {}     # best metadata per doc

    for query_docs in per_query_results:
        for doc in query_docs:
            cid = doc.chunk_id
            doc_scores[cid] = doc_scores.get(cid, 0.0) + doc.score
            doc_query_count[cid] += 1

            if cid not in doc_best or doc.score > doc_best[cid].score:
                doc_best[cid] = doc

    # --- Step 2: compute final score with frequency boost ---
    # Normalize query counts to [0, 1] for consistent weighting.
    max_count = max(doc_query_count.values()) if doc_query_count else 1

    final: list[tuple[str, float]] = []
    for cid, score_sum in doc_scores.items():
        freq_boost = doc_query_count[cid] / max_count
        final_score = score_sum + alpha * freq_boost
        final.append((cid, final_score))

    final.sort(key=lambda x: x[1], reverse=True)
    top = final[:top_n]

    # --- Step 3: build result ScoredDocs ---
    results: list[ScoredDoc] = []
    for cid, final_score in top:
        best = doc_best.get(cid, ScoredDoc(chunk_id=cid, score=final_score))
        best.score = final_score
        best.query_count = doc_query_count[cid]
        results.append(best)

    logger.info(
        "Multi-query fusion: %d queries → %d unique docs → top %d (α=%.2f)",
        len(per_query_results),
        len(doc_scores),
        len(results),
        alpha,
    )
    return results
