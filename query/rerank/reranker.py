"""Reranker using Alibaba dashscope TextReRank API (gte-rerank-v2).

Calls the REST API directly to avoid SDK dependency conflicts.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import requests

from ingestion.config.config_loader import Config

logger = logging.getLogger(__name__)

_RERANK_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
)


class Reranker:
    """Re-rank retrieval results using Alibaba gte-rerank-v2.

    Usage::

        reranker = Reranker(config)
        reranked = reranker.rerank(
            query="P2P CDN的工作原理",
            documents=[chunk["content"] for chunk in retrieval_chunks],
        )
        # → list of {"index": int, "score": float}
    """

    def __init__(self, config: Config) -> None:
        self._api_key = config.ali_api_key
        self._model = config.rerank_model
        self._top_k = config.rerank_top_k
        self._max_retries = 3
        logger.info("Reranker ready: model=%s, top_k=%d", self._model, self._top_k)

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Re-rank *documents* against *query*.

        Args:
            query: The search query (use the rewritten query).
            documents: List of document/chunk texts to re-rank.
            top_k: Override the default top_k.

        Returns:
            List of dicts with ``index``, ``score``.
        """
        if not documents:
            logger.warning("Reranker called with empty documents.")
            return []

        n = top_k if top_k is not None else self._top_k
        n = min(n, len(documents))

        logger.info("Reranking %d documents (top %d) …", len(documents), n)

        payload = {
            "model": self._model,
            "input": {
                "query": query,
                "documents": documents,
            },
            "parameters": {
                "top_n": n,
                "return_documents": False,
            },
        }

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        for attempt in range(1, self._max_retries + 1):
            try:
                resp = requests.post(
                    _RERANK_URL,
                    headers=headers,
                    json=payload,
                    timeout=30,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    results: list[dict[str, Any]] = []
                    for item in data.get("output", {}).get("results", []):
                        results.append({
                            "index": item.get("index", 0),
                            "score": item.get("relevance_score", 0.0),
                        })
                    logger.info(
                        "Rerank complete: %d results, top score=%.4f",
                        len(results),
                        results[0]["score"] if results else 0.0,
                    )
                    return results
                else:
                    logger.warning(
                        "Rerank API returned %d (attempt %d/%d): %s",
                        resp.status_code,
                        attempt,
                        self._max_retries,
                        resp.text[:200],
                    )
            except Exception:
                logger.warning(
                    "Rerank API call failed (attempt %d/%d)", attempt, self._max_retries
                )
                if attempt < self._max_retries:
                    time.sleep(2 ** attempt)

        logger.error("Rerank API failed after %d attempts.", self._max_retries)
        return []

    @property
    def model(self) -> str:
        return self._model

    @property
    def top_k(self) -> int:
        return self._top_k
