from __future__ import annotations

import json
import logging
import re

from ..llm_client import DeepSeekClient
from .prompt_templates import build_multi_query_prompt

logger = logging.getLogger(__name__)


class MultiQueryGenerator:
    """Generate multiple retrieval queries from different angles.

    Given an original query and its rewritten form, produces N diverse queries
    to improve recall in vector / BM25 retrieval.
    """

    def __init__(self, client: DeepSeekClient, num_queries: int = 4) -> None:
        self._client = client
        self._num_queries = num_queries

    def generate(self, original_query: str, rewritten_query: str) -> list[str]:
        """Generate *num_queries* variant queries."""
        if not original_query.strip():
            logger.warning("Empty query passed to multi-query generator.")
            return []

        sys_prompt, user_prompt = build_multi_query_prompt(
            original_query,
            rewritten_query,
            num_queries=self._num_queries,
        )
        raw = self._client.chat(sys_prompt, user_prompt, temperature=0.3).strip()
        results = _parse_json_array(raw)

        if not results:
            logger.warning(
                "Multi-query generator returned empty result, falling back to rewritten query."
            )
            return [rewritten_query]

        logger.debug("Generated %d multi-queries: %s", len(results), results)
        return results


def _parse_json_array(raw: str) -> list[str]:
    """Best-effort parse a JSON array from LLM output."""
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        result = json.loads(raw)
        if isinstance(result, list):
            return [str(item) for item in result]
    except json.JSONDecodeError:
        pass
    parts = re.findall(r'"([^"]+)"', raw)
    if parts:
        return parts
    logger.warning("Failed to parse multi-query JSON, returning raw split.")
    return [s.strip().strip("\"'") for s in raw.split(",") if s.strip()]
