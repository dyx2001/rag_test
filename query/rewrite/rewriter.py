from __future__ import annotations

import logging

from ..llm_client import DeepSeekClient
from .prompt_templates import build_rewrite_prompt

logger = logging.getLogger(__name__)


class QueryRewriter:
    """Rewrite a user query to be more suitable for retrieval.

    Uses an LLM to expand implicit context, resolve ambiguity, and normalize
    informal expressions into precise retrieval-friendly text.
    """

    def __init__(self, client: DeepSeekClient) -> None:
        self._client = client

    def rewrite(self, query: str) -> str:
        """Rewrite *query* and return the improved version."""
        if not query.strip():
            logger.warning("Empty query passed to rewriter, returning as-is.")
            return query

        sys_prompt, user_prompt = build_rewrite_prompt(query)
        result = self._client.chat(sys_prompt, user_prompt, temperature=0.1)
        rewritten = result.strip()

        if not rewritten:
            logger.warning("Rewriter returned empty result, falling back to original query.")
            return query

        logger.debug("Query rewritten: %r → %r", query, rewritten)
        return rewritten
