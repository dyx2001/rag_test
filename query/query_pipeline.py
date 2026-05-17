from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ingestion.config.config_loader import Config

from .llm_client import DeepSeekClient
from .multi_query import MultiQueryGenerator
from .rewrite import QueryRewriter

logger = logging.getLogger(__name__)


@dataclass
class QueryResult:
    """Result of query processing — all queries ready for retrieval."""

    original: str
    rewritten: str
    multi_queries: list[str] = field(default_factory=list)

    @property
    def all_queries(self) -> list[str]:
        """Return all queries (rewritten + multi) for batch retrieval."""
        return [self.rewritten] + self.multi_queries


class QueryPipeline:
    """Orchestrator for query rewrite + multi-query generation.

    Usage::

        config = load_config("ingestion/config/config.yaml")
        pipeline = QueryPipeline(config)
        result = pipeline.run("什么是P2P CDN？")

        for q in result.all_queries:
            hits = bm25.search(q)
            ...
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._client = DeepSeekClient(config)
        self._rewriter = QueryRewriter(self._client)
        self._multi_gen = MultiQueryGenerator(
            self._client, num_queries=config.query_multi_num
        )

    def run(self, query: str) -> QueryResult:
        """Process *query* through rewrite and multi-query generation.

        Returns a ``QueryResult`` containing the original, rewritten, and
        multi-angle queries.
        """
        # Step 1 — Rewrite
        if self._config.query_rewrite_enabled:
            logger.info("Rewriting query: %r", query)
            rewritten = self._rewriter.rewrite(query)
        else:
            rewritten = query

        # Step 2 — Multi-query generation
        if self._config.query_multi_enabled:
            logger.info("Generating %d multi-queries …", self._config.query_multi_num)
            multi_queries = self._multi_gen.generate(query, rewritten)
        else:
            multi_queries = []

        return QueryResult(
            original=query,
            rewritten=rewritten,
            multi_queries=multi_queries,
        )
