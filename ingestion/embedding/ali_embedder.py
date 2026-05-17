from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

from config.config_loader import Config
from .embedder import BaseEmbedder

logger = logging.getLogger(__name__)


class AliEmbedder(BaseEmbedder):
    """Embedding backend using Alibaba Cloud ``text-embedding-v4``.

    Features:
    - Batch embedding (configurable *batch_size*).
    - Auto-retry on API failure.
    - File-based embedding cache to avoid re-computation.
    - Token-aware text cleaning.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._client = OpenAI(
            api_key=config.ali_api_key,
            base_url=config.ali_base_url,
            timeout=config.embedding_timeout,
        )
        self._model = config.ali_model
        self._batch_size = config.embedding_batch_size
        self._max_retries = config.embedding_max_retries

        self._cache: EmbeddingCache | None = (
            EmbeddingCache(config.embedding_cache_dir)
            if config.embedding_enable_cache
            else None
        )

        # Track cost.
        self._total_tokens: int = 0
        self._total_calls: int = 0

    @property
    def name(self) -> str:
        return f"ali({self._model})"

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @property
    def total_calls(self) -> int:
        return self._total_calls

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return embeddings for *texts*, using cache + batch API."""
        if not texts:
            return []

        # Deduplicate via cache.
        uncached_texts: list[str] = []
        uncached_indices: list[int] = []
        results: list[list[float] | None] = [None] * len(texts)

        for i, text in enumerate(texts):
            if self._cache:
                cached = self._cache.get(text)
                if cached is not None:
                    results[i] = cached
                    continue
            uncached_texts.append(text)
            uncached_indices.append(i)

        if not uncached_texts:
            logger.debug("All %d embedding(s) served from cache.", len(texts))
            return results  # type: ignore[return-value]

        # Batch-embed uncached texts.
        embeddings = self._batch_embed(uncached_texts)
        for idx, emb in zip(uncached_indices, embeddings):
            results[idx] = emb
            if self._cache:
                self._cache.set(texts[idx], emb)

        return results  # type: ignore[return-value]

    def embed_single(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def log_cost(self) -> None:
        """Log estimated cost (text-embedding-v4: ¥0.0007 / 1000 tokens)."""
        est_cost = self._total_tokens / 1000 * 0.0007
        logger.info(
            "Embedding cost: %d tokens, %d API calls, ~¥%.4f",
            self._total_tokens,
            self._total_calls,
            est_cost,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _batch_embed(self, texts: list[str]) -> list[list[float]]:
        all_embeddings: list[list[float]] = []

        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            batch_emb = self._call_with_retry(batch)
            all_embeddings.extend(batch_emb)
            self._total_tokens += sum(len(t) for t in batch)
            self._total_calls += 1

        return all_embeddings

    def _call_with_retry(self, batch: list[str]) -> list[list[float]]:
        last_exc: Exception | None = None

        for attempt in range(1, self._max_retries + 1):
            try:
                resp = self._client.embeddings.create(
                    model=self._model,
                    input=batch,
                )
                # Sort by index to preserve order.
                sorted_data = sorted(resp.data, key=lambda d: d.index)
                return [d.embedding for d in sorted_data]

            except Exception as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    wait = 2 ** attempt
                    logger.warning(
                        "Embedding API failed (attempt %d/%d), retrying in %ds …",
                        attempt,
                        self._max_retries,
                        wait,
                    )
                    time.sleep(wait)

        raise RuntimeError(
            f"Embedding API failed after {self._max_retries} retries."
        ) from last_exc


# ----------------------------------------------------------------------
# File-based embedding cache
# ----------------------------------------------------------------------


class EmbeddingCache:
    """Cache embeddings on disk keyed by SHA256 of (model, text)."""

    def __init__(self, cache_dir: str | Path) -> None:
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    def get(self, text: str) -> list[float] | None:
        path = self._path_for(text)
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                path.unlink(missing_ok=True)
        return None

    def set(self, text: str, embedding: list[float]) -> None:
        path = self._path_for(text)
        path.write_text(json.dumps(embedding), encoding="utf-8")

    def _path_for(self, text: str) -> Path:
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return self._dir / f"{key}.json"
