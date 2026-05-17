from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from tqdm import tqdm

from config.config_loader import Config
from .base_transformer import BaseTransformer
from .deepseek_transformer import DeepSeekTransformer

logger = logging.getLogger(__name__)


class TransformPipeline:
    """Orchestrates chunk-by-chunk LLM enhancement.

    For each chunk (in parallel), generates:
        - summary  (50-100 char abstract)
        - keywords (3-8 keyword list)
        - context  (role of chunk within the document)

    Results are written back into each chunk's ``metadata`` dict in-place.
    """

    def __init__(
        self,
        transformer: BaseTransformer,
        config: Config,
        *,
        max_workers: int = 4,
    ) -> None:
        self._transformer = transformer
        self._config = config
        self._max_workers = max_workers

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, chunks: list[Any], full_doc: str) -> list[Any]:
        """Enhance *chunks* with LLM-generated metadata.

        Args:
            chunks: List of ``Chunk`` objects (with ``.id``, ``.content``, ``.metadata``).
            full_doc: Full document text for context-awareness.

        Returns:
            The same chunk objects with enriched ``.metadata``.
        """
        if not chunks:
            return chunks

        logger.info(
            "Enhancing %d chunk(s) with transformer '%s' …",
            len(chunks),
            self._transformer.name,
        )

        if self._max_workers <= 1:
            for chunk in tqdm(chunks, desc="Enhancing chunks", unit="chunk"):
                self._enhance_one(chunk, full_doc)
        else:
            self._run_parallel(chunks, full_doc)

        logger.info("Enhancement complete for %d chunk(s).", len(chunks))
        return chunks

    # ------------------------------------------------------------------
    # Single chunk
    # ------------------------------------------------------------------

    def _enhance_one(self, chunk: Any, full_doc: str) -> None:
        """Mutate *chunk.metadata* with summary, keywords, context.

        Uses ``enhance_chunk()`` (batch API with aggregate cache) when the
        transformer supports it; falls back to individual method calls.
        """
        try:
            if hasattr(self._transformer, "enhance_chunk"):
                self._transformer.enhance_chunk(chunk, full_doc)  # type: ignore[union-attr]
                return

            # Fallback: call individual task methods.
            chunk_dict = {
                "id": chunk.id,
                "content": chunk.content,
                "metadata": dict(chunk.metadata),
            }
            if self._config.summary_enabled:
                chunk.metadata["summary"] = self._transformer.generate_summary(
                    chunk.content, full_doc
                )
            if self._config.keywords_enabled:
                chunk.metadata["keywords"] = self._transformer.generate_keywords(
                    chunk.content
                )
            if self._config.context_enabled:
                chunk.metadata["context"] = self._transformer.generate_context(
                    chunk_dict, full_doc
                )
        except Exception:
            logger.exception(
                "Enhancement failed for chunk %s — continuing with partial metadata.",
                chunk.id,
            )

    # ------------------------------------------------------------------
    # Parallel
    # ------------------------------------------------------------------

    def _run_parallel(self, chunks: list[Any], full_doc: str) -> None:
        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {
                executor.submit(self._enhance_one, c, full_doc): c for c in chunks
            }
            with tqdm(
                total=len(futures), desc="Enhancing chunks", unit="chunk"
            ) as pbar:
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception:
                        logger.exception("Unhandled error during enhancement.")
                    finally:
                        pbar.update(1)


# ------------------------------------------------------------------
# Factory
# ------------------------------------------------------------------

_TRANSFORMER_REGISTRY: dict[str, type[BaseTransformer]] = {
    "deepseek": DeepSeekTransformer,
}


def get_transformer(name: str, config: Config) -> BaseTransformer:
    cls = _TRANSFORMER_REGISTRY.get(name)
    if cls is None:
        available = ", ".join(sorted(_TRANSFORMER_REGISTRY))
        raise ValueError(
            f"Unknown transformer '{name}'. Available: {available}"
        )
    return cls(config)
