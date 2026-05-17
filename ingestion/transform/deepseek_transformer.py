from __future__ import annotations

import json
import logging
import re
from typing import Any

from openai import OpenAI

from config.config_loader import Config
from .base_transformer import BaseTransformer
from .cache import TransformCache
from .prompt_templates import (
    build_context_prompt,
    build_keywords_prompt,
    build_summary_prompt,
)
from .rate_limiter import RateLimiter

logger = logging.getLogger(__name__)


class DeepSeekTransformer(BaseTransformer):
    """Chunk enhancer backed by the DeepSeek API (OpenAI-compatible).

    All three enhancement results (summary, keywords, context) for a single
    chunk are cached together — one cache file per chunk, regardless of
    document.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
        )
        self._model = config.model
        self._max_retries = config.max_retries

        self._cache = TransformCache(config.cache_dir) if config.enable_cache else None
        self._limiter = RateLimiter(max_concurrent=config.max_concurrent)

    @property
    def name(self) -> str:
        return f"deepseek({self._model})"

    # ==================================================================
    # Batch enhancement (preferred entry point)
    # ==================================================================

    def enhance_chunk(self, chunk: Any, full_doc: str) -> None:
        """Enhance *chunk.metadata* in-place with summary, keywords, context.

        Checks the aggregate cache first — if all three results are cached
        for this chunk_id, no API calls are made.
        """
        chunk_id = chunk.id
        chunk_dict = {
            "id": chunk.id,
            "content": chunk.content,
            "metadata": dict(chunk.metadata),
        }

        # --- cache hit (all three) ---
        if self._cache:
            cached = self._cache.get_all(chunk_id)
            if cached is not None:
                self._apply_cached(chunk, cached)
                return

        # --- cache miss — call LLM for enabled tasks ---
        results: dict[str, Any] = {}

        if self._config.summary_enabled:
            results["summary"] = self.generate_summary(chunk.content, full_doc)

        if self._config.keywords_enabled:
            results["keywords"] = self.generate_keywords(chunk.content)

        if self._config.context_enabled:
            results["context"] = self.generate_context(chunk_dict, full_doc)

        # --- persist results into chunk metadata ---
        chunk.metadata.update(results)

        # --- store in aggregate cache ---
        if self._cache:
            # Serialize keywords list to JSON for storage.
            cache_record = dict(results)
            if "keywords" in cache_record:
                cache_record["keywords"] = json.dumps(
                    cache_record["keywords"], ensure_ascii=False
                )
            self._cache.set_all(chunk_id, cache_record)

    @staticmethod
    def _apply_cached(chunk: Any, cached: dict) -> None:
        """Write cached enhancement results back into chunk metadata."""
        if "summary" in cached:
            chunk.metadata["summary"] = cached["summary"]
        if "keywords" in cached:
            kw = cached["keywords"]
            chunk.metadata["keywords"] = json.loads(kw) if isinstance(kw, str) else kw
        if "context" in cached:
            chunk.metadata["context"] = cached["context"]

    # ==================================================================
    # LLM call
    # ==================================================================

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        for attempt in range(1, self._max_retries + 1):
            try:

                def _invoke() -> str:
                    resp = self._client.chat.completions.create(
                        model=self._model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=0.1,
                    )
                    return resp.choices[0].message.content or ""

                result = self._limiter.call(_invoke)
                return result

            except Exception:
                logger.warning(
                    "LLM call failed (attempt %d/%d)", attempt, self._max_retries
                )
                if attempt == self._max_retries:
                    raise

        raise RuntimeError("Unreachable")

    # ==================================================================
    # Individual task implementations
    # ==================================================================

    def generate_summary(self, chunk_content: str, full_doc: str) -> str:
        sys_prompt, user_prompt = build_summary_prompt(
            chunk_content,
            full_doc,
            min_chars=self._config.summary_min_chars,
            max_chars=self._config.summary_max_chars,
        )
        return self._call_llm(sys_prompt, user_prompt).strip()

    def generate_keywords(self, chunk_content: str) -> list[str]:
        sys_prompt, user_prompt = build_keywords_prompt(
            chunk_content,
            min_count=self._config.keywords_min,
            max_count=self._config.keywords_max,
        )
        raw = self._call_llm(sys_prompt, user_prompt).strip()
        return _parse_json_array(raw)

    def generate_context(self, chunk: dict[str, Any], full_doc: str) -> str:
        meta = chunk.get("metadata", {})
        sys_prompt, user_prompt = build_context_prompt(
            chunk["content"],
            full_doc,
            heading_path=meta.get("heading_path", []),
            section=meta.get("section", ""),
        )
        return self._call_llm(sys_prompt, user_prompt).strip()


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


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
    logger.warning("Failed to parse keywords JSON, returning raw split.")
    return [s.strip().strip("\"'") for s in raw.split(",") if s.strip()]
