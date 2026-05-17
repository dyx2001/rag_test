from __future__ import annotations

import logging
import time
from threading import BoundedSemaphore

from openai import OpenAI

from ingestion.config.config_loader import Config

logger = logging.getLogger(__name__)


class DeepSeekClient:
    """Unified DeepSeek LLM client with retry, rate-limiting, and config-driven setup."""

    def __init__(self, config: Config) -> None:
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.query_timeout,
        )
        self._model = config.model
        self._max_retries = config.query_max_retries
        self._limiter = BoundedSemaphore(config.query_max_concurrent)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.1) -> str:
        """Send a chat completion request with retry + rate limiting."""
        for attempt in range(1, self._max_retries + 1):
            try:
                def _invoke() -> str:
                    resp = self._client.chat.completions.create(
                        model=self._model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=temperature,
                    )
                    return resp.choices[0].message.content or ""

                with self._limiter:
                    result = _invoke()
                return result

            except Exception:
                logger.warning(
                    "DeepSeek call failed (attempt %d/%d)", attempt, self._max_retries
                )
                if attempt == self._max_retries:
                    raise
                time.sleep(2 ** attempt)

        raise RuntimeError("Unreachable")

    @property
    def model(self) -> str:
        return self._model
