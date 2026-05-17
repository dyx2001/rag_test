from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseTransformer(ABC):
    """Abstract base for LLM-powered chunk enhancement.

    Subclass and implement ``_call_llm()`` to plug in a different LLM backend
    (DeepSeek, OpenAI, anthropic, local vLLM, …).
    """

    @abstractmethod
    def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Send prompts to the LLM and return the raw response text."""
        ...

    # ------------------------------------------------------------------
    # Task-specific helpers (call _call_llm internally)
    # ------------------------------------------------------------------

    @abstractmethod
    def generate_summary(self, chunk_content: str, full_doc: str) -> str:
        ...

    @abstractmethod
    def generate_keywords(self, chunk_content: str) -> list[str]:
        ...

    @abstractmethod
    def generate_context(self, chunk: dict[str, Any], full_doc: str) -> str:
        ...

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name for this transformer (used in logs / CLI)."""
        ...
