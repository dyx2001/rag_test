from __future__ import annotations

from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    """Abstract base for embedding backends (Ali, OpenAI, local, …)."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return embeddings for *texts* (batch)."""
        ...

    @abstractmethod
    def embed_single(self, text: str) -> list[float]:
        """Return embedding for a single *text*."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...
