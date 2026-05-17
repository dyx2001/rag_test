from __future__ import annotations

from typing import Any


class Chunk:
    """A text chunk with stable ID, embedding-ready content, and rich metadata.

    Designed for:
    - Embedding: ``content`` includes structural context (heading breadcrumbs).
    - Retrieval: ``metadata`` supports filtering by source / section / page.
    - Rerank: structural fields (section / subsection) aid relevance scoring.
    - Traceability: ``offset_start`` / ``offset_end`` point back to source.
    - Dedup: ``id`` is a SHA256 hash — same content → same ID.
    """

    __slots__ = ("id", "content", "metadata")

    def __init__(self, id: str, content: str, metadata: dict[str, Any]) -> None:
        self.id: str = id
        self.content: str = content
        self.metadata: dict[str, Any] = metadata

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata,
        }
