from __future__ import annotations

import logging

from .markdown_splitter import MarkdownSplitter
from .schema import Chunk
from .sliding_window import SlidingWindowChunker

logger = logging.getLogger(__name__)


class Chunker:
    """Orchestrates two-stage chunking: structural split → sliding window.

    Stage 1 — ``MarkdownSplitter``:
        Splits raw Markdown by heading hierarchy and paragraph boundaries,
        preserving character offsets and section/subsection metadata.

    Stage 2 — ``SlidingWindowChunker``:
        Applies a sliding window over the structural segments, producing
        chunks with stable SHA256 IDs and embedding-ready content.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
    ) -> None:
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

        self._structural_splitter = MarkdownSplitter()
        self._sliding_chunker = SlidingWindowChunker(
            chunk_size=chunk_size,
            overlap=chunk_overlap,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk(
        self,
        markdown_text: str,
        *,
        doc_id: str,
        source_file: str,
    ) -> list[Chunk]:
        """Split *markdown_text* into chunks for document *doc_id*."""
        if not markdown_text.strip():
            logger.warning("Empty markdown for %s — returning no chunks.", source_file)
            return []

        segments = self._structural_splitter.split(markdown_text)
        logger.debug(
            "Structural split produced %d segment(s) for %s",
            len(segments),
            source_file,
        )

        chunks = self._sliding_chunker.chunk(
            segments=segments,
            doc_id=doc_id,
            source_file=source_file,
        )

        logger.info("Produced %d chunk(s) for %s", len(chunks), source_file)
        return chunks
