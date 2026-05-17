from __future__ import annotations

import logging
from typing import Any

from .chunk_id import generate_chunk_id, normalize_text
from .markdown_splitter import ParagraphInfo, StructuredSegment
from .schema import Chunk

logger = logging.getLogger(__name__)


class SlidingWindowChunker:
    """Sliding-window chunker over structurally split segments.

    Produces chunks with:
    - Stable SHA256 IDs (versioned, content-addressed)
    - Rich metadata: doc_id, source, section/subsection, offsets, token_count
    - Embedding-friendly content (heading breadcrumbs prepended)
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 128) -> None:
        if overlap >= chunk_size:
            raise ValueError(
                f"overlap ({overlap}) must be < chunk_size ({chunk_size})"
            )
        self._chunk_size = chunk_size
        self._overlap = overlap

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk(
        self,
        segments: list[StructuredSegment],
        doc_id: str,
        source_file: str,
    ) -> list[Chunk]:
        """Produce chunks from *segments* for the document identified by *doc_id*."""
        flat = self._flatten(segments)
        if not flat:
            return []

        chunks: list[Chunk] = []
        chunk_idx = 0
        start = 0

        while start < len(flat):
            window_entries, next_start = self._build_window(flat, start)
            heading_path = self._resolve_heading_path(window_entries)

            content = self._assemble_content(heading_path, window_entries)

            para_start, para_end = self._offset_range(window_entries)
            section, subsection = self._resolve_section_subsection(window_entries)

            # Clean metadata fields (same normalization as content).
            section = normalize_text(section) if section else ""
            subsection = normalize_text(subsection) if subsection else ""
            heading_path = tuple(normalize_text(h) for h in heading_path)

            metadata: dict[str, Any] = {
                "doc_id": doc_id,
                "source": source_file,
                "chunk_index": chunk_idx,
                "section": section,
                "subsection": subsection,
                "heading_path": list(heading_path),
                "offset_start": para_start,
                "offset_end": para_end,
                "token_count": self._estimate_tokens(content),
                "para_range": (start, next_start - 1),
            }

            chunk_id = generate_chunk_id(doc_id, chunk_idx, content)

            chunks.append(Chunk(id=chunk_id, content=content, metadata=metadata))
            chunk_idx += 1

            if next_start >= len(flat):
                break

            window_para_count = next_start - start
            stride = max(1, window_para_count - self._overlap_para_equivalent())
            new_start = start + stride
            if new_start <= start:
                new_start = start + 1
            start = new_start

        return chunks

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _flatten(
        segments: list[StructuredSegment],
    ) -> list[tuple[tuple[str, ...], ParagraphInfo, str, str]]:
        """Flatten segments into ``(heading_path, ParagraphInfo, section, subsection)``."""
        flat: list[tuple[tuple[str, ...], ParagraphInfo, str, str]] = []
        for seg in segments:
            for para in seg.paragraphs:
                flat.append((seg.heading_path, para, seg.section, seg.subsection))
        return flat

    def _build_window(
        self,
        flat: list[tuple[tuple[str, ...], ParagraphInfo, str, str]],
        start: int,
    ) -> tuple[
        list[tuple[tuple[str, ...], ParagraphInfo, str, str]], int
    ]:
        """Collect entries until ``chunk_size`` chars is reached."""
        collected: list[tuple[tuple[str, ...], ParagraphInfo, str, str]] = []
        char_count = 0

        for end in range(start, len(flat)):
            entry = flat[end]
            collected.append(entry)
            char_count += len(entry[1].text)
            if char_count >= self._chunk_size:
                return collected, end + 1

        return collected, end + 1

    def _overlap_para_equivalent(self) -> int:
        avg_para_len = max(1, self._chunk_size // 4)
        return max(1, self._overlap // avg_para_len)

    # -- Metadata extraction ---------------------------------------------

    @staticmethod
    def _resolve_heading_path(
        entries: list[tuple[tuple[str, ...], ParagraphInfo, str, str]],
    ) -> tuple[str, ...]:
        for heading_path, *_ in entries:
            if heading_path:
                return heading_path
        return ()

    @staticmethod
    def _resolve_section_subsection(
        entries: list[tuple[tuple[str, ...], ParagraphInfo, str, str]],
    ) -> tuple[str, str]:
        for _, _, section, subsection in entries:
            if section or subsection:
                return section, subsection
        return "", ""

    @staticmethod
    def _offset_range(
        entries: list[tuple[tuple[str, ...], ParagraphInfo, str, str]],
    ) -> tuple[int, int]:
        """Return (min_offset_start, max_offset_end) across the window."""
        starts = [e[1].offset_start for e in entries]
        ends = [e[1].offset_end for e in entries]
        return min(starts), max(ends)

    @staticmethod
    def _assemble_content(
        heading_path: tuple[str, ...],
        entries: list[tuple[tuple[str, ...], ParagraphInfo, str, str]],
    ) -> str:
        """Build embedding-ready text, then normalize.

        Normalization: strip, lowercase, collapse multiple whitespace → single space.
        This makes content more robust for embedding models and removes noise
        (inconsistent spacing, case variations) that would otherwise spread
        semantically identical text across different embedding vectors.
        """
        parts: list[str] = []
        if heading_path:
            parts.append(" ".join(heading_path))
        for _, para_info, *_ in entries:
            parts.append(para_info.text)
        raw = " ".join(parts)
        return normalize_text(raw)

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Rough token count: ~4 chars per token for English."""
        return max(1, len(text) // 4)
