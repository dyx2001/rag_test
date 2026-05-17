from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


@dataclass
class ParagraphInfo:
    """A single paragraph with its character offsets in the source Markdown."""

    text: str
    offset_start: int  # inclusive
    offset_end: int  # exclusive


@dataclass
class StructuredSegment:
    """A logical section of a Markdown document with offset ranges.

    ``heading_path`` preserves the full heading hierarchy, e.g.
    ``("## Methods", "### Data Collection")``.

    ``section`` / ``subsection`` are the first two levels of the path,
    extracted for metadata filtering.
    """

    heading_path: tuple[str, ...] = ()
    section: str = ""
    subsection: str = ""
    paragraphs: list[ParagraphInfo] = field(default_factory=list)
    offset_start: int = 0
    offset_end: int = 0


class MarkdownSplitter:
    """Split Markdown by heading hierarchy + paragraph boundaries.

    Stage 1 of the chunking pipeline.  Each segment carries:
    - heading_path (full structural breadcrumbs)
    - section / subsection (for metadata filters)
    - paragraphs with character offsets (for traceability)
    """

    def split(self, markdown_text: str) -> list[StructuredSegment]:
        blocks = self._split_by_headings(markdown_text)
        segments: list[StructuredSegment] = []

        heading_stack: list[str] = []

        for level, heading_raw, body, body_offset_start, body_offset_end in blocks:
            heading_stack = self._update_heading_stack(
                heading_stack, level, heading_raw
            )
            heading_clean = [self._strip_hashes(h) for h in heading_stack]

            para_infos = self._extract_paragraphs(body, body_offset_start)

            if not para_infos:
                continue

            section = heading_clean[0] if len(heading_clean) >= 1 else ""
            subsection = heading_clean[1] if len(heading_clean) >= 2 else ""

            segments.append(
                StructuredSegment(
                    heading_path=tuple(heading_clean),
                    section=section,
                    subsection=subsection,
                    paragraphs=para_infos,
                    offset_start=body_offset_start,
                    offset_end=body_offset_end,
                )
            )

        logger.debug("Split markdown into %d structural segments.", len(segments))
        return segments

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _split_by_headings(
        self, text: str
    ) -> list[tuple[int, str, str, int, int]]:
        """Return ``(level, heading_raw, body, body_start, body_end)`` tuples.

        Preamble text before the first heading is captured as a level-0 block.
        """
        matches = list(_HEADING_PATTERN.finditer(text))
        if not matches:
            return [(0, "", text, 0, len(text))]

        blocks: list[tuple[int, str, str, int, int]] = []

        # Preamble text before the first heading.
        if matches[0].start() > 0:
            preamble = text[: matches[0].start()].strip()
            if preamble:
                blocks.append((0, "", preamble, 0, matches[0].start()))

        for i, m in enumerate(matches):
            level = len(m.group(1))
            heading_raw = m.group(0).strip()
            body_start = m.end()
            body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[body_start:body_end]
            blocks.append((level, heading_raw, body, body_start, body_end))

        return blocks

    @staticmethod
    def _update_heading_stack(
        stack: list[str], level: int, heading_raw: str
    ) -> list[str]:
        if level == 0:
            return []  # preamble block
        while stack and len(stack) >= level:
            stack.pop()
        stack.append(heading_raw)
        return stack

    @staticmethod
    def _strip_hashes(heading: str) -> str:
        return heading.lstrip("#").strip()

    def _extract_paragraphs(
        self, body: str, body_offset: int
    ) -> list[ParagraphInfo]:
        """Split *body* on blank lines, computing global offsets."""
        result: list[ParagraphInfo] = []
        for m in re.finditer(r"[^\n]+(?:\n[^\n]+)*", body):
            raw = m.group()
            stripped = raw.strip()
            if not stripped:
                continue
            para_start = body_offset + m.start()
            para_end = body_offset + m.end()
            result.append(
                ParagraphInfo(
                    text=stripped,
                    offset_start=para_start,
                    offset_end=para_end,
                )
            )
        return result
