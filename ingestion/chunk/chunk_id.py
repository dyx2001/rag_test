"""
Stable chunk-ID generation via SHA256.

Same content + same doc_id + same chunk_index → same ID.
Different documents never collide (doc_id is part of the hash input).
"""

from __future__ import annotations

import hashlib
import re

_VERSION = "v1"

# ---------------------------------------------------------------------------
# Patterns for stripping Markdown / HTML formatting noise.
# Applied in order — each is safe to run on plain text (no false positives
# for natural language).
# ---------------------------------------------------------------------------
_MD_STRIP_PATTERNS: list[tuple[str, str]] = [
    # ── HTML tags — strip tags, keep inner content ──────────────
    # Specific formatting tags (run before generic).
    (r"<sup[^>]*>", ""),
    (r"</sup>", ""),
    (r"<sub[^>]*>", ""),
    (r"</sub>", ""),
    # Generic HTML tags — remove any remaining <tag> or </tag>.
    (r"<[^>]+>", " "),
    # ── Markdown image syntax ──────────────────────────────────
    (r"!\[[^\]]*\]\([^)]*\)", " "),
    # ── HTML line breaks.
    (r"<br\s*/?>", " "),
    # ── Heading markers (# ## ### …) at line start.
    (r"^#{1,6}\s+", ""),
    # ── Table separator rows — lines consisting only of |, -, :, whitespace.
    # Must run before the pipe-replacement step.
    (r"^\s*[\|\-:\s]+\|\s*$", " "),
    # ── Horizontal rules (---, ***, ___) on their own line.
    (r"^[\s]*[-:*_]{3,}[\s]*$", " "),
    # ── Bold / strong (**text** or __text__).
    (r"\*\*([^*]+)\*\*", r"\1"),
    (r"__([^_]+)__", r"\1"),
    # ── Strikethrough (~~text~~).
    (r"~~([^~]+)~~", r"\1"),
    # ── Inline code (`text`).
    (r"`([^`]+)`", r"\1"),
    # ── Table pipes — replace with space to keep cell content separated.
    (r"\|", " "),
    # ── Blockquote prefix (> at line start).
    (r"^>\s?", ""),
    # ── Remove spaces between CJK characters (PDF artifact).
    # 「硕 士 学 位 论 文」→「硕士学位论文」
    (r"([一-鿿㐀-䶿　-〿＀-￯])\s+(?=[一-鿿㐀-䶿　-〿＀-￯])", r"\1"),
    # ── Remove spaces between digits (PDF artifact).
    # 「2 0 2 3」→「2023」
    (r"(\d)\s+(?=\d)", r"\1"),
    # ── Remove spaces between ASCII letter + digit (PDF artifact).
    # 「p 2 p」→「p2p」
    (r"([a-zA-Z])\s+(?=\d)", r"\1"),
    (r"(\d)\s+(?=[a-zA-Z])", r"\1"),
]


def _strip_markdown_formatting(text: str) -> str:
    """Remove common Markdown / HTML formatting symbols from *text*."""
    for pattern, replacement in _MD_STRIP_PATTERNS:
        text = re.sub(pattern, replacement, text, flags=re.MULTILINE)
    return text


def normalize_text(text: str) -> str:
    """Normalize text for embedding and stable hashing.

    Steps (in order):
        1. Strip Markdown / HTML formatting noise (#, ----, <br>, **, |, …)
        2. Strip leading/trailing whitespace.
        3. Lowercase.
        4. Collapse multiple whitespace to a single space.
    """
    text = _strip_markdown_formatting(text)
    text = text.strip()
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text


def generate_chunk_id(
    doc_id: str,
    chunk_index: int,
    content: str,
    *,
    version: str = _VERSION,
) -> str:
    """Produce a stable SHA256 hex digest for a chunk.

    Hash input: ``{version}|{doc_id}|{chunk_index}|{normalized_content}``
    """
    normalized = normalize_text(content)
    base = f"{version}|{doc_id}|{chunk_index}|{normalized}"
    return hashlib.sha256(base.encode("utf-8")).hexdigest()
