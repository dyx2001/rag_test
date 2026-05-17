from __future__ import annotations

import json
import re
from typing import Any


def truncate(text: str, max_chars: int, ellipsis: str = "…") -> str:
    """Truncate *text* to *max_chars* at the nearest word boundary."""
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    match = re.search(r"\s+\S*$", truncated)
    if match:
        truncated = truncated[: match.start()]
    return truncated.rstrip() + ellipsis


def extract_text_window(
    full_text: str, offset_start: int, offset_end: int, window: int = 200
) -> str:
    """Return a snippet around *offset_start*–*offset_end* with surrounding context."""
    pre_start = max(0, offset_start - window)
    pre = full_text[pre_start:offset_start].strip()

    body = full_text[offset_start:offset_end].strip()

    post_end = min(len(full_text), offset_end + window)
    post = full_text[offset_end:post_end].strip()

    parts: list[str] = []
    if pre:
        parts.append(pre)
    parts.append(body)
    if post:
        parts.append(post)
    return "\n".join(parts)


def chunks_to_dicts(chunks: list[Any]) -> list[dict[str, Any]]:
    """Serialize chunks to dicts for LLM consumption."""
    result: list[dict[str, Any]] = []
    for c in chunks:
        result.append(
            {
                "id": c.id,
                "content": c.content,
                "metadata": c.metadata,
            }
        )
    return result


def to_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def clean_text(text: str) -> str:
    """Clean text for embedding: collapse whitespace, strip."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()

