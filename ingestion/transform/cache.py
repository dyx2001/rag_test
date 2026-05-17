"""File-based JSON cache for LLM enhancement results.

One cache file per chunk — summary, keywords, and context are stored
together so the same chunk never requires more than one cache lookup.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class TransformCache:
    """Persistent cache: one JSON file per chunk, all enhancement results inside."""

    def __init__(self, cache_dir: str | Path) -> None:
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_all(self, chunk_id: str) -> dict | None:
        """Return cached dict with keys ``summary``, ``keywords``, ``context``,
        or ``None`` if any key is missing or the file is absent/corrupt."""
        path = self._path_for(chunk_id)
        if not path.exists():
            return None

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.warning("Corrupt cache entry: %s — purging.", path)
            path.unlink(missing_ok=True)
            return None

        required = {"summary", "keywords", "context"}
        if not required.issubset(data.keys()):
            logger.debug("Cache incomplete for %s — missing %s", chunk_id, required - data.keys())
            return None

        logger.debug("Cache hit (full): %s", chunk_id)
        return data

    def set_all(self, chunk_id: str, results: dict) -> None:
        """Persist all enhancement results for *chunk_id* in a single file."""
        path = self._path_for(chunk_id)
        record = {"chunk_id": chunk_id, **results}
        path.write_text(
            json.dumps(record, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.debug("Cached: %s", chunk_id)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _path_for(self, chunk_id: str) -> Path:
        key = hashlib.md5(chunk_id.encode()).hexdigest()
        return self._dir / f"{key}.json"
