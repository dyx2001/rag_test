"""Pickle-based persistence for BM25Index."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

from .bm25 import BM25Index

logger = logging.getLogger(__name__)


def save_bm25(index: BM25Index, path: str | Path) -> None:
    """Persist *index* to *path* (pickle)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(index.to_dict(), f)
    logger.info("BM25 index saved → %s (%.1f KB)", path, path.stat().st_size / 1024)


def load_bm25(path: str | Path) -> BM25Index | None:
    """Load a previously saved BM25Index, or None if not found."""
    path = Path(path)
    if not path.exists():
        return None
    with path.open("rb") as f:
        data = pickle.load(f)
    idx = BM25Index.from_dict(data)
    logger.info("BM25 index loaded ← %s", path)
    return idx
