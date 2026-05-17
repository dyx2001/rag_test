"""
BM25 inverted-index implementation.

Scoring formula (standard BM25):
    score(D, Q) = Σ IDF(qᵢ) · (f(qᵢ, D) · (k₁ + 1)) / (f(qᵢ, D) + k₁ · (1 − b + b · |D|/avgdl))

where:
    IDF(qᵢ) = log((N − n(qᵢ) + 0.5) / (n(qᵢ) + 0.5) + 1)
"""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict

logger = logging.getLogger(__name__)


class BM25Index:
    """BM25 inverted index over a corpus of documents."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

        # Corpus-level stats.
        self._docs: list[str] = []  # raw document texts
        self._doc_ids: list[str] = []
        self._doc_lengths: list[int] = []
        self._avgdl: float = 0.0
        self._N: int = 0

        # Inverted index: term → list of (doc_idx, tf).
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        # Document frequency per term.
        self._df: dict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index(self, docs: list[str], doc_ids: list[str] | None = None) -> None:
        """Build the index from *docs*."""
        if doc_ids is None:
            doc_ids = [str(i) for i in range(len(docs))]

        self._docs = list(docs)
        self._doc_ids = list(doc_ids)
        self._doc_lengths = []
        self._postings.clear()
        self._df.clear()

        for idx, doc in enumerate(docs):
            tokens = self._tokenize(doc)
            self._doc_lengths.append(len(tokens))

            tf_map: dict[str, int] = defaultdict(int)
            for t in tokens:
                tf_map[t] += 1

            for term, tf in tf_map.items():
                self._postings[term].append((idx, tf))
                self._df[term] += 1

        self._N = len(docs)
        self._avgdl = (
            sum(self._doc_lengths) / self._N if self._N > 0 else 0.0
        )

        logger.info(
            "BM25 index built: %d docs, %d unique terms, avgdl=%.1f",
            self._N,
            len(self._postings),
            self._avgdl,
        )

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self, query: str, top_k: int = 10
    ) -> list[tuple[str, float]]:
        """Return top-k ``(doc_id, score)`` results for *query*."""
        query_terms = self._tokenize(query)
        if not query_terms:
            return []

        scores: dict[int, float] = defaultdict(float)

        for term in query_terms:
            idf = self._idf(term)
            if idf == 0:
                continue
            for doc_idx, tf in self._postings.get(term, []):
                doc_len = self._doc_lengths[doc_idx]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (
                    1 - self.b + self.b * doc_len / self._avgdl
                )
                scores[doc_idx] += idf * numerator / denominator

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self._doc_ids[idx], score) for idx, score in ranked]

    # ------------------------------------------------------------------
    # Serialization support
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Serialize index state to a plain dict (for pickling)."""
        return {
            "k1": self.k1,
            "b": self.b,
            "docs": self._docs,
            "doc_ids": self._doc_ids,
            "doc_lengths": self._doc_lengths,
            "postings": dict(self._postings),
            "df": dict(self._df),
            "N": self._N,
            "avgdl": self._avgdl,
        }

    @classmethod
    def from_dict(cls, data: dict) -> BM25Index:
        """Restore index from a previously serialized dict."""
        idx = cls(k1=data["k1"], b=data["b"])
        idx._docs = data["docs"]
        idx._doc_ids = data["doc_ids"]
        idx._doc_lengths = data["doc_lengths"]
        idx._postings = defaultdict(list, data["postings"])
        idx._df = defaultdict(int, data["df"])
        idx._N = data["N"]
        idx._avgdl = data["avgdl"]
        return idx

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Simple CJK-aware tokenizer: split on non-alphanumeric, keep CJK chars."""
        text = text.lower()
        # Split CJK characters individually, keep alphanumeric runs.
        tokens: list[str] = []
        for chunk in re.findall(r"[一-鿿]|[a-z0-9]+", text):
            tokens.append(chunk)
        return [t for t in tokens if len(t) >= 1]

    def _idf(self, term: str) -> float:
        n = self._df.get(term, 0)
        if n == 0:
            return 0.0
        return math.log((self._N - n + 0.5) / (n + 0.5) + 1)
