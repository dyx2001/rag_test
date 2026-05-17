"""Build RAGAS EvaluationDataset from query/data/ records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ragas import EvaluationDataset, SingleTurnSample


def load_query_records(data_dir: str | Path = "query/data") -> list[dict[str, Any]]:
    """Load all query JSON records from *data_dir*, sorted by timestamp."""
    dir_path = Path(data_dir)
    if not dir_path.exists():
        return []
    records: list[dict[str, Any]] = []
    for fpath in sorted(dir_path.glob("*.json")):
        with open(fpath, encoding="utf-8") as f:
            records.append(json.load(f))
    return records


def build_dataset(
    records: list[dict[str, Any]],
    *,
    context_source: str = "rerank",
) -> EvaluationDataset:
    """Build an EvaluationDataset from query records.

    Args:
        records: List of query record dicts from ``load_query_records()``.
        context_source:
            - ``"retrieval"`` — use ``retrieval_chunks`` as contexts (baseline).
            - ``"rerank"`` — use ``rerank_chunks`` as contexts (after rerank).

    Returns:
        ``EvaluationDataset`` ready for ``evaluate()``.
    """
    samples: list[SingleTurnSample] = []

    for r in records:
        # Skip records without answer (--no-generate runs)
        if not r.get("answer"):
            continue

        chunks = r.get(
            "rerank_chunks" if context_source == "rerank" else "retrieval_chunks", []
        )
        contexts = [c.get("content", "") for c in chunks if c.get("content")]

        if not contexts:
            continue

        sample = SingleTurnSample(
            user_input=r.get("query", ""),
            retrieved_contexts=contexts,
            response=r.get("answer", ""),
            reference=r.get("ground_truth", None),
        )
        samples.append(sample)

    return EvaluationDataset(samples=samples)


def build_comparison_datasets(
    records: list[dict[str, Any]],
) -> tuple[EvaluationDataset, EvaluationDataset]:
    """Build both retrieval and rerank datasets for comparison.

    Returns:
        ``(retrieval_dataset, rerank_dataset)`` tuple.
    """
    ds_retrieval = build_dataset(records, context_source="retrieval")
    ds_rerank = build_dataset(records, context_source="rerank")
    return ds_retrieval, ds_rerank
