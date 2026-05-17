"""Synthesize ground_truth answers using DeepSeek-chat for records missing them.

Supports two modes:
1. ``--from-chunks`` — use all ingestion chunks from the source document as reference material.
2. ``--from-context`` — use the retrieved contexts in the query record itself (faster but less comprehensive).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from query.llm_client import DeepSeekClient

from ingestion.config.config_loader import Config

_GT_SYSTEM_PROMPT = """你是一个专业的参考答案生成助手。根据提供的文档内容，为给定的问题生成一份准确、全面的参考答案。

要求：
1. 答案必须基于提供的文档内容，不要编造信息
2. 答案应简洁、结构清晰、用中文
3. 只输出参考答案本身，不要包含解释性前缀"""


class GroundTruthSynthesizer:
    """Use DeepSeek to generate reference answers for RAG evaluation."""

    def __init__(self, config: Config, chunks_dir: str = "ingestion/data/chunks") -> None:
        self._client = DeepSeekClient(config)
        self._chunks_dir = Path(chunks_dir)

    def synthesize_for_record(
        self,
        record: dict[str, Any],
        *,
        use_all_chunks: bool = False,
    ) -> str:
        """Generate a ground_truth answer for one query record.

        Args:
            record: A query record dict.
            use_all_chunks: If True, load all chunks from the source document to build
                a comprehensive reference. If False, only use contexts already in the record.

        Returns:
            Synthetic ground_truth answer string.
        """
        query = record.get("query", "")
        if not query:
            return ""

        if use_all_chunks:
            # Gather every chunk from source documents of retrieved results.
            contexts = self._gather_all_chunks(record)
        else:
            # Use rerank chunks if available, otherwise retrieval chunks.
            chunks = record.get("rerank_chunks") or record.get("retrieval_chunks") or []
            contexts = "\n\n---\n\n".join(
                c.get("content", "") for c in chunks if c.get("content")
            )

        user_prompt = f"## 问题\n{query}\n\n## 参考文档内容\n{contexts}\n\n请基于以上文档内容生成该问题的参考答案。"

        return self._client.chat(_GT_SYSTEM_PROMPT, user_prompt, temperature=0.1)

    def synthesize_batch(
        self,
        records: list[dict[str, Any]],
        *,
        use_all_chunks: bool = False,
        save_dir: str = "query/data",
    ) -> list[dict[str, Any]]:
        """Generate ground_truth for all records and persist back to JSON files.

        Returns the updated records list.
        """
        save_path = Path(save_dir)
        for r in records:
            if r.get("ground_truth"):
                continue
            gt = self.synthesize_for_record(r, use_all_chunks=use_all_chunks)
            if gt:
                r["ground_truth"] = gt
                # Persist immediately
                fpath = save_path / f"{r['query_id']}.json"
                if fpath.exists():
                    fpath.write_text(
                        json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
        return records

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _gather_all_chunks(self, record: dict[str, Any]) -> str:
        """Collect all chunks from source documents referenced in the record."""
        # Find doc_ids from retrieval chunks
        doc_ids: set[str] = set()
        for field in ("rerank_chunks", "retrieval_chunks"):
            for c in record.get(field, []):
                meta = c.get("metadata", {})
                doc = meta.get("doc_id", "")
                if doc:
                    doc_ids.add(doc)

        contents: list[str] = []
        for doc_id in sorted(doc_ids):
            fpath = self._chunks_dir / f"{doc_id}.jsonl"
            if not fpath.exists():
                continue
            with open(fpath, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    chunk = json.loads(line)
                    c = chunk.get("content", "")
                    if c:
                        contents.append(c)

        # Limit total context size to avoid exceeding token limits.
        max_chars = 80000
        total = 0
        trimmed: list[str] = []
        for c in contents:
            if total + len(c) > max_chars:
                break
            trimmed.append(c)
            total += len(c)

        return "\n\n---\n\n".join(trimmed)
