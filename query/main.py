#!/usr/bin/env python3
"""CLI entry point — End-to-End RAG Query Pipeline.

    Rewrite → Multi-Query → Hybrid Retrieval → Record

Run from the project root (test/)::

    conda activate cook-rag-1
    python query/main.py --query "什么是P2P CDN"

    # Skip retrieval (query processing only):
    python query/main.py --query "RAG检索" --no-retrieval
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

# Ensure the project root and ingestion/ are on sys.path.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_INGESTION = _PROJECT_ROOT / "ingestion"
for _p in (str(_PROJECT_ROOT), str(_INGESTION)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ingestion.config.config_loader import load_config

from query.e2e_pipeline import E2EPipeline
from query.query_pipeline import QueryPipeline


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def _stage(name: str):
    class Ctx:
        def __enter__(self):
            print(f"\n{'-' * 64}")
            print(f"  {name}")
            print(f"{'-' * 64}")
            self.start = time.perf_counter()
            return self

        def __exit__(self, exc_type, exc, tb):
            elapsed = time.perf_counter() - self.start
            if exc_type is None:
                print(f"  ✓ 成功  |  耗时 {elapsed:.1f}s")
            else:
                print(f"  ✗ 失败 ({exc_type.__name__}: {exc})  |  耗时 {elapsed:.1f}s")
            return False

    return Ctx()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG Query Pipeline — Rewrite → Multi-Query → Retrieval",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  python query/main.py --query "什么是P2P CDN"\n'
            '  python query/main.py --query "RAG检索" --num-queries 5\n'
            '  python query/main.py --query "深度学习" --no-retrieval\n'
            '  python query/main.py --query "P2P CDN" --final-top-k 15\n'
        ),
    )
    parser.add_argument("--query", required=True, help="用户原始查询")
    parser.add_argument(
        "--config", default="ingestion/config/config.yaml", help="配置文件路径"
    )

    # Query processing
    parser.add_argument("--no-rewrite", action="store_true", help="跳过查询改写")
    parser.add_argument("--no-multi", action="store_true", help="跳过多角度查询生成")
    parser.add_argument("--num-queries", type=int, help="多角度查询数量")

    # Retrieval
    parser.add_argument("--no-retrieval", action="store_true", help="跳过检索（仅做 query 处理）")
    parser.add_argument("--top-k-bm25", type=int, help="BM25 检索 top_k")
    parser.add_argument("--top-k-vector", type=int, help="向量检索 top_k")
    parser.add_argument("--rrf-k", type=int, help="RRF 融合参数 k")
    parser.add_argument("--alpha", type=float, help="多 query 融合 frequency boost 权重")
    parser.add_argument("--final-top-k", type=int, help="最终返回结果数")

    # Rerank
    parser.add_argument("--no-rerank", action="store_true", help="跳过精排")
    parser.add_argument("--rerank-top-k", type=int, help="精排后保留结果数")

    # Generate
    parser.add_argument("--no-generate", action="store_true", help="跳过大模型回答生成")

    parser.add_argument("--verbose", "-v", action="store_true", help="详细日志输出")

    args = parser.parse_args()
    _setup_logging(args.verbose)

    # ── Load config ───────────────────────────────────────────────
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"错误: 配置文件不存在: {config_path}")
        sys.exit(1)

    config = load_config(str(config_path))

    # Override config with CLI flags
    _overrides = {
        ("query", "rewrite", "enabled"): not args.no_rewrite if args.no_rewrite else None,
        ("query", "multi_query", "enabled"): not args.no_multi if args.no_multi else None,
        ("query", "multi_query", "num_queries"): args.num_queries,
        ("retrieval", "top_k_bm25"): args.top_k_bm25,
        ("retrieval", "top_k_vector"): args.top_k_vector,
        ("retrieval", "rrf_k"): args.rrf_k,
        ("retrieval", "alpha"): args.alpha,
        ("retrieval", "final_top_k"): args.final_top_k,
        ("rerank", "enabled"): not args.no_rerank if args.no_rerank else None,
        ("rerank", "top_k"): args.rerank_top_k,
        ("generate", "enabled"): not args.no_generate if args.no_generate else None,
    }
    for keys, val in _overrides.items():
        if val is not None:
            node = config._data
            for k in keys[:-1]:
                node = node.setdefault(k, {})
            node[keys[-1]] = val

    # ── Run ───────────────────────────────────────────────────────
    if args.no_retrieval:
        _run_query_only(config, args)
    else:
        _run_e2e(config, args)


def _run_query_only(config, args) -> None:
    """Query processing only (no retrieval)."""
    pipeline = QueryPipeline(config)

    with _stage("Query Processing"):
        result = pipeline.run(args.query)

    print(f"\n  原始查询: {result.original}")
    print(f"  改写查询: {result.rewritten}")
    print(f"  多角度查询 ({len(result.multi_queries)} 个):")
    for i, q in enumerate(result.multi_queries, 1):
        print(f"    [{i}] {q}")
    print(f"\n共生成 {len(result.all_queries)} 个检索查询")


def _run_e2e(config, args) -> None:
    """Full E2E pipeline: Rewrite → Multi-Query → Retrieval → Rerank."""
    e2e = E2EPipeline(config, data_dir="query/data", ingestion_dir="ingestion")

    with _stage("E2E Pipeline — Rewrite → Multi-Query → Retrieval → Rerank → Generate"):
        record = e2e.run(args.query)

    # ── Print results ─────────────────────────────────────────────
    print(f"\n  query_id: {record.query_id}")
    print(f"  原始查询: {record.query}")
    print(f"  改写查询: {record.query_rewrite}")
    print(f"  多角度查询 ({len(record.multi_query)} 个):")
    for i, q in enumerate(record.multi_query, 1):
        print(f"    [{i}] {q}")

    # Retrieval results (condensed)
    print(f"\n  混合检索结果 ({len(record.retrieval_chunks)} 个 chunk):")
    for i, chunk in enumerate(record.retrieval_chunks[:3], 1):
        print(f"    [{i}] score={chunk['score']:.4f}  {chunk['chunk_id'][:20]}…")

    # Rerank results
    if record.rerank_chunks:
        print(f"\n  精排结果 (Rerank, {len(record.rerank_chunks)} 个 chunk):")
        print(f"  {'─' * 56}")
        for i, chunk in enumerate(record.rerank_chunks, 1):
            content_preview = chunk["content"][:80].replace("\n", " ") if chunk["content"] else "(无内容)"
            print(f"  [{i}] {chunk['chunk_id']}")
            print(f"      rerank_score={chunk['rerank_score']:.4f}  "
                  f"retrieval_rank={chunk.get('rerank_index', '?')}")
            print(f"      {content_preview}…")
            section = chunk["metadata"].get("section", "")
            if section:
                print(f"      section: {section}")
            print()
    else:
        print(f"\n  精排: 未启用 (--no-rerank)")

    # Generated answer
    if record.answer:
        print(f"\n  {'─' * 56}")
        print(f"  📝 最终回答 (DeepSeek-chat)")
        print(f"  {'─' * 56}")
        print(record.answer)
        print()
    else:
        print(f"\n  回答生成: 未启用 (--no-generate)")

    print(f"耗时: {record.elapsed_ms:.0f} ms")
    print(f"记录已保存: query/data/{record.query_id}.json")


if __name__ == "__main__":
    main()
