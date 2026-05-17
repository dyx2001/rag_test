#!/usr/bin/env python3
"""CLI entry point for the Hybrid Retrieval module.

Run from the project root (test/)::

    conda activate cook-rag-1
    python query/retrieval/main.py \\
        --query "什么是P2P CDN" \\
        --config ingestion/config/config.yaml

    # With multiple queries (from QueryProcessor output):
    python query/retrieval/main.py \\
        --queries "P2P CDN定义" "P2P CDN工作原理" "P2P CDN优缺点" \\
        --config ingestion/config/config.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Ensure the project root and ingestion/ are on sys.path so that sibling
# packages (ingestion, query) and internal ingestion imports both resolve.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_INGESTION = _PROJECT_ROOT / "ingestion"
for _p in (str(_PROJECT_ROOT), str(_INGESTION)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ingestion.config.config_loader import load_config

from query.retrieval.retriever_pipeline import RetrieverPipeline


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
        description="Hybrid Retrieval — BM25 + Vector + RRF + Multi-Query Fusion",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--query", help="单一查询")
    group.add_argument("--queries", nargs="+", help="多个查询（空格分隔）")

    parser.add_argument(
        "--config", default="ingestion/config/config.yaml", help="配置文件路径"
    )
    parser.add_argument("--top-k-bm25", type=int, help="BM25 检索 top_k")
    parser.add_argument("--top-k-vector", type=int, help="向量检索 top_k")
    parser.add_argument("--top-n-per-query", type=int, help="单 query RRF 融合后保留数")
    parser.add_argument("--rrf-k", type=int, help="RRF 融合参数 k")
    parser.add_argument("--alpha", type=float, help="多 query 融合 frequency boost 权重")
    parser.add_argument("--final-top-k", type=int, help="最终返回结果数")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细日志")

    args = parser.parse_args()
    _setup_logging(args.verbose)

    # ── Load config ───────────────────────────────────────────────
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"错误: 配置文件不存在: {config_path}")
        sys.exit(1)

    config = load_config(str(config_path))

    # Override config with CLI flags
    overrides = {
        "top_k_bm25": args.top_k_bm25,
        "top_k_vector": args.top_k_vector,
        "top_n_per_query": args.top_n_per_query,
        "rrf_k": args.rrf_k,
        "alpha": args.alpha,
        "final_top_k": args.final_top_k,
    }
    for key, val in overrides.items():
        if val is not None:
            config._data.setdefault("retrieval", {})[key] = val

    # ── Build queries list ────────────────────────────────────────
    queries: list[str] = [args.query] if args.query else args.queries

    # ── Run pipeline ──────────────────────────────────────────────
    with _stage("Hybrid Retrieval"):
        pipeline = RetrieverPipeline(config)
        results = pipeline.retrieve(queries)

    # ── Show results ──────────────────────────────────────────────
    print(f"\n  查询数: {len(queries)}")
    print(f"  最终结果数: {len(results)}")
    print(f"\n  {'─' * 56}")
    for i, doc in enumerate(results, 1):
        content_preview = doc.content[:80].replace("\n", " ") if doc.content else "(无内容)"
        print(f"  [{i}] {doc.chunk_id}")
        print(f"      score={doc.score:.4f}  queries={doc.query_count}  "
              f"bm25_rank={doc.bm25_rank}  vec_rank={doc.vector_rank}")
        print(f"      {content_preview}…")
        if doc.metadata:
            section = doc.metadata.get("section", "") or doc.metadata.get("source", "")
            if section:
                print(f"      section: {section}")
        print()


if __name__ == "__main__":
    main()
