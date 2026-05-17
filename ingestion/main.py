#!/usr/bin/env python3
"""PDF → Markdown → Chunks → LLM Enhancement → Embedding pipeline.

Usage::

    # Full pipeline with embedding
    python main.py --input data/pdf --chunks_dir data/chunks \\
        --enhance --config config/config.yaml --embed

    # Embedding only (skip LLM enhancement)
    python main.py --input data/pdf --chunks_dir data/chunks \\
        --config config/config.yaml --embed
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from loader.loader_factory import get_loader
from pipeline.ingestion_pipeline import IngestionPipeline
from pipeline.pdf_to_md import PdfToMarkdownPipeline
from chunk.schema import Chunk

# ---------------------------------------------------------------------------
# Stage reporter — prints separators, elapsed time, and success/failure.
# ---------------------------------------------------------------------------

_SEP = "-" * 64


@contextmanager
def _stage(name: str, logger: logging.Logger) -> Iterator[None]:
    """Context manager that reports stage begin / end with timing and status."""
    print(f"\n{_SEP}\n  {name}\n{_SEP}", flush=True)
    t0 = time.monotonic()
    exc_type: type[BaseException] | None = None
    exc_msg: str = ""
    try:
        yield
    except Exception as e:
        exc_type = type(e)
        exc_msg = str(e)
        raise
    finally:
        elapsed = time.monotonic() - t0
        if exc_type is None:
            print(f"  ✓ 成功  |  耗时 {elapsed:.1f}s", flush=True)
        else:
            print(f"  ✗ 失败  |  耗时 {elapsed:.1f}s", flush=True)
            print(f"  异常类型: {exc_type.__name__}", flush=True)
            print(f"  异常信息: {exc_msg}", flush=True)
            logger.error("Stage '%s' failed after %.1fs — %s: %s", name, elapsed, exc_type.__name__, exc_msg)


def _print_summary_line(label: str, value: str = "", indent: int = 4) -> None:
    prefix = " " * indent
    if value:
        print(f"{prefix}{label}: {value}", flush=True)
    else:
        print(f"{prefix}{label}", flush=True)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PDF → Markdown → Chunks → LLM Enhancement → Embedding pipeline.",
    )
    # ---- Input / output ----
    parser.add_argument("--input", type=Path, default=None, help="PDF file or directory.")
    parser.add_argument(
        "--from_jsonl",
        type=Path,
        default=None,
        help="Skip ingestion — load chunks directly from a JSONL file and run embedding.",
    )
    parser.add_argument("--md_dir", type=Path, default=Path("data/markdown_file"))
    parser.add_argument("--chunks_dir", type=Path, default=None, help="Save chunks as {pdf_name}.jsonl.")
    # ---- Loader ----
    parser.add_argument("--loader", default="marker")
    # ---- Chunking ----
    parser.add_argument("--no-chunk", action="store_true", help="Markdown only, skip chunking.")
    parser.add_argument("--chunk_size", type=int, default=512)
    parser.add_argument("--chunk_overlap", type=int, default=128)
    # ---- LLM Enhancement ----
    parser.add_argument("--enhance", action="store_true", help="Enable LLM enhancement.")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--transformer", default="deepseek")
    parser.add_argument("--enhance_workers", type=int, default=2)
    # ---- Embedding ----
    parser.add_argument("--embed", action="store_true", help="Build BM25 + embeddings + ChromaDB.")
    parser.add_argument("--embedder", default="ali")
    # ---- Execution ----
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser.parse_args(argv)


# ======================================================================
# Main
# ======================================================================


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    _setup_logging(args.verbose)
    logger = logging.getLogger("main")

    # ---- JSONL shortcut: skip ingestion, go straight to embedding ----
    if args.from_jsonl:
        _run_embedding_from_jsonl(args, logger)
        return

    # ---- Normal pipeline -----------------------------------------------
    if not args.input:
        logger.error("Either --input or --from_jsonl is required.")
        sys.exit(1)

    input_path: Path = args.input
    if not input_path.exists():
        logger.error("Input path does not exist: %s", input_path)
        sys.exit(1)

    # -- Loader init -------------------------------------------------------
    with _stage("Loader 初始化", logger):
        loader = get_loader(args.loader)
        _print_summary_line("loader", args.loader)

    if args.no_chunk:
        _run_markdown_only(args, loader, logger)
    else:
        _run_full_ingestion(args, loader, logger)


# ======================================================================
# Pipeline: Markdown only
# ======================================================================


def _run_markdown_only(
    args: argparse.Namespace, loader, logger: logging.Logger
) -> None:
    with _stage("PDF → Markdown 转换", logger):
        pipeline = PdfToMarkdownPipeline(
            input_path=args.input,
            output_dir=args.md_dir,
            loader=loader,
            max_workers=args.workers,
            skip_existing=not args.no_skip_existing,
        )
        pipeline.run()


# ======================================================================
# Pipeline: Ingestion → (optional) Enhance → (optional) Embed
# ======================================================================


def _run_full_ingestion(
    args: argparse.Namespace, loader, logger: logging.Logger
) -> None:

    # ---- Stage 1: Ingestion (PDF → Markdown → Chunks) -------------------
    save_during_ingestion = args.chunks_dir and not (args.enhance or args.embed)
    ingestion = IngestionPipeline(
        input_path=args.input,
        md_dir=args.md_dir,
        loader=loader,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        max_workers=args.workers,
        skip_existing_md=not args.no_skip_existing,
        chunks_dir=args.chunks_dir if save_during_ingestion else None,
    )

    with _stage("Stage 1: PDF → Markdown → Chunks", logger):
        chunks = ingestion.run()
        _print_summary_line("chunks 数量", str(len(chunks)))

    if not chunks:
        logger.info("No chunks produced — pipeline finished.")
        return

    # ---- Stage 2: LLM Enhancement (optional) -----------------------------
    if args.enhance:
        _run_enhancement(args, chunks, logger)

    # ---- Stage 3: Save enhanced chunks ----------------------------------
    if args.chunks_dir and args.enhance:
        with _stage("Stage 3: 保存增强 Chunks", logger):
            chunks_by_doc = _group_chunks_by_doc(chunks)
            for doc_id, doc_chunks in chunks_by_doc.items():
                _save_chunks_jsonl(doc_chunks, args.chunks_dir, doc_id, logger)

    # ---- Stage 4: Embedding (optional) ----------------------------------
    if args.embed:
        _run_embedding(args, chunks, logger)

    print(f"\n{_SEP}\n  全部完成 — {len(chunks)} 个 chunk 已处理\n{_SEP}", flush=True)


def _run_enhancement(
    args: argparse.Namespace, chunks: list[Chunk], logger: logging.Logger
) -> None:
    from config.config_loader import load_config
    from transform.transform_pipeline import TransformPipeline, get_transformer

    with _stage("Stage 2: LLM 增强 (Summary + Keywords + Context)", logger):
        config_obj = load_config(args.config)
        transformer = get_transformer(args.transformer, config_obj)
        _print_summary_line("transformer", transformer.name)

        enhance_pipeline = TransformPipeline(
            transformer, config_obj, max_workers=args.enhance_workers
        )

        chunks_by_doc = _group_chunks_by_doc(chunks)
        _print_summary_line("文档数", str(len(chunks_by_doc)))

        for doc_id, doc_chunks in chunks_by_doc.items():
            full_doc = _read_full_doc(args.md_dir, doc_id, logger)
            if full_doc is None:
                _print_summary_line("⚠ 跳过", f"{doc_id} (无 .md 文件)")
                continue
            enhance_pipeline.run(doc_chunks, full_doc)

        _print_summary_line("增强 chunks", str(len(chunks)))


def _run_embedding(
    args: argparse.Namespace, chunks: list[Chunk], logger: logging.Logger
) -> None:
    from config.config_loader import load_config as _load_cfg
    from embedding.embedding_pipeline import EmbeddingPipeline
    from embedding.ali_embedder import AliEmbedder

    cfg = _load_cfg(args.config)

    # -- 4a: Embedder init ------------------------------------------------
    with _stage("Stage 4a: Embedding 模型初始化", logger):
        if args.embedder == "ali":
            embedder = AliEmbedder(cfg)
        else:
            raise ValueError(f"Unknown embedder: {args.embedder}")
        _print_summary_line("embedder", embedder.name)

    # -- 4b: BM25 + Vector + ChromaDB ------------------------------------
    with _stage("Stage 4b: BM25 索引 + 向量化 + ChromaDB", logger):
        emb_pipeline = EmbeddingPipeline(embedder, cfg, max_workers=args.workers)
        result = emb_pipeline.run(
            chunks,
            bm25_path=cfg.bm25_save_path,
            chroma_collection=cfg.chroma_collection_name,
            chroma_persist_dir=cfg.chroma_persist_dir,
        )
        _print_summary_line("BM25 文档数", str(chunks[0].metadata.get("doc_id", "") if chunks else "0"))
        _print_summary_line("ChromaDB 记录数", str(result.get("chunk_count", 0)))

    # -- 4c: Demo search -------------------------------------------------
    if result["bm25"] and result["chroma_store"]:
        with _stage("Stage 4c: 混合检索验证", logger):
            _demo_search(result, chunks, logger, embedder)


# ======================================================================
# Demo: hybrid search
# ======================================================================


def _demo_search(
    result: dict, chunks: list[Chunk], logger: logging.Logger, embedder=None
) -> None:
    """Run a quick BM25 + vector + hybrid search to validate the index."""
    bm25 = result["bm25"]
    chroma_store = result["chroma_store"]
    sample_query = chunks[0].content[:80] if chunks else "测试查询"

    _print_summary_line("查询词", sample_query[:60])

    # BM25
    bm25_hits = bm25.search(sample_query, top_k=3)
    for rank, (doc_id, score) in enumerate(bm25_hits, 1):
        _print_summary_line(f"BM25 #{rank}", f"{doc_id[:24]}…  score={score:.3f}")

    # Vector + Hybrid
    if embedder:
        q_emb = embedder.embed_single(sample_query)

        vector_hits = chroma_store.search(q_emb, top_k=3)
        for rank, h in enumerate(vector_hits, 1):
            _print_summary_line(f"Vector #{rank}", f"{h['id'][:24]}…  dist={h['distance']:.3f}")

        hybrid_hits = chroma_store.hybrid_search(q_emb, bm25_hits, top_k=3)
        for rank, h in enumerate(hybrid_hits, 1):
            section = (h.get("metadata") or {}).get("section", "")
            _print_summary_line(f"Hybrid #{rank}", f"{h['id'][:24]}…  section={section}")


# ======================================================================
# Helpers
# ======================================================================


def _group_chunks_by_doc(chunks: list[Chunk]) -> dict[str, list[Chunk]]:
    grouped: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        doc_id = c.metadata.get("doc_id", "unknown")
        grouped[doc_id].append(c)
    return dict(grouped)


def _read_full_doc(md_dir: Path, doc_id: str, logger: logging.Logger) -> str | None:
    md_path = md_dir / f"{doc_id}.md"
    if not md_path.exists():
        logger.warning("Markdown file not found for transform: %s", md_path)
        return None
    return md_path.read_text(encoding="utf-8")


def _save_chunks_jsonl(
    chunks: list[Chunk], chunks_dir: Path, doc_id: str, logger: logging.Logger
) -> None:
    chunks_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = chunks_dir / f"{doc_id}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    logger.info("Saved %d chunk(s) → %s", len(chunks), jsonl_path)


# ======================================================================
# JSONL shortcut: load chunks from file → Embedding
# ======================================================================


def _load_chunks_from_jsonl(jsonl_path: Path, logger: logging.Logger) -> list[Chunk]:
    """Reconstruct ``Chunk`` objects from a JSONL file."""
    chunks: list[Chunk] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            chunks.append(
                Chunk(
                    id=data["id"],
                    content=data["content"],
                    metadata=data["metadata"],
                )
            )
    logger.info("Loaded %d chunk(s) from %s", len(chunks), jsonl_path)
    return chunks


def _run_embedding_from_jsonl(
    args: argparse.Namespace, logger: logging.Logger
) -> None:
    jsonl_path: Path = args.from_jsonl

    if not jsonl_path.exists():
        logger.error("JSONL file not found: %s", jsonl_path)
        sys.exit(1)

    with _stage(f"加载 Chunks: {jsonl_path.name}", logger):
        chunks = _load_chunks_from_jsonl(jsonl_path, logger)
        _print_summary_line("chunks 数量", str(len(chunks)))

    if not chunks:
        logger.info("No chunks loaded — exiting.")
        return

    _run_embedding(args, chunks, logger)

    print(f"\n{_SEP}\n  全部完成 — {len(chunks)} 个 chunk 已索引\n{_SEP}", flush=True)


if __name__ == "__main__":
    main()
