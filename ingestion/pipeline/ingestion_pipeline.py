from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from chunk.chunker import Chunker
from chunk.schema import Chunk
from loader.base_loader import BaseLoader

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Full RAG ingestion pipeline: PDF → Markdown → Chunks.

    For each PDF in the input directory:

    1. If a cached ``.md`` file exists under *md_dir*, read it directly.
       Otherwise convert the PDF via *loader* and persist the result.
    2. Split the Markdown into chunks using a two-stage chunker
       (structural split + sliding window).
    3. Collect all chunks across all files.

    Supports concurrency, progress bars, and per-file error isolation.
    """

    def __init__(
        self,
        input_path: Path,
        md_dir: Path,
        loader: BaseLoader,
        *,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        max_workers: int = 4,
        skip_existing_md: bool = True,
        chunks_dir: Path | None = None,
    ) -> None:
        self._input_path = input_path
        self._md_dir = md_dir
        self._loader = loader

        self._chunker = Chunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self._max_workers = max_workers
        self._skip_existing_md = skip_existing_md
        self._chunks_dir = chunks_dir

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> list[Chunk]:
        """Execute the full pipeline and return all chunks."""
        pdf_files = self._collect_pdfs()

        if not pdf_files:
            logger.warning("No PDF files found in %s", self._input_path)
            return []

        logger.info(
            "Processing %d PDF(s) from %s — loader: '%s', chunk_size=%d, overlap=%d",
            len(pdf_files),
            self._input_path,
            self._loader.name,
            self._chunker._chunk_size,  # type: ignore[attr-defined]
            self._chunker._chunk_overlap,  # type: ignore[attr-defined]
        )

        self._md_dir.mkdir(parents=True, exist_ok=True)

        if self._max_workers <= 1:
            all_chunks = self._run_sequential(pdf_files)
        else:
            all_chunks = self._run_parallel(pdf_files)

        logger.info(
            "Ingestion complete — %d chunk(s) across %d file(s).",
            len(all_chunks),
            len(pdf_files),
        )
        return all_chunks

    # ------------------------------------------------------------------
    # PDF collection
    # ------------------------------------------------------------------

    def _collect_pdfs(self) -> list[Path]:
        if self._input_path.is_file():
            if self._input_path.suffix.lower() != ".pdf":
                raise ValueError(f"Not a PDF file: {self._input_path}")
            return [self._input_path]
        return sorted(self._input_path.glob("*.pdf"))

    # ------------------------------------------------------------------
    # Single-file processing
    # ------------------------------------------------------------------

    def _process_one(self, pdf_path: Path) -> list[Chunk]:
        source_name = pdf_path.name
        doc_id = pdf_path.stem
        md_path = self._md_dir / f"{doc_id}.md"

        markdown_text = self._get_or_create_markdown(pdf_path, md_path)
        if markdown_text is None:
            return []

        try:
            chunks = self._chunker.chunk(
                markdown_text, doc_id=doc_id, source_file=source_name
            )
        except Exception:
            logger.exception("Chunking failed for %s", source_name)
            return []

        if self._chunks_dir and chunks:
            self._save_chunks(chunks, doc_id)

        return chunks

    def _save_chunks(self, chunks: list[Chunk], doc_id: str) -> None:
        """Save chunks to ``{chunks_dir}/{doc_id}.jsonl``."""
        self._chunks_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[union-attr]
        jsonl_path = self._chunks_dir / f"{doc_id}.jsonl"  # type: ignore[union-attr]
        with jsonl_path.open("w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        logger.info("Saved %d chunk(s) → %s", len(chunks), jsonl_path)

    def _get_or_create_markdown(
        self, pdf_path: Path, md_path: Path
    ) -> str | None:
        """Return markdown text, using cache if available."""
        if self._skip_existing_md and md_path.exists():
            logger.info("Cache hit — reading %s", md_path.name)
            try:
                return md_path.read_text(encoding="utf-8")
            except Exception:
                logger.exception("Failed to read cached %s, re-converting.", md_path.name)

        try:
            logger.info("Converting %s …", pdf_path.name)
            markdown_text = self._loader.load(str(pdf_path))
            md_path.write_text(markdown_text, encoding="utf-8")
            logger.info("Wrote %s", md_path.name)
            return markdown_text
        except Exception:
            logger.exception("Failed to convert %s", pdf_path.name)
            return None

    # ------------------------------------------------------------------
    # Execution modes
    # ------------------------------------------------------------------

    def _run_sequential(self, pdf_files: list[Path]) -> list[Chunk]:
        all_chunks: list[Chunk] = []
        for pdf_path in tqdm(pdf_files, desc="Ingesting PDFs", unit="file"):
            all_chunks.extend(self._process_one(pdf_path))
        return all_chunks

    def _run_parallel(self, pdf_files: list[Path]) -> list[Chunk]:
        all_chunks: list[Chunk] = []
        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {
                executor.submit(self._process_one, p): p for p in pdf_files
            }
            with tqdm(
                total=len(futures), desc="Ingesting PDFs", unit="file"
            ) as pbar:
                for future in as_completed(futures):
                    pdf_path = futures[future]
                    try:
                        all_chunks.extend(future.result())
                    except Exception:
                        logger.exception("Unhandled error for %s", pdf_path.name)
                    finally:
                        pbar.update(1)
        return all_chunks


# ------------------------------------------------------------------
# Utility — save chunks to JSONL
# ------------------------------------------------------------------

def save_chunks_to_jsonl(chunks: list[Chunk], output_path: Path) -> None:
    """Persist chunks as JSONL (one JSON object per line)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    logger.info("Saved %d chunk(s) to %s", len(chunks), output_path)
