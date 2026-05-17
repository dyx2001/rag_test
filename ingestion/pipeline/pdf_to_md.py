import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from loader.base_loader import BaseLoader

logger = logging.getLogger(__name__)


class PdfToMarkdownPipeline:
    """Orchestrates batch conversion of PDFs to Markdown files.

    Traverses an input directory, converts each PDF using a pluggable
    loader, and writes the resulting Markdown to an output directory.
    """

    def __init__(
        self,
        input_path: Path,
        output_dir: Path,
        loader: BaseLoader,
        *,
        max_workers: int = 4,
        skip_existing: bool = True,
    ) -> None:
        self._input_path = input_path
        self._output_dir = output_dir
        self._loader = loader
        self._max_workers = max_workers
        self._skip_existing = skip_existing

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Execute the full pipeline: discover → convert → write."""
        pdf_files = self._collect_pdfs()

        if not pdf_files:
            logger.warning("No PDF files found in %s", self._input_path)
            return

        logger.info(
            "Found %d PDF(s) in %s — using loader '%s'",
            len(pdf_files),
            self._input_path,
            self._loader.name,
        )

        self._output_dir.mkdir(parents=True, exist_ok=True)

        if self._max_workers <= 1:
            self._run_sequential(pdf_files)
        else:
            self._run_parallel(pdf_files)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _collect_pdfs(self) -> list[Path]:
        if self._input_path.is_file():
            if self._input_path.suffix.lower() != ".pdf":
                raise ValueError(f"Not a PDF file: {self._input_path}")
            return [self._input_path]
        return sorted(self._input_path.glob("*.pdf"))

    def _process_one(self, pdf_path: Path) -> None:
        md_path = self._output_dir / f"{pdf_path.stem}.md"

        if self._skip_existing and md_path.exists():
            logger.info("Skipping %s (already exists)", pdf_path.name)
            return

        try:
            logger.info("Converting %s …", pdf_path.name)
            markdown_text = self._loader.load(str(pdf_path))
            md_path.write_text(markdown_text, encoding="utf-8")
            logger.info("Wrote %s", md_path.name)
        except Exception:
            logger.exception("Failed to convert %s", pdf_path.name)

    # -- Sequential -----------------------------------------------------

    def _run_sequential(self, pdf_files: list[Path]) -> None:
        for pdf_path in tqdm(pdf_files, desc="Converting PDFs", unit="file"):
            self._process_one(pdf_path)

    # -- Parallel -------------------------------------------------------

    def _run_parallel(self, pdf_files: list[Path]) -> None:
        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {
                executor.submit(self._process_one, p): p for p in pdf_files
            }
            with tqdm(
                total=len(futures), desc="Converting PDFs", unit="file"
            ) as pbar:
                for future in as_completed(futures):
                    pdf_path = futures[future]
                    try:
                        future.result()
                    except Exception:
                        logger.exception("Unhandled error for %s", pdf_path.name)
                    finally:
                        pbar.update(1)
