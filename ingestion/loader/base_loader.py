from abc import ABC, abstractmethod


class BaseLoader(ABC):
    """Abstract base class for PDF-to-Markdown loaders.

    Subclass and implement ``load()`` to plug in a new backend
    (e.g. Marker, Unstructured, Docling).
    """

    @abstractmethod
    def load(self, file_path: str) -> str:
        """Convert a PDF file to Markdown text.

        Args:
            file_path: Absolute or relative path to the PDF.

        Returns:
            The converted Markdown string.
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name for this loader (used in logs / CLI)."""
        ...
