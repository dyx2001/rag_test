import logging

from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict

from .base_loader import BaseLoader

logger = logging.getLogger(__name__)


class MarkerLoader(BaseLoader):
    """PDF-to-Markdown loader backed by the ``marker-pdf`` library."""

    def __init__(self) -> None:
        logger.info("Initialising Marker models (this may take a moment) …")
        self._models = create_model_dict()
        self._converter = PdfConverter(artifact_dict=self._models)
        logger.info("MarkerLoader ready.")

    @property
    def name(self) -> str:
        return "marker"

    def load(self, file_path: str) -> str:
        logger.debug("Converting %s with Marker …", file_path)
        result = self._converter(str(file_path))
        return result.markdown
