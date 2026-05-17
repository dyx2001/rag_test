import logging
from typing import Type

from .base_loader import BaseLoader
from .marker_loader import MarkerLoader

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Registry: map loader name → Loader class.
# Register new backends here to make them available via the factory / CLI.
# ---------------------------------------------------------------------------
_LOADER_REGISTRY: dict[str, Type[BaseLoader]] = {
    "marker": MarkerLoader,
    # Future entries:
    # "unstructured": UnstructuredLoader,
    # "docling": DoclingLoader,
}


def get_loader(loader_name: str) -> BaseLoader:
    """Return a *new instance* of the loader registered under *loader_name*.

    Raises:
        ValueError: If *loader_name* is not found in the registry.
    """
    cls = _LOADER_REGISTRY.get(loader_name)
    if cls is None:
        available = ", ".join(sorted(_LOADER_REGISTRY))
        raise ValueError(
            f"Unknown loader '{loader_name}'. Available loaders: {available}"
        )
    logger.info("Creating loader instance: %s", loader_name)
    return cls()


def register_loader(name: str, loader_cls: Type[BaseLoader]) -> None:
    """Register a custom loader at runtime."""
    _LOADER_REGISTRY[name] = loader_cls
    logger.info("Registered loader '%s' → %s", name, loader_cls.__name__)