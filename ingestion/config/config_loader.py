from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class Config:
    """Typed wrapper around the YAML config dict."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    # -- DeepSeek ---------------------------------------------------------

    @property
    def api_key(self) -> str:
        return str(self._data["deepseek"]["api_key"])

    @property
    def base_url(self) -> str:
        return str(self._data["deepseek"]["base_url"])

    @property
    def model(self) -> str:
        return str(self._data["deepseek"]["model"])

    # -- Transform --------------------------------------------------------

    @property
    def max_retries(self) -> int:
        return int(self._data["transform"]["max_retries"])

    @property
    def timeout(self) -> int:
        return int(self._data["transform"]["timeout"])

    @property
    def enable_cache(self) -> bool:
        return bool(self._data["transform"]["enable_cache"])

    @property
    def max_concurrent(self) -> int:
        return int(self._data["transform"]["max_concurrent"])

    @property
    def cache_dir(self) -> str:
        return str(self._data["transform"]["cache_dir"])

    # -- Enhancement flags ------------------------------------------------

    @property
    def summary_enabled(self) -> bool:
        return bool(self._data["enhancement"]["summary"]["enabled"])

    @property
    def summary_max_chars(self) -> int:
        return int(self._data["enhancement"]["summary"]["max_chars"])

    @property
    def summary_min_chars(self) -> int:
        return int(self._data["enhancement"]["summary"]["min_chars"])

    @property
    def keywords_enabled(self) -> bool:
        return bool(self._data["enhancement"]["keywords"]["enabled"])

    @property
    def keywords_min(self) -> int:
        return int(self._data["enhancement"]["keywords"]["min_count"])

    @property
    def keywords_max(self) -> int:
        return int(self._data["enhancement"]["keywords"]["max_count"])

    @property
    def context_enabled(self) -> bool:
        return bool(self._data["enhancement"]["context"]["enabled"])

    # -- Ali Embedding ----------------------------------------------------

    @property
    def ali_api_key(self) -> str:
        return str(self._data["ali"]["api_key"])

    @property
    def ali_base_url(self) -> str:
        return str(self._data["ali"]["base_url"])

    @property
    def ali_model(self) -> str:
        return str(self._data["ali"]["model"])

    # -- BM25 -------------------------------------------------------------

    @property
    def bm25_save_path(self) -> str:
        return str(self._data["bm25"]["save_path"])

    # -- Chroma -----------------------------------------------------------

    @property
    def chroma_collection_name(self) -> str:
        return str(self._data["chroma"]["collection_name"])

    @property
    def chroma_persist_dir(self) -> str:
        return str(self._data["chroma"]["persist_dir"])

    # -- Embedding pipeline -----------------------------------------------

    @property
    def embedding_batch_size(self) -> int:
        return int(self._data["embedding"]["batch_size"])

    @property
    def embedding_max_retries(self) -> int:
        return int(self._data["embedding"]["max_retries"])

    @property
    def embedding_timeout(self) -> int:
        return int(self._data["embedding"]["timeout"])

    @property
    def embedding_enable_cache(self) -> bool:
        return bool(self._data["embedding"]["enable_cache"])

    @property
    def embedding_cache_dir(self) -> str:
        return str(self._data["embedding"]["cache_dir"])

    @property
    def embedding_max_concurrent(self) -> int:
        return int(self._data["embedding"]["max_concurrent"])

    # -- Query -----------------------------------------------------------

    @property
    def query_rewrite_enabled(self) -> bool:
        return bool(self._data.get("query", {}).get("rewrite", {}).get("enabled", True))

    @property
    def query_multi_enabled(self) -> bool:
        return bool(self._data.get("query", {}).get("multi_query", {}).get("enabled", True))

    @property
    def query_multi_num(self) -> int:
        return int(self._data.get("query", {}).get("multi_query", {}).get("num_queries", 4))

    @property
    def query_max_retries(self) -> int:
        return int(self._data.get("query", {}).get("max_retries", 3))

    @property
    def query_timeout(self) -> int:
        return int(self._data.get("query", {}).get("timeout", 30))

    @property
    def query_max_concurrent(self) -> int:
        return int(self._data.get("query", {}).get("max_concurrent", 5))

    # -- Generate --------------------------------------------------------

    @property
    def generate_enabled(self) -> bool:
        return bool(self._data.get("generate", {}).get("enabled", True))

    # -- Rerank ----------------------------------------------------------

    @property
    def rerank_enabled(self) -> bool:
        return bool(self._data.get("rerank", {}).get("enabled", True))

    @property
    def rerank_model(self) -> str:
        return str(self._data.get("rerank", {}).get("model", "gte-rerank-v2"))

    @property
    def rerank_top_k(self) -> int:
        return int(self._data.get("rerank", {}).get("top_k", 5))

    # -- Retrieval -------------------------------------------------------

    @property
    def retrieval_top_k_bm25(self) -> int:
        return int(self._data.get("retrieval", {}).get("top_k_bm25", 10))

    @property
    def retrieval_top_k_vector(self) -> int:
        return int(self._data.get("retrieval", {}).get("top_k_vector", 10))

    @property
    def retrieval_top_n_per_query(self) -> int:
        return int(self._data.get("retrieval", {}).get("top_n_per_query", 10))

    @property
    def retrieval_rrf_k(self) -> int:
        return int(self._data.get("retrieval", {}).get("rrf_k", 60))

    @property
    def retrieval_alpha(self) -> float:
        return float(self._data.get("retrieval", {}).get("alpha", 0.3))

    @property
    def retrieval_final_top_k(self) -> int:
        return int(self._data.get("retrieval", {}).get("final_top_k", 10))

    # -- Raw access -------------------------------------------------------

    def get(self, *keys: str, default: Any = None) -> Any:
        node = self._data
        for k in keys:
            if isinstance(node, dict):
                node = node.get(k)
            else:
                return default
        return node if node is not None else default


def load_config(path: str | Path = "config/config.yaml") -> Config:
    """Load YAML configuration from *path* and return a ``Config`` wrapper."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return Config(data)
