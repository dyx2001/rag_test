"""RAGAS evaluator configuration — DeepSeek LLM + Alibaba embeddings.

Uses RAGAS 0.4.x modern API: llm_factory / embedding_factory with AsyncOpenAI clients.
"""

from __future__ import annotations

from openai import AsyncOpenAI
from ragas.embeddings.base import BaseRagasEmbeddings, embedding_factory
from ragas.llms.base import InstructorBaseRagasLLM, llm_factory

from ingestion.config.config_loader import Config


def build_eval_llm(config: Config) -> InstructorBaseRagasLLM:
    """Build DeepSeek-chat evaluator LLM via RAGAS llm_factory.

    Uses AsyncOpenAI client — required by RAGAS 0.4.x collections metrics.
    """
    client = AsyncOpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=config.query_timeout,
        max_retries=config.query_max_retries,
    )
    return llm_factory(
        model=config.model,
        provider="openai",
        client=client,
        temperature=0,
        max_tokens=4096,
    )


def build_eval_embeddings(config: Config) -> BaseRagasEmbeddings:
    """Build Alibaba text-embedding-v4 embeddings via RAGAS embedding_factory."""
    client = AsyncOpenAI(
        api_key=config.ali_api_key,
        base_url=config.ali_base_url,
        timeout=config.query_timeout,
    )
    return embedding_factory(
        provider="openai",
        model=config.ali_model,
        client=client,
    )
