"""Answer generation using DeepSeek-chat with retrieved context."""

from __future__ import annotations

import logging
from typing import Any

from ingestion.config.config_loader import Config
from query.llm_client import DeepSeekClient

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """你是一个专业、严谨的RAG问答助手。请根据提供的参考资料回答用户问题。

要求：
1. 基于参考资料进行回答，不要编造信息
2. 如果参考资料不足以回答问题，请明确说明
3. 回答结构清晰，使用中文
4. 可以在回答末尾列出参考的资料来源编号"""


class AnswerGenerator:
    """Generate final answer from query + retrieved context using DeepSeek-chat.

    Usage::

        generator = AnswerGenerator(config)
        answer = generator.generate(
            query="P2P CDN的工作原理",
            chunks=rerank_chunks,  # or retrieval_chunks if no rerank
        )
    """

    def __init__(self, config: Config) -> None:
        self._client = DeepSeekClient(config)
        logger.info("AnswerGenerator ready: model=%s", self._client.model)

    def generate(
        self,
        query: str,
        chunks: list[dict[str, Any]],
    ) -> str:
        """Generate an answer based on *query* and *chunks*.

        Args:
            query: The original user query.
            chunks: List of chunk dicts with ``content``, ``rerank_score``, etc.

        Returns:
            Generated answer string.
        """
        if not chunks:
            logger.warning("AnswerGenerator called with empty chunks.")
            return "抱歉，没有找到相关的参考资料来回答您的问题。"

        context_parts: list[str] = []
        for i, chunk in enumerate(chunks, 1):
            content = chunk.get("content", "")
            if not content:
                continue
            score = chunk.get("rerank_score", chunk.get("score", 0))
            context_parts.append(f"[资料来源 {i}] (相关度: {score:.4f})\n{content}")

        context = "\n\n---\n\n".join(context_parts)

        user_prompt = f"## 用户问题\n{query}\n\n## 参考资料\n{context}\n\n请根据以上参考资料回答用户问题。"

        logger.info("Generating answer from %d chunks …", len(context_parts))

        try:
            answer = self._client.chat(_SYSTEM_PROMPT, user_prompt)
            logger.info("Answer generated: %d chars", len(answer))
            return answer
        except Exception:
            logger.exception("Answer generation failed")
            return "抱歉，生成回答时出现错误，请稍后重试。"
