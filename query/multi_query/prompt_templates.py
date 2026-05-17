"""Prompt templates for multi-query generation."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "你是一个专业的查询扩展助手，服务于 RAG（检索增强生成）系统。"
    "你的任务是生成多个不同角度的查询变体以提升召回率。"
    "请严格遵循用户指令，只输出要求的内容，不要添加额外解释。"
)


def build_multi_query_prompt(
    original_query: str,
    rewritten_query: str,
    *,
    num_queries: int = 4,
) -> tuple[str, str]:
    """Build a system + user prompt pair for multi-query generation."""
    user = (
        f"原始查询：{original_query}\n"
        f"改写后的查询：{rewritten_query}\n\n"
        f"请基于上述查询，生成 {num_queries} 个不同角度的检索查询，要求：\n"
        f"1. 从不同角度覆盖查询的核心主题（如：定义类、方法类、对比类、应用类等）\n"
        f"2. 使用不同的措辞和表达方式，以匹配不同文档的写法\n"
        f"3. 可以有不同粒度——既有概括性查询，也有细粒度查询\n"
        f"4. 每个查询应该独立可用于检索，不需要依赖其他查询\n"
        f"5. 用 JSON 数组格式输出，如：[\"查询1\", \"查询2\", ...]\n"
        f"6. 只输出 JSON 数组，不要任何前缀、标签或解释"
    )
    return SYSTEM_PROMPT, user
