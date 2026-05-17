"""Prompt templates for chunk enhancement tasks.

Each template is a function so parameters (max/min counts, etc.) can be
injected at call time.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# System prompt — shared across tasks
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "你是一个专业的中文文档分析助手。你的任务是对文档片段进行语义增强。"
    "请严格遵循用户指令，只输出要求的内容，不要添加额外解释。"
)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def build_summary_prompt(
    chunk_content: str,
    full_doc: str,
    *,
    min_chars: int = 50,
    max_chars: int = 100,
) -> tuple[str, str]:
    user = (
        f"以下是完整文档内容（供参考上下文）：\n\n"
        f"{full_doc}\n\n"
        f"=== 需要摘要的片段 ===\n"
        f"{chunk_content}\n\n"
        f"请为上述片段生成一个摘要，要求：\n"
        f"1. 长度控制在 {min_chars}~{max_chars} 字\n"
        f"2. 保留片段中最关键的信息\n"
        f"3. 用简洁的中文表达\n"
        f"4. 只输出摘要文本，不要任何前缀或解释"
    )
    return SYSTEM_PROMPT, user


# ---------------------------------------------------------------------------
# Keywords
# ---------------------------------------------------------------------------


def build_keywords_prompt(
    chunk_content: str,
    *,
    min_count: int = 3,
    max_count: int = 8,
) -> tuple[str, str]:
    user = (
        f"文档片段内容：\n\n"
        f"{chunk_content}\n\n"
        f"请从上述片段中提取 {min_count}~{max_count} 个关键词。\n"
        f"要求：\n"
        f"1. 关键词应该是名词或名词短语\n"
        f"2. 优先选择能代表片段核心主题的词\n"
        f"3. 用 JSON 数组格式输出，如：[\"关键词1\", \"关键词2\"]\n"
        f"4. 只输出 JSON 数组，不要任何前缀或解释"
    )
    return SYSTEM_PROMPT, user


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------


def build_context_prompt(
    chunk_content: str,
    full_doc: str,
    heading_path: list[str],
    section: str,
) -> tuple[str, str]:
    structure_desc = _describe_structure(heading_path, section)

    user = (
        f"以下是完整文档内容（供参考全文结构）：\n\n"
        f"{full_doc}\n\n"
        f"=== 需要分析的片段 ===\n"
        f"该片段在文档中的位置：{structure_desc}\n\n"
        f"片段内容：\n"
        f"{chunk_content}\n\n"
        f"请分析该片段在全文中的作用和背景，要求：\n"
        f"1. 解释这个片段在全文中的角色（如：引出主题、详细展开、对比分析、总结归纳等）\n"
        f"2. 说明它与前后文的关系\n"
        f"3. 不要重复原文内容\n"
        f"4. 控制在 100 字以内\n"
        f"5. 只输出分析文字，不要任何前缀或解释"
    )
    return SYSTEM_PROMPT, user


def _describe_structure(heading_path: list[str], section: str) -> str:
    if heading_path:
        return " → ".join(heading_path)
    if section:
        return f"章节「{section}」"
    return "文档开头（无标题）"
