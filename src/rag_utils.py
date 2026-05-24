"""Prompting and lightweight RAG input utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_prompt_template(path: str | Path) -> str:
    """Load a prompt template from disk."""
    return Path(path).read_text(encoding="utf-8")


def format_contexts(contexts: list[str] | list[dict[str, Any]]) -> str:
    """Format retrieved contexts for Chinese RAG prompts."""
    formatted: list[str] = []
    for idx, context in enumerate(contexts, start=1):
        text = context.get("text", "") if isinstance(context, dict) else str(context)
        formatted.append(f"[{idx}] {text}")
    return "\n".join(formatted)


def build_rag_prompt(example: dict[str, Any], template: str) -> str:
    """Fill the RAG answer prompt for a single example."""
    return template.format(
        question=example["question"],
        contexts=format_contexts(example.get("contexts", [])),
    )


def placeholder_generate(prompt: str) -> str:
    """Return a deterministic placeholder answer.

    Replace this function with an API call or a lightweight local model for real runs.
    """
    if "鏃犳硶纭畾" in prompt:
        return "鏍规嵁缁欏畾鏉愭枡鏃犳硶纭畾銆?
    return "杩欐槸涓€涓崰浣嶅洖绛旓紱璇锋帴鍏ュ疄闄呯敓鎴愭ā鍨嬨€?
