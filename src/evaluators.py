"""Evaluation runners for automatic metrics and optional LLM-as-judge scoring."""

from __future__ import annotations

from typing import Any

from .metrics import citation_overlap, exact_match, token_f1
from .rag_utils import format_contexts


def evaluate_example(example: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one generated RAG answer with lightweight automatic metrics."""
    prediction = example.get("generated_answer", "")
    reference = example.get("reference_answer", "")
    contexts = example.get("contexts", [])

    return {
        "id": example.get("id", ""),
        "exact_match": exact_match(prediction, reference),
        "token_f1": token_f1(prediction, reference),
        "citation_overlap": citation_overlap(prediction, contexts),
    }


def build_judge_prompt(example: dict[str, Any], template: str) -> str:
    """Create an LLM-judge prompt for diagnostic evaluation."""
    return template.format(
        question=example.get("question", ""),
        reference_answer=example.get("reference_answer", ""),
        contexts=format_contexts(example.get("contexts", [])),
        generated_answer=example.get("generated_answer", ""),
    )


def placeholder_llm_judge(example: dict[str, Any]) -> dict[str, Any]:
    """Return a deterministic placeholder judge result.

    Replace this with an actual LLM judge call when running real experiments.
    """
    return {
        "id": example.get("id", ""),
        "correctness": None,
        "faithfulness": None,
        "completeness": None,
        "chinese_fluency": None,
        "error_type": "not_evaluated",
        "rationale": "鍗犱綅缁撴灉锛涘皻鏈帴鍏LM璇勫鍣ㄣ€?,
    }
