"""Simple automatic metrics for Chinese RAG evaluation."""

from __future__ import annotations

from collections import Counter


def char_tokenize(text: str) -> list[str]:
    """Use character-level tokens as a simple Chinese baseline tokenizer."""
    return [char for char in text.strip() if not char.isspace()]


def exact_match(prediction: str, reference: str) -> float:
    """Compute exact string match after whitespace trimming."""
    return float(prediction.strip() == reference.strip())


def token_f1(prediction: str, reference: str) -> float:
    """Compute character-token F1 as a lightweight Chinese QA metric."""
    pred_tokens = char_tokenize(prediction)
    ref_tokens = char_tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)

    overlap = Counter(pred_tokens) & Counter(ref_tokens)
    overlap_count = sum(overlap.values())
    if overlap_count == 0:
        return 0.0

    precision = overlap_count / len(pred_tokens)
    recall = overlap_count / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def citation_overlap(prediction: str, contexts: list[str]) -> float:
    """Estimate whether answer content overlaps with retrieved evidence.

    This is a diagnostic placeholder, not a faithful attribution metric.
    """
    if not prediction or not contexts:
        return 0.0
    context_text = "".join(str(context) for context in contexts)
    pred_chars = set(char_tokenize(prediction))
    context_chars = set(char_tokenize(context_text))
    if not pred_chars:
        return 0.0
    return len(pred_chars & context_chars) / len(pred_chars)
