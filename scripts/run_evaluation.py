"""Evaluate generated RAG answers with lightweight automatic metrics.

This script does not call model APIs.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_utils import read_jsonl, write_jsonl


ABSTENTION_PHRASES = [
    "无法确定",
    "不能确定",
    "无法判断",
    "不能判断",
    "无法回答",
    "材料不足",
    "信息不足",
    "未提及",
    "没有提及",
    "给定材料中没有",
    "根据给定材料无法",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run lightweight RAG answer evaluation")
    parser.add_argument(
        "--input",
        default="outputs/generations/dummy_chronoqa_pilot.jsonl",
        help="Input generation JSONL path",
    )
    parser.add_argument(
        "--output",
        default="outputs/evaluations/dummy_chronoqa_pilot_eval.jsonl",
        help="Output per-example evaluation JSONL path",
    )
    parser.add_argument(
        "--summary",
        default="outputs/tables/dummy_chronoqa_pilot_summary.csv",
        help="Output summary CSV path",
    )
    parser.add_argument(
        "--exclude-errors",
        action="store_true",
        help="Exclude generation records with an error field from summary only",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    summary_path = Path(args.summary)

    if not input_path.exists():
        print(f"Input file does not exist: {input_path}")
        return

    try:
        examples = read_jsonl(input_path)
    except Exception as exc:
        print(f"Failed to read input file: {exc}")
        return

    evaluation_records = [_evaluate_record(example) for example in examples]
    summary_records = _filter_error_records(evaluation_records) if args.exclude_errors else evaluation_records
    summary = _summarize(
        records=summary_records,
        total_examples=len(evaluation_records),
        excluded_error_examples=len(evaluation_records) - len(summary_records),
    )

    write_jsonl(evaluation_records, output_path)
    _write_summary(summary, summary_path)

    print(f"Evaluated examples: {len(evaluation_records)}")
    print(f"Per-example results: {output_path}")
    print(f"Summary table: {summary_path}")
    print(f"avg_char_f1: {summary['avg_char_f1']:.4f}")
    print(f"exact_contains_rate: {summary['exact_contains_rate']:.4f}")
    print(f"avg_answer_length: {summary['avg_answer_length']:.2f}")
    print(f"abstention_rate: {summary['abstention_rate']:.4f}")


def _evaluate_record(example: dict[str, Any]) -> dict[str, Any]:
    reference = str(example.get("reference_answer") or "")
    prediction = str(example.get("generated_answer") or "")
    is_abstention, abstention_match = detect_abstention(prediction)

    return {
        "id": example.get("id", ""),
        "dataset": example.get("dataset", ""),
        "exact_contains": bool(reference and reference in prediction),
        "char_f1": _char_f1(reference, prediction),
        "answer_length": len(prediction),
        "reference_length": len(reference),
        "is_abstention": is_abstention,
        "abstention_match": abstention_match,
        "generator_name": example.get("generator_name", ""),
        "metadata": example.get("metadata", {}),
        "error": example.get("error", ""),
    }


def detect_abstention(text: str) -> tuple[bool, str]:
    """Detect whether an answer abstains due to insufficient evidence."""
    normalized = "".join(str(text or "").split())
    for phrase in ABSTENTION_PHRASES:
        if "".join(phrase.split()) in normalized:
            return True, phrase
    return False, ""


def _char_f1(reference: str, prediction: str) -> float:
    ref_chars = [char for char in reference if not char.isspace()]
    pred_chars = [char for char in prediction if not char.isspace()]
    if not ref_chars or not pred_chars:
        return 0.0

    ref_counts = _char_counts(ref_chars)
    pred_counts = _char_counts(pred_chars)
    overlap = sum(min(ref_counts.get(char, 0), pred_counts.get(char, 0)) for char in ref_counts)
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_chars)
    recall = overlap / len(ref_chars)
    return 2 * precision * recall / (precision + recall)


def _char_counts(chars: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for char in chars:
        counts[char] = counts.get(char, 0) + 1
    return counts


def _filter_error_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [record for record in records if not record.get("error")]


def _summarize(
    records: list[dict[str, Any]],
    total_examples: int,
    excluded_error_examples: int,
) -> dict[str, float | int]:
    if not records:
        return {
            "num_examples": 0,
            "total_examples": total_examples,
            "evaluated_examples": 0,
            "excluded_error_examples": excluded_error_examples,
            "avg_char_f1": 0.0,
            "exact_contains_rate": 0.0,
            "avg_answer_length": 0.0,
            "avg_reference_length": 0.0,
            "abstention_rate": 0.0,
            "abstention_count": 0,
        }

    num_examples = len(records)
    abstention_count = sum(1 for record in records if record["is_abstention"])
    return {
        "num_examples": num_examples,
        "total_examples": total_examples,
        "evaluated_examples": num_examples,
        "excluded_error_examples": excluded_error_examples,
        "avg_char_f1": sum(float(record["char_f1"]) for record in records) / num_examples,
        "exact_contains_rate": sum(1 for record in records if record["exact_contains"]) / num_examples,
        "avg_answer_length": sum(int(record["answer_length"]) for record in records) / num_examples,
        "avg_reference_length": sum(int(record["reference_length"]) for record in records) / num_examples,
        "abstention_rate": abstention_count / num_examples,
        "abstention_count": abstention_count,
    }


def _write_summary(summary: dict[str, float | int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)


if __name__ == "__main__":
    main()
