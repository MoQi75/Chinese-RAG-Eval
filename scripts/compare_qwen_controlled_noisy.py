"""Build a Qwen-only comparison table with controlled_noisy results.

This script reads existing summary CSV files and does not call model APIs.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


FIELDS = [
    "model",
    "setting",
    "num_examples",
    "avg_char_f1",
    "exact_contains_rate",
    "avg_answer_length",
    "abstention_rate",
    "abstention_count",
    "citation_presence_rate",
    "avg_num_citations",
    "invalid_citation_rate",
    "citation_validity",
    "no_citation_count",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Qwen controlled-noisy comparison table")
    parser.add_argument("--output", default="outputs/tables/qwen_mode_comparison_500_controlled_noisy.csv")
    parser.add_argument("--markdown", default="outputs/tables/qwen_mode_comparison_500_controlled_noisy.md")
    args = parser.parse_args()

    rows = [
        _build_row(
            setting="clean",
            eval_path="outputs/tables/qwen35flash_chronoqa_pilot_500_summary.csv",
            citation_path="outputs/tables/qwen35flash_chronoqa_pilot_500_citation_summary.csv",
        ),
        _build_row(
            setting="no_evidence",
            eval_path="outputs/tables/qwen35flash_chronoqa_pilot_500_no_evidence_summary.csv",
            citation_path="outputs/tables/qwen35flash_chronoqa_pilot_500_no_evidence_citation_summary.csv",
        ),
        _build_row(
            setting="controlled_noisy",
            eval_path="outputs/tables/qwen_controlled_noisy_500_api_summary.csv",
            citation_path="outputs/tables/qwen_controlled_noisy_500_api_citation_summary.csv",
        ),
    ]

    output_path = Path(args.output)
    markdown_path = Path(args.markdown)
    _write_csv(rows, output_path)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("# Qwen Controlled-Noisy Comparison\n\n" + _to_markdown(rows) + "\n", encoding="utf-8")
    print(f"Wrote comparison CSV: {output_path}")
    print(f"Wrote comparison Markdown: {markdown_path}")
    print(_to_markdown(rows))


def _build_row(setting: str, eval_path: str, citation_path: str) -> dict[str, Any]:
    eval_row = _read_single_csv(eval_path)
    citation_row = _read_single_csv(citation_path)
    invalid_rate = citation_row.get("invalid_citation_rate", "")
    citation_validity = citation_row.get("citation_validity", "")
    if citation_validity == "" and invalid_rate != "":
        citation_validity = str(1 - float(invalid_rate))
    return {
        "model": "qwen3.5-flash",
        "setting": setting,
        "num_examples": eval_row.get("num_examples", ""),
        "avg_char_f1": eval_row.get("avg_char_f1", ""),
        "exact_contains_rate": eval_row.get("exact_contains_rate", ""),
        "avg_answer_length": eval_row.get("avg_answer_length", ""),
        "abstention_rate": eval_row.get("abstention_rate", ""),
        "abstention_count": eval_row.get("abstention_count", ""),
        "citation_presence_rate": citation_row.get("citation_presence_rate", ""),
        "avg_num_citations": citation_row.get("avg_num_citations", ""),
        "invalid_citation_rate": invalid_rate,
        "citation_validity": citation_validity,
        "no_citation_count": citation_row.get("no_citation_count", ""),
    }


def _read_single_csv(path: str | Path) -> dict[str, str]:
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input file: {input_path}")
    with input_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"CSV is empty: {input_path}")
    return rows[0]


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _to_markdown(rows: list[dict[str, Any]]) -> str:
    header = "| " + " | ".join(FIELDS) + " |"
    separator = "| " + " | ".join(["---"] * len(FIELDS)) + " |"
    body = [
        "| " + " | ".join(_format_value(row.get(field, "")) for field in FIELDS) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _format_value(value: Any) -> str:
    text = str(value)
    try:
        number = float(text)
    except ValueError:
        return text
    if text.isdigit():
        return text
    return f"{number:.4f}"


if __name__ == "__main__":
    main()
