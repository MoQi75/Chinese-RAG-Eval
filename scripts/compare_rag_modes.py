"""Merge summary tables for clean/no_evidence/noisy evidence settings.

This script only reads existing CSV files and does not call model APIs.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


OUTPUT_FIELDS = [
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
    parser = argparse.ArgumentParser(description="Merge clean/no_evidence/noisy RAG summaries")
    parser.add_argument(
        "--prefix",
        default="outputs/tables/deepseek_chronoqa_pilot_50",
        help="Result file prefix, e.g. outputs/tables/deepseek_chronoqa_pilot_500",
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    inputs = _inputs_from_prefix(args.prefix)
    rows = [_build_row(setting, paths) for setting, paths in inputs.items()]
    output_path = Path(args.output or f"{args.prefix}_mode_comparison.csv")
    _write_csv(rows, output_path)

    print(f"Wrote mode comparison: {output_path}")
    print()
    print(_to_markdown(rows))


def _inputs_from_prefix(prefix: str) -> dict[str, dict[str, str]]:
    return {
        "clean": {
            "eval": f"{prefix}_summary.csv",
            "citation": f"{prefix}_citation_summary.csv",
        },
        "no_evidence": {
            "eval": f"{prefix}_no_evidence_summary.csv",
            "citation": f"{prefix}_no_evidence_citation_summary.csv",
        },
        "noisy": {
            "eval": f"{prefix}_noisy_summary.csv",
            "citation": f"{prefix}_noisy_citation_summary.csv",
        },
    }


def _build_row(setting: str, paths: dict[str, str]) -> dict[str, Any]:
    eval_row = _read_single_csv(paths["eval"])
    citation_row = _read_single_csv(paths["citation"])
    invalid_rate = citation_row.get("invalid_citation_rate", "")
    citation_validity = citation_row.get("citation_validity", "")
    if citation_validity == "" and invalid_rate != "":
        citation_validity = str(1 - float(invalid_rate))
    return {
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
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _to_markdown(rows: list[dict[str, Any]]) -> str:
    header = "| " + " | ".join(OUTPUT_FIELDS) + " |"
    separator = "| " + " | ".join(["---"] * len(OUTPUT_FIELDS)) + " |"
    body = [
        "| " + " | ".join(_format_value(row.get(field, "")) for field in OUTPUT_FIELDS) + " |"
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
