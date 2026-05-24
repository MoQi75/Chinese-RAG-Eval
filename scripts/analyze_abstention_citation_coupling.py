"""Analyze coupling between abstention and citation behavior.

This script reads an evaluation JSONL and a citation diagnostics JSONL. It does
not call model APIs.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_utils import read_jsonl


FIELDS = [
    "sample_count",
    "abstention_rate",
    "citation_presence",
    "citation_with_abstention_rate",
    "citation_without_abstention_rate",
    "citation_presence_given_abstention",
    "citation_presence_given_non_abstention",
    "ref_contain_given_non_abstention",
    "invalid_citation_rate",
    "invalid_citation_rate_given_abstention",
    "invalid_citation_rate_given_non_abstention",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze abstention/citation coupling")
    parser.add_argument("--eval", required=True, help="Evaluation JSONL path")
    parser.add_argument("--citation", required=True, help="Citation diagnostics JSONL path")
    parser.add_argument(
        "--output",
        default="outputs/tables/abstention_citation_coupling_qwen_controlled_noisy_pilot50.csv",
    )
    parser.add_argument(
        "--markdown",
        default="outputs/tables/abstention_citation_coupling_qwen_controlled_noisy_pilot50.md",
    )
    args = parser.parse_args()

    eval_rows = read_jsonl(args.eval)
    citation_rows = read_jsonl(args.citation)
    summary = summarize(eval_rows, citation_rows)

    output_path = Path(args.output)
    markdown_path = Path(args.markdown)
    _write_csv(summary, output_path)
    _write_markdown(summary, markdown_path)

    print(f"Wrote coupling CSV: {output_path}")
    print(f"Wrote coupling Markdown: {markdown_path}")
    print(_to_markdown([summary]))


def summarize(eval_rows: list[dict[str, Any]], citation_rows: list[dict[str, Any]]) -> dict[str, Any]:
    citation_by_id = {str(row.get("id", "")): row for row in citation_rows}
    joined: list[dict[str, Any]] = []
    for eval_row in eval_rows:
        row_id = str(eval_row.get("id", ""))
        citation_row = citation_by_id.get(row_id, {})
        joined.append(
            {
                "is_abstention": bool(eval_row.get("is_abstention")),
                "exact_contains": bool(eval_row.get("exact_contains")),
                "has_citation": bool(citation_row.get("has_citation")),
                "has_invalid": bool(citation_row.get("invalid_citations")),
            }
        )

    total = len(joined)
    abstentions = [row for row in joined if row["is_abstention"]]
    non_abstentions = [row for row in joined if not row["is_abstention"]]

    return {
        "sample_count": total,
        "abstention_rate": _rate(abstentions, joined),
        "citation_presence": _rate([row for row in joined if row["has_citation"]], joined),
        "citation_with_abstention_rate": _rate(
            [row for row in joined if row["has_citation"] and row["is_abstention"]], joined
        ),
        "citation_without_abstention_rate": _rate(
            [row for row in joined if row["has_citation"] and not row["is_abstention"]], joined
        ),
        "citation_presence_given_abstention": _rate(
            [row for row in abstentions if row["has_citation"]], abstentions
        ),
        "citation_presence_given_non_abstention": _rate(
            [row for row in non_abstentions if row["has_citation"]], non_abstentions
        ),
        "ref_contain_given_non_abstention": _rate(
            [row for row in non_abstentions if row["exact_contains"]], non_abstentions
        ),
        "invalid_citation_rate": _rate([row for row in joined if row["has_invalid"]], joined),
        "invalid_citation_rate_given_abstention": _rate(
            [row for row in abstentions if row["has_invalid"]], abstentions
        ),
        "invalid_citation_rate_given_non_abstention": _rate(
            [row for row in non_abstentions if row["has_invalid"]], non_abstentions
        ),
    }


def _rate(numerator: list[Any], denominator: list[Any]) -> float | str:
    if not denominator:
        return ""
    return len(numerator) / len(denominator)


def _write_csv(row: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow(row)


def _write_markdown(row: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Abstention-Citation Coupling\n\n" + _to_markdown([row]) + "\n", encoding="utf-8")


def _to_markdown(rows: list[dict[str, Any]]) -> str:
    header = "| " + " | ".join(FIELDS) + " |"
    separator = "| " + " | ".join(["---"] * len(FIELDS)) + " |"
    body = ["| " + " | ".join(_format(row.get(field, "")) for field in FIELDS) + " |" for row in rows]
    return "\n".join([header, separator, *body])


def _format(value: Any) -> str:
    if value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


if __name__ == "__main__":
    main()
