"""Merge model-level mode comparison CSV files.

This script only reads existing CSV files and does not call model APIs.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


MODEL_INPUTS = {
    "deepseek-chat": "outputs/tables/deepseek_chronoqa_pilot_500_mode_comparison.csv",
    "qwen3.5-flash": "outputs/tables/qwen35flash_chronoqa_pilot_500_mode_comparison.csv",
}

OUTPUT_PATH = Path("outputs/tables/model_mode_comparison_500.csv")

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
    rows: list[dict[str, Any]] = []
    for model, path in MODEL_INPUTS.items():
        for row in _read_csv(path):
            normalized = {field: row.get(field, "") for field in FIELDS if field != "model"}
            if not normalized.get("citation_validity") and normalized.get("invalid_citation_rate"):
                normalized["citation_validity"] = str(1 - float(normalized["invalid_citation_rate"]))
            rows.append({"model": model, **normalized})

    _write_csv(rows, OUTPUT_PATH)
    print(f"Wrote cross-model summary: {OUTPUT_PATH}")
    print()
    print(_to_markdown(rows))


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input file: {input_path}")
    with input_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _to_markdown(rows: list[dict[str, Any]]) -> str:
    header = "| " + " | ".join(FIELDS) + " |"
    separator = "| " + " | ".join(["---"] * len(FIELDS) + []) + " |"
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
