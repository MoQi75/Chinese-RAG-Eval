"""Build a single-model comparison table with controlled_noisy results.

This is a read-only CSV/Markdown combiner. It does not call model APIs.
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


MODEL_CONFIGS = {
    "deepseek-chat": {
        "clean_prefix": "outputs/tables/deepseek_chronoqa_pilot_500",
        "controlled_prefix": "outputs/tables/deepseek_controlled_noisy_500_api",
    },
    "qwen3.5-flash": {
        "clean_prefix": "outputs/tables/qwen35flash_chronoqa_pilot_500",
        "controlled_prefix": "outputs/tables/qwen_controlled_noisy_500_api",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build single-model controlled-noisy comparison")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_CONFIGS))
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()

    config = MODEL_CONFIGS[args.model]
    clean_prefix = config["clean_prefix"]
    controlled_prefix = config["controlled_prefix"]
    rows = [
        _build_row(args.model, "clean", f"{clean_prefix}_summary.csv", f"{clean_prefix}_citation_summary.csv"),
        _build_row(
            args.model,
            "no_evidence",
            f"{clean_prefix}_no_evidence_summary.csv",
            f"{clean_prefix}_no_evidence_citation_summary.csv",
        ),
        _build_row(
            args.model,
            "controlled_noisy",
            f"{controlled_prefix}_summary.csv",
            f"{controlled_prefix}_citation_summary.csv",
        ),
    ]

    _write_csv(rows, Path(args.output))
    Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
    Path(args.markdown).write_text("# Controlled-Noisy Comparison\n\n" + _to_markdown(rows) + "\n", encoding="utf-8")
    print(f"Wrote comparison CSV: {args.output}")
    print(f"Wrote comparison Markdown: {args.markdown}")
    print(_to_markdown(rows))


def _build_row(model: str, setting: str, eval_path: str, citation_path: str) -> dict[str, Any]:
    eval_row = _read_single_csv(eval_path)
    citation_row = _read_single_csv(citation_path)
    invalid_rate = citation_row.get("invalid_citation_rate", "")
    citation_validity = citation_row.get("citation_validity", "")
    if citation_validity == "" and invalid_rate != "":
        citation_validity = str(1 - float(invalid_rate))
    return {
        "model": model,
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
        "| " + " | ".join(_format(row.get(field, "")) for field in FIELDS) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _format(value: Any) -> str:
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
