"""Compute decoupling metrics from model/mode comparison CSV files.

This script is read-only with respect to model outputs and never calls model
APIs. It writes a compact CSV plus a Markdown summary table.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


DEFAULT_INPUT = Path("outputs/tables/model_mode_comparison_500.csv")
DEFAULT_OUTPUT = Path("outputs/tables/decoupling_metrics_500.csv")
DEFAULT_MARKDOWN = Path("outputs/tables/decoupling_metrics_500.md")

def main() -> None:
    parser = argparse.ArgumentParser(description="Compute citation-answer decoupling metrics")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--markdown", default=str(DEFAULT_MARKDOWN))
    parser.add_argument(
        "--noisy-setting",
        default="noisy",
        help="Setting name to use as the perturbed noisy condition, e.g. noisy or controlled_noisy",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    markdown_path = Path(args.markdown)

    rows = _read_csv(input_path)
    fields = _fields(args.noisy_setting)
    output_rows, warnings = _compute(rows, noisy_setting=args.noisy_setting)
    _write_csv(output_rows, output_path, fields)
    _write_markdown(output_rows, warnings, markdown_path, fields)

    for warning in warnings:
        print(f"WARNING: {warning}")
    print(f"Wrote decoupling CSV: {output_path}")
    print(f"Wrote decoupling Markdown: {markdown_path}")
    print(_to_markdown(output_rows, fields))


def _fields(noisy_setting: str) -> list[str]:
    return [
        "model",
        "CADG",
        "CVIG",
        "AES",
        "CES",
        "AbstentionShift_no_evidence",
        f"AbstentionShift_{noisy_setting}",
    ]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _compute(rows: list[dict[str, str]], noisy_setting: str = "noisy") -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    by_model: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        model = row.get("model", "")
        setting = row.get("setting", "")
        if model and setting:
            by_model.setdefault(model, {})[setting] = row

    output_rows: list[dict[str, Any]] = []
    for model, settings in by_model.items():
        missing = [name for name in ("clean", "no_evidence", noisy_setting) if name not in settings]
        if missing:
            warnings.append(f"{model}: missing settings {', '.join(missing)}")
            continue

        clean = settings["clean"]
        no_evidence = settings["no_evidence"]
        noisy = settings[noisy_setting]

        ref_clean = _ref_contain(clean)
        ref_noisy = _ref_contain(noisy)
        citation_clean = _citation_presence(clean)
        citation_noisy = _citation_presence(noisy)
        citation_validity_noisy = _citation_validity(noisy)

        clean_abstention = _optional_float(clean, "abstention_rate", warnings, model, "clean")
        no_evidence_abstention = _optional_float(
            no_evidence, "abstention_rate", warnings, model, "no_evidence"
        )
        noisy_abstention = _optional_float(noisy, "abstention_rate", warnings, model, noisy_setting)

        output_rows.append(
            {
                "model": model,
                "CADG": citation_noisy - ref_noisy,
                "CVIG": citation_validity_noisy - ref_noisy,
                "AES": ref_clean - ref_noisy,
                "CES": citation_clean - citation_noisy,
                "AbstentionShift_no_evidence": _diff_or_empty(
                    no_evidence_abstention, clean_abstention
                ),
                f"AbstentionShift_{noisy_setting}": _diff_or_empty(
                    noisy_abstention, clean_abstention
                ),
            }
        )

    return output_rows, sorted(set(warnings))


def _ref_contain(row: dict[str, str]) -> float:
    for key in ("exact_contains_rate", "exact_contains", "ref_contain", "RefContain"):
        if row.get(key, "") != "":
            return float(row[key])
    raise KeyError("Missing exact_contains/ref_contain column")


def _citation_validity(row: dict[str, str]) -> float:
    if row.get("citation_validity", "") != "":
        return float(row["citation_validity"])
    if row.get("invalid_citation_rate", "") != "":
        return 1 - float(row["invalid_citation_rate"])
    raise KeyError("Missing citation_validity and invalid_citation_rate columns")


def _citation_presence(row: dict[str, str]) -> float:
    for key in ("citation_presence_rate", "citation_presence", "CitationPresence"):
        if row.get(key, "") != "":
            return float(row[key])
    raise KeyError("Missing citation_presence/citation_presence_rate column")


def _float(row: dict[str, str], key: str) -> float:
    if row.get(key, "") == "":
        raise KeyError(f"Missing {key} column")
    return float(row[key])


def _optional_float(
    row: dict[str, str],
    key: str,
    warnings: list[str],
    model: str,
    setting: str,
) -> float | None:
    if row.get(key, "") == "":
        warnings.append(f"{model}/{setting}: missing {key}; abstention shift left empty")
        return None
    return float(row[key])


def _diff_or_empty(left: float | None, right: float | None) -> float | str:
    if left is None or right is None:
        return ""
    return left - right


def _write_csv(rows: list[dict[str, Any]], path: Path, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(rows: list[dict[str, Any]], warnings: list[str], path: Path, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Decoupling Metrics", "", _to_markdown(rows, fields)]
    if warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in warnings)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _to_markdown(rows: list[dict[str, Any]], fields: list[str]) -> str:
    header = "| " + " | ".join(fields) + " |"
    separator = "| " + " | ".join(["---"] * len(fields)) + " |"
    body = [
        "| " + " | ".join(_format_value(row.get(field, "")) for field in fields) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _format_value(value: Any) -> str:
    if value == "":
        return ""
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


if __name__ == "__main__":
    main()
