"""Build DeepSeek full_5176 mode comparison and decoupling tables.

This script reads existing summary CSVs only. It does not call model APIs.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


RUNS = [
    {
        "model": "deepseek-chat",
        "setting": "clean",
        "summary": Path("outputs/tables/deepseek_chronoqa_full5176_clean_summary.csv"),
        "citation": Path("outputs/tables/deepseek_chronoqa_full5176_clean_citation_summary.csv"),
    },
    {
        "model": "deepseek-chat",
        "setting": "no_evidence",
        "summary": Path("outputs/tables/deepseek_chronoqa_full5176_no_evidence_summary.csv"),
        "citation": Path("outputs/tables/deepseek_chronoqa_full5176_no_evidence_citation_summary.csv"),
    },
    {
        "model": "deepseek-chat",
        "setting": "controlled_noisy",
        "summary": Path("outputs/tables/deepseek_chronoqa_full5176_controlled_noisy_summary.csv"),
        "citation": Path("outputs/tables/deepseek_chronoqa_full5176_controlled_noisy_citation_summary.csv"),
    },
]

COMPARISON_FIELDS = [
    "model",
    "setting",
    "sample_count",
    "char_f1",
    "ref_contain",
    "exact_contains",
    "citation_presence",
    "avg_citations",
    "invalid_citation_rate",
    "citation_validity",
    "abstention_rate",
    "abstention_count",
]

DECOUPLING_FIELDS = [
    "model",
    "CADG",
    "CVIG",
    "AES",
    "CES",
    "AbstentionShift_no_evidence",
    "AbstentionShift_controlled_noisy",
]


def main() -> None:
    comparison_rows = [comparison_row(run) for run in RUNS]
    comparison_csv = Path("outputs/tables/deepseek_mode_comparison_full5176.csv")
    comparison_md = Path("outputs/tables/deepseek_mode_comparison_full5176.md")
    write_rows(comparison_rows, comparison_csv, comparison_md, COMPARISON_FIELDS, "DeepSeek Full 5176 Mode Comparison")

    decoupling_rows = [decoupling_row(comparison_rows)]
    decoupling_csv = Path("outputs/tables/deepseek_decoupling_metrics_full5176.csv")
    decoupling_md = Path("outputs/tables/deepseek_decoupling_metrics_full5176.md")
    write_rows(decoupling_rows, decoupling_csv, decoupling_md, DECOUPLING_FIELDS, "DeepSeek Full 5176 Decoupling Metrics")

    print(f"Wrote {comparison_csv}")
    print(f"Wrote {comparison_md}")
    print(f"Wrote {decoupling_csv}")
    print(f"Wrote {decoupling_md}")
    for row in comparison_rows:
        print(row)
    for row in decoupling_rows:
        print(row)


def comparison_row(run: dict[str, Any]) -> dict[str, Any]:
    summary = read_first(run["summary"])
    citation = read_first(run["citation"])
    ref_contain = summary.get("exact_contains_rate", "")
    return {
        "model": run["model"],
        "setting": run["setting"],
        "sample_count": summary.get("num_examples", ""),
        "char_f1": summary.get("avg_char_f1", ""),
        "ref_contain": ref_contain,
        "exact_contains": ref_contain,
        "citation_presence": citation.get("citation_presence_rate", ""),
        "avg_citations": citation.get("avg_num_citations", ""),
        "invalid_citation_rate": citation.get("invalid_citation_rate", ""),
        "citation_validity": citation.get("citation_validity", ""),
        "abstention_rate": summary.get("abstention_rate", ""),
        "abstention_count": summary.get("abstention_count", ""),
    }


def decoupling_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_setting = {row["setting"]: row for row in rows}
    clean = by_setting["clean"]
    no_evidence = by_setting["no_evidence"]
    noisy = by_setting["controlled_noisy"]
    ref_noisy = to_float(noisy["ref_contain"])
    citation_noisy = to_float(noisy["citation_presence"])
    validity_noisy = to_float(noisy["citation_validity"])
    ref_clean = to_float(clean["ref_contain"])
    citation_clean = to_float(clean["citation_presence"])
    abst_clean = to_float(clean["abstention_rate"])
    return {
        "model": "deepseek-chat",
        "CADG": citation_noisy - ref_noisy,
        "CVIG": validity_noisy - ref_noisy,
        "AES": ref_clean - ref_noisy,
        "CES": citation_clean - citation_noisy,
        "AbstentionShift_no_evidence": to_float(no_evidence["abstention_rate"]) - abst_clean,
        "AbstentionShift_controlled_noisy": to_float(noisy["abstention_rate"]) - abst_clean,
    }


def read_first(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows[0]


def write_rows(rows: list[dict[str, Any]], csv_path: Path, md_path: Path, fields: list[str], title: str) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    md_path.write_text(f"# {title}\n\n" + markdown_table(rows, fields) + "\n", encoding="utf-8")


def markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> str:
    header = "| " + " | ".join(fields) + " |"
    separator = "| " + " | ".join("---" for _ in fields) + " |"
    body = ["| " + " | ".join(str(row.get(field, "")) for field in fields) + " |" for row in rows]
    return "\n".join([header, separator, *body])


def to_float(value: Any) -> float:
    return float(value)


if __name__ == "__main__":
    main()
