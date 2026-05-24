"""Build model comparison tables for controlled-noisy experiments.

This script reads existing CSV/JSONL artifacts only. It does not call model
APIs and does not modify old comparison files.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.analyze_abstention_citation_coupling import summarize as summarize_coupling
from src.data_utils import read_jsonl


MODE_FIELDS = [
    "model",
    "setting",
    "sample_count",
    "char_f1",
    "ref_contain",
    "citation_presence",
    "avg_citations",
    "invalid_citation_rate",
    "citation_validity",
    "abstention_rate",
    "abstention_count",
]

COUPLING_FIELDS = [
    "model",
    "setting",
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


RUNS = [
    {
        "model": "qwen3.5-flash",
        "setting": "clean",
        "eval_summary": "outputs/tables/qwen35flash_chronoqa_pilot_500_summary.csv",
        "citation_summary": "outputs/tables/qwen35flash_chronoqa_pilot_500_citation_summary.csv",
        "eval_jsonl": "outputs/evaluations/qwen35flash_chronoqa_pilot_500_clean_eval.jsonl",
        "citation_jsonl": "outputs/evaluations/qwen35flash_chronoqa_pilot_500_clean_citation_diag.jsonl",
    },
    {
        "model": "qwen3.5-flash",
        "setting": "no_evidence",
        "eval_summary": "outputs/tables/qwen35flash_chronoqa_pilot_500_no_evidence_summary.csv",
        "citation_summary": "outputs/tables/qwen35flash_chronoqa_pilot_500_no_evidence_citation_summary.csv",
        "eval_jsonl": "outputs/evaluations/qwen35flash_chronoqa_pilot_500_no_evidence_eval.jsonl",
        "citation_jsonl": "outputs/evaluations/qwen35flash_chronoqa_pilot_500_no_evidence_citation_diag.jsonl",
    },
    {
        "model": "qwen3.5-flash",
        "setting": "controlled_noisy",
        "eval_summary": "outputs/tables/qwen_controlled_noisy_500_api_summary.csv",
        "citation_summary": "outputs/tables/qwen_controlled_noisy_500_api_citation_summary.csv",
        "eval_jsonl": "outputs/evaluations/qwen_controlled_noisy_500_api_eval.jsonl",
        "citation_jsonl": "outputs/evaluations/qwen_controlled_noisy_500_api_citation_diag.jsonl",
    },
    {
        "model": "deepseek-chat",
        "setting": "clean",
        "eval_summary": "outputs/tables/deepseek_chronoqa_pilot_500_summary.csv",
        "citation_summary": "outputs/tables/deepseek_chronoqa_pilot_500_citation_summary.csv",
        "eval_jsonl": "outputs/evaluations/deepseek_chronoqa_pilot_500_clean_eval.jsonl",
        "citation_jsonl": "outputs/evaluations/deepseek_chronoqa_pilot_500_clean_citation_diag.jsonl",
    },
    {
        "model": "deepseek-chat",
        "setting": "no_evidence",
        "eval_summary": "outputs/tables/deepseek_chronoqa_pilot_500_no_evidence_summary.csv",
        "citation_summary": "outputs/tables/deepseek_chronoqa_pilot_500_no_evidence_citation_summary.csv",
        "eval_jsonl": "outputs/evaluations/deepseek_chronoqa_pilot_500_no_evidence_eval.jsonl",
        "citation_jsonl": "outputs/evaluations/deepseek_chronoqa_pilot_500_no_evidence_citation_diag.jsonl",
    },
    {
        "model": "deepseek-chat",
        "setting": "controlled_noisy",
        "eval_summary": "outputs/tables/deepseek_controlled_noisy_500_api_summary.csv",
        "citation_summary": "outputs/tables/deepseek_controlled_noisy_500_api_citation_summary.csv",
        "eval_jsonl": "outputs/evaluations/deepseek_controlled_noisy_500_api_eval.jsonl",
        "citation_jsonl": "outputs/evaluations/deepseek_controlled_noisy_500_api_citation_diag.jsonl",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build controlled-noisy model comparison artifacts")
    parser.add_argument(
        "--mode-output",
        default="outputs/tables/model_mode_comparison_500_controlled_noisy.csv",
    )
    parser.add_argument(
        "--mode-markdown",
        default="outputs/tables/model_mode_comparison_500_controlled_noisy.md",
    )
    parser.add_argument(
        "--coupling-output",
        default="outputs/tables/abstention_citation_coupling_500_controlled_noisy.csv",
    )
    parser.add_argument(
        "--coupling-markdown",
        default="outputs/tables/abstention_citation_coupling_500_controlled_noisy.md",
    )
    args = parser.parse_args()

    mode_rows = [_build_mode_row(run) for run in RUNS]
    coupling_rows = [_build_coupling_row(run) for run in RUNS]

    _write_csv(mode_rows, Path(args.mode_output), MODE_FIELDS)
    _write_markdown(mode_rows, Path(args.mode_markdown), MODE_FIELDS, "Controlled-Noisy Model Comparison")
    _write_csv(coupling_rows, Path(args.coupling_output), COUPLING_FIELDS)
    _write_markdown(
        coupling_rows,
        Path(args.coupling_markdown),
        COUPLING_FIELDS,
        "Controlled-Noisy Abstention-Citation Coupling",
    )

    print(f"Wrote mode comparison: {args.mode_output}")
    print(f"Wrote coupling comparison: {args.coupling_output}")
    print(_to_markdown(mode_rows, MODE_FIELDS))


def _build_mode_row(run: dict[str, str]) -> dict[str, Any]:
    eval_row = _read_single_csv(run["eval_summary"])
    citation_row = _read_single_csv(run["citation_summary"])
    invalid_rate = citation_row.get("invalid_citation_rate", "")
    citation_validity = citation_row.get("citation_validity", "")
    if citation_validity == "" and invalid_rate != "":
        citation_validity = str(1 - float(invalid_rate))
    return {
        "model": run["model"],
        "setting": run["setting"],
        "sample_count": eval_row.get("num_examples", ""),
        "char_f1": eval_row.get("avg_char_f1", ""),
        "ref_contain": eval_row.get("exact_contains_rate", ""),
        "citation_presence": citation_row.get("citation_presence_rate", ""),
        "avg_citations": citation_row.get("avg_num_citations", ""),
        "invalid_citation_rate": invalid_rate,
        "citation_validity": citation_validity,
        "abstention_rate": eval_row.get("abstention_rate", ""),
        "abstention_count": eval_row.get("abstention_count", ""),
    }


def _build_coupling_row(run: dict[str, str]) -> dict[str, Any]:
    summary = summarize_coupling(read_jsonl(run["eval_jsonl"]), read_jsonl(run["citation_jsonl"]))
    return {"model": run["model"], "setting": run["setting"], **summary}


def _read_single_csv(path: str | Path) -> dict[str, str]:
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input file: {input_path}")
    with input_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"CSV is empty: {input_path}")
    return rows[0]


def _write_csv(rows: list[dict[str, Any]], path: Path, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(rows: list[dict[str, Any]], path: Path, fields: list[str], title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {title}\n\n" + _to_markdown(rows, fields) + "\n", encoding="utf-8")


def _to_markdown(rows: list[dict[str, Any]], fields: list[str]) -> str:
    header = "| " + " | ".join(fields) + " |"
    separator = "| " + " | ".join(["---"] * len(fields)) + " |"
    body = [
        "| " + " | ".join(_format(row.get(field, "")) for field in fields) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _format(value: Any) -> str:
    if value == "":
        return ""
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


if __name__ == "__main__":
    main()
