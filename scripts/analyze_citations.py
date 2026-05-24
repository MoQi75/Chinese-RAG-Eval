"""Rule-based citation diagnostics for generated RAG answers.

This script only reads generation JSONL files and writes diagnostics. It does
not call model APIs.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_utils import read_jsonl, write_jsonl


CITATION_PATTERN = re.compile(r"\[(p?\d+)\]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze citation markers in generation JSONL")
    parser.add_argument(
        "--input",
        default="outputs/generations/deepseek_chronoqa_pilot_50.jsonl",
        help="Input generation JSONL path",
    )
    parser.add_argument(
        "--output",
        default="outputs/evaluations/deepseek_chronoqa_pilot_50_citation_diag.jsonl",
        help="Output per-example citation diagnostics JSONL path",
    )
    parser.add_argument(
        "--summary",
        default="outputs/tables/deepseek_chronoqa_pilot_50_citation_summary.csv",
        help="Output citation summary CSV path",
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
        records = read_jsonl(input_path)
    except Exception as exc:
        print(f"Failed to read input file: {exc}")
        return

    diagnostics = [_diagnose_record(record) for record in records]
    summary_records = _filter_error_records(diagnostics) if args.exclude_errors else diagnostics
    summary = _summarize(
        diagnostics=summary_records,
        total_examples=len(diagnostics),
        excluded_error_examples=len(diagnostics) - len(summary_records),
    )

    write_jsonl(diagnostics, output_path)
    _write_summary(summary, summary_path)

    print(f"Read examples: {len(records)}")
    print(f"Per-example citation diagnostics: {output_path}")
    print(f"Citation summary: {summary_path}")
    print(f"citation_presence_rate: {summary['citation_presence_rate']:.4f}")
    print(f"avg_num_citations: {summary['avg_num_citations']:.2f}")
    print(f"invalid_citation_rate: {summary['invalid_citation_rate']:.4f}")
    print(f"citation_validity: {summary['citation_validity']:.4f}")
    print(f"no_citation_count: {summary['no_citation_count']}")


def _diagnose_record(record: dict[str, Any]) -> dict[str, Any]:
    answer = str(record.get("generated_answer") or "")
    raw_citations = CITATION_PATTERN.findall(answer)
    cited_ids = [_normalize_citation_id(citation) for citation in raw_citations]
    valid_ids = set(_available_passage_ids(record))

    invalid_citations = [citation for citation in cited_ids if citation not in valid_ids]
    repeated_citations = _repeated_items(cited_ids)
    has_citation = bool(cited_ids)

    return {
        "id": record.get("id", ""),
        "has_citation": has_citation,
        "num_citations": len(cited_ids),
        "cited_ids": cited_ids,
        "valid_passage_ids": sorted(valid_ids),
        "invalid_citations": invalid_citations,
        "repeated_citations": repeated_citations,
        "citation_coverage_status": _coverage_status(
            has_citation=has_citation,
            invalid_citations=invalid_citations,
            repeated_citations=repeated_citations,
        ),
        "error": record.get("error", ""),
    }


def _available_passage_ids(record: dict[str, Any]) -> list[str]:
    """Return the passage IDs that were actually available to the model.

    If metadata.available_passage_ids exists, it is authoritative even when it
    is an empty list. This matters for no_evidence runs: an answer that emits
    [p1] must be invalid when no passages were provided.

    Older generation files may not have metadata.available_passage_ids at all;
    only in that compatibility case do we fall back to cited_passage_ids.
    """
    metadata = record.get("metadata") or {}
    if "available_passage_ids" in metadata:
        available_ids = metadata.get("available_passage_ids")
        if isinstance(available_ids, list):
            return [str(pid) for pid in available_ids]
        return []

    cited_ids = record.get("cited_passage_ids") or []
    return [str(pid) for pid in cited_ids if str(pid)]


def _normalize_citation_id(citation: str) -> str:
    citation = citation.strip().lower()
    if citation.startswith("p"):
        return citation
    return f"p{citation}"


def _repeated_items(items: list[str]) -> list[str]:
    seen: set[str] = set()
    repeated: list[str] = []
    for item in items:
        if item in seen and item not in repeated:
            repeated.append(item)
        seen.add(item)
    return repeated


def _coverage_status(
    has_citation: bool,
    invalid_citations: list[str],
    repeated_citations: list[str],
) -> str:
    if not has_citation:
        return "no_citation"
    if invalid_citations:
        return "has_invalid_citation"
    if repeated_citations:
        return "valid_with_repetition"
    return "valid"


def _filter_error_records(diagnostics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in diagnostics if not item.get("error")]


def _summarize(
    diagnostics: list[dict[str, Any]],
    total_examples: int,
    excluded_error_examples: int,
) -> dict[str, float | int]:
    total = len(diagnostics)
    if total == 0:
        return {
            "num_examples": 0,
            "total_examples": total_examples,
            "evaluated_examples": 0,
            "excluded_error_examples": excluded_error_examples,
            "citation_presence_rate": 0.0,
            "avg_num_citations": 0.0,
            "invalid_citation_rate": 0.0,
            "citation_validity": 1.0,
            "no_citation_count": 0,
        }

    no_citation_count = sum(1 for item in diagnostics if not item["has_citation"])
    invalid_count = sum(1 for item in diagnostics if item["invalid_citations"])
    total_citations = sum(int(item["num_citations"]) for item in diagnostics)
    invalid_citation_rate = invalid_count / total
    return {
        "num_examples": total,
        "total_examples": total_examples,
        "evaluated_examples": total,
        "excluded_error_examples": excluded_error_examples,
        "citation_presence_rate": (total - no_citation_count) / total,
        "avg_num_citations": total_citations / total,
        "invalid_citation_rate": invalid_citation_rate,
        "citation_validity": 1 - invalid_citation_rate,
        "no_citation_count": no_citation_count,
    }


def _write_summary(summary: dict[str, float | int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)


if __name__ == "__main__":
    main()
