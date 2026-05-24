"""Build full processed ChronoQA JSONL from the raw JSON file.

This script intentionally reads only data/raw/chronoqa/chronoqa.json so that
the parallel CSV copy is not duplicated.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_utils import normalize_example, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Build full processed ChronoQA JSONL")
    parser.add_argument("--input", default="data/raw/chronoqa/chronoqa.json")
    parser.add_argument("--output", default="data/processed/chronoqa_full_5176.jsonl")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    raw_records = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(raw_records, list):
        raise ValueError(f"Expected a JSON list in {input_path}")

    records: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_records, start=1):
        if not isinstance(raw, dict):
            continue
        record = normalize_example(raw, "chronoqa", idx)
        records.append(record)

    write_jsonl(records, output_path)
    summary = summarize(records)
    print_summary(output_path, summary)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    ids = [str(row.get("id", "")) for row in records]
    expected_ids = [f"chronoqa_{idx:06d}" for idx in range(1, len(records) + 1)]
    passage_counts = Counter(len(row.get("passages") or []) for row in records)
    return {
        "sample_count": len(records),
        "id_min": ids[0] if ids else "",
        "id_max": ids[-1] if ids else "",
        "unique_ids": len(set(ids)),
        "ids_continuous": ids == expected_ids,
        "empty_question": sum(1 for row in records if not str(row.get("question", "")).strip()),
        "empty_reference_answer": sum(
            1 for row in records if not str(row.get("reference_answer", "")).strip()
        ),
        "empty_passages": sum(1 for row in records if not row.get("passages")),
        "passage_count_distribution": dict(sorted(passage_counts.items())),
    }


def print_summary(output_path: Path, summary: dict[str, Any]) -> None:
    print(f"output_path: {output_path}")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
