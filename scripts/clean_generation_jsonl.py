"""Clean generation JSONL files.

The cleaner keeps the first complete JSON record for each id, ignores broken
lines, and reports diagnostics useful for safe resume.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


SUMMARY_FIELDS = [
    "rows",
    "unique_ids",
    "duplicate_ids",
    "broken_lines",
    "empty_answers",
    "error_records",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean a generation JSONL file")
    parser.add_argument("--input", required=True, help="Possibly dirty generation JSONL")
    parser.add_argument("--output", required=True, help="Clean generation JSONL output")
    args = parser.parse_args()

    records, summary = clean_generation_jsonl(Path(args.input))
    write_generation_jsonl(records, Path(args.output))
    print_summary(summary)
    print(f"Clean output: {args.output}")


def clean_generation_jsonl(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    summary = {field: 0 for field in SUMMARY_FIELDS}
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    if not path.exists():
        return records, summary

    with path.open("rb") as f:
        for raw_line in f:
            stripped = raw_line.strip()
            if not stripped:
                continue
            summary["rows"] += 1
            try:
                record = json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                summary["broken_lines"] += 1
                continue

            record_id = str(record.get("id", ""))
            if record_id in seen_ids:
                summary["duplicate_ids"] += 1
                continue
            seen_ids.add(record_id)
            records.append(record)

            if not str(record.get("generated_answer") or "").strip():
                summary["empty_answers"] += 1
            if record.get("error"):
                summary["error_records"] += 1

    summary["unique_ids"] = len(seen_ids)
    return records, summary


def write_generation_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("wb") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def print_summary(summary: dict[str, int]) -> None:
    for field in SUMMARY_FIELDS:
        print(f"{field}: {summary[field]}")


if __name__ == "__main__":
    main()
