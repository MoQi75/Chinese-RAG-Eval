"""Create a fixed random ChronoQA sample from processed full JSONL."""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_utils import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample processed ChronoQA records")
    parser.add_argument("--input", default="data/processed/chronoqa_full_5176.jsonl")
    parser.add_argument("--output", default="data/processed/chronoqa_random2000_seed42.jsonl")
    parser.add_argument("--ids-output", default="data/processed/chronoqa_random2000_seed42_ids.txt")
    parser.add_argument("--sample-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    ids_output_path = Path(args.ids_output)
    records = read_jsonl(input_path)
    if args.sample_size > len(records):
        raise ValueError(f"sample-size {args.sample_size} exceeds input size {len(records)}")

    rng = random.Random(args.seed)
    selected_indices = sorted(rng.sample(range(len(records)), args.sample_size))
    sample = [records[idx] for idx in selected_indices]

    write_jsonl(sample, output_path)
    ids_output_path.parent.mkdir(parents=True, exist_ok=True)
    ids_output_path.write_text(
        "\n".join(str(row.get("id", "")) for row in sample) + "\n",
        encoding="utf-8",
    )

    summary = summarize(records, sample)
    print(f"output_path: {output_path}")
    print(f"ids_output_path: {ids_output_path}")
    for key, value in summary.items():
        print(f"{key}: {value}")


def summarize(full: list[dict[str, Any]], sample: list[dict[str, Any]]) -> dict[str, Any]:
    ids = [str(row.get("id", "")) for row in sample]
    prefix_ids = [str(row.get("id", "")) for row in full[: len(sample)]]
    passage_counts = Counter(len(row.get("passages") or []) for row in sample)
    answer_type_counts = Counter(
        metadata_value(row, "answer_type") for row in sample if metadata_value(row, "answer_type")
    )
    temporal_type_counts = Counter(
        metadata_value(row, "temporal_type")
        for row in sample
        if metadata_value(row, "temporal_type")
    )
    temporal_scope_counts = Counter(
        metadata_value(row, "temporal_scope")
        for row in sample
        if metadata_value(row, "temporal_scope")
    )
    temporal_granularity_counts = Counter(
        metadata_value(row, "temporal_granularity")
        for row in sample
        if metadata_value(row, "temporal_granularity")
    )
    return {
        "sample_count": len(sample),
        "unique_ids": len(set(ids)),
        "id_min": min(ids) if ids else "",
        "id_max": max(ids) if ids else "",
        "matches_prefix_sample": ids == prefix_ids,
        "same_set_as_prefix": set(ids) == set(prefix_ids),
        "passage_count_distribution": dict(sorted(passage_counts.items())),
        "answer_type_distribution": dict(answer_type_counts.most_common()),
        "temporal_type_distribution": dict(temporal_type_counts.most_common()),
        "temporal_scope_distribution": dict(temporal_scope_counts.most_common()),
        "temporal_granularity_distribution": dict(temporal_granularity_counts.most_common()),
    }


def metadata_value(row: dict[str, Any], key: str) -> str:
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    source = metadata.get("raw_record") if isinstance(metadata.get("raw_record"), dict) else None
    if source and source.get(key) not in (None, ""):
        return str(source.get(key))
    # Current normalized records keep source_fields but not the raw values. For
    # ChronoQA, these typed attributes are not available unless added upstream.
    return ""


if __name__ == "__main__":
    main()
