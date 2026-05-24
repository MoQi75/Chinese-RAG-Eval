"""Run generation in resumable shards and merge clean JSONL outputs.

This wrapper starts multiple independent run_generation.py processes. Each
process owns one shard input/output pair, so no two processes append to the
same JSONL file.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_utils import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Run generation across resumable shards")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--shard-dir", required=True)
    parser.add_argument("--shard-output-dir", required=True)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--generator", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-mode", default="chat_completions")
    parser.add_argument("--rag-mode", default="noisy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--request-timeout", type=float, default=90.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=5.0)
    parser.add_argument("--noisy-overlap-threshold", type=float, default=0.30)
    parser.add_argument("--noisy-max-attempts", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument(
        "--keep-existing-output",
        action="store_true",
        help="Include existing --output records as completed records during merge.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    shard_dir = Path(args.shard_dir)
    shard_output_dir = Path(args.shard_output_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_output_dir.mkdir(parents=True, exist_ok=True)

    examples = read_jsonl(input_path)
    input_ids = [str(row.get("id", "")) for row in examples]
    completed = load_clean_records(output_path) if args.keep_existing_output else []
    completed_ids = {str(row.get("id", "")) for row in completed if row.get("id")}

    shards = build_shards(examples, completed_ids, args.num_shards)
    shard_specs = write_shard_inputs(shards, shard_dir, shard_output_dir, output_path.stem)

    print(f"input_examples: {len(examples)}")
    print(f"existing_completed_records: {len(completed_ids)}")
    print(f"remaining_examples: {sum(len(rows) for rows in shards)}")
    print(f"num_shards: {args.num_shards}")
    print(f"concurrency: {args.concurrency}")

    if not args.merge_only:
        run_shards(args, shard_specs)

    merged, summary = merge_records(input_ids, completed, [spec["output"] for spec in shard_specs])
    temp_path = output_path.with_suffix(output_path.suffix + ".merge_tmp")
    write_jsonl(merged, temp_path)
    temp_path.replace(output_path)
    print("merge_summary:")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"merged_output: {output_path}")


def build_shards(
    examples: list[dict[str, Any]], completed_ids: set[str], num_shards: int
) -> list[list[dict[str, Any]]]:
    remaining = [row for row in examples if str(row.get("id", "")) not in completed_ids]
    shards: list[list[dict[str, Any]]] = [[] for _ in range(num_shards)]
    for idx, row in enumerate(remaining):
        shards[idx % num_shards].append(row)
    return shards


def write_shard_inputs(
    shards: list[list[dict[str, Any]]], shard_dir: Path, shard_output_dir: Path, stem: str
) -> list[dict[str, Path]]:
    specs: list[dict[str, Path]] = []
    width = len(str(max(len(shards) - 1, 0)))
    for idx, rows in enumerate(shards):
        label = f"shard{idx:0{width}d}of{len(shards)}"
        input_path = shard_dir / f"{stem}_{label}.jsonl"
        output_path = shard_output_dir / f"{stem}_{label}.jsonl"
        log_path = shard_output_dir / f"{stem}_{label}.log"
        write_jsonl(rows, input_path)
        specs.append({"input": input_path, "output": output_path, "log": log_path})
    return specs


def run_shards(args: argparse.Namespace, specs: list[dict[str, Path]]) -> None:
    pending = list(enumerate(specs))
    running: list[dict[str, Any]] = []
    failures: list[tuple[int, int]] = []
    concurrency = max(1, args.concurrency)
    while pending or running:
        while pending and len(running) < concurrency:
            idx, spec = pending.pop(0)
            command = shard_command(args, spec)
            log_file = spec["log"].open("a", encoding="utf-8")
            print(f"starting_shard: {idx} output={spec['output']}")
            proc = subprocess.Popen(
                command,
                cwd=Path.cwd(),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                env=os.environ.copy(),
            )
            running.append({"idx": idx, "proc": proc, "log": log_file, "spec": spec})
        time.sleep(2)
        still_running: list[dict[str, Any]] = []
        for item in running:
            code = item["proc"].poll()
            if code is None:
                still_running.append(item)
                continue
            item["log"].close()
            print(f"finished_shard: {item['idx']} exit_code={code}")
            if code != 0:
                failures.append((item["idx"], code))
        running = still_running
    if failures:
        raise SystemExit(f"Shard failures: {failures}")


def shard_command(args: argparse.Namespace, spec: dict[str, Path]) -> list[str]:
    command = [
        sys.executable,
        "scripts/run_generation.py",
        "--input",
        str(spec["input"]),
        "--output",
        str(spec["output"]),
        "--generator",
        args.generator,
        "--model",
        args.model,
        "--api-mode",
        args.api_mode,
        "--rag-mode",
        args.rag_mode,
        "--seed",
        str(args.seed),
        "--request-timeout",
        str(args.request_timeout),
        "--max-retries",
        str(args.max_retries),
        "--retry-sleep",
        str(args.retry_sleep),
        "--noisy-overlap-threshold",
        str(args.noisy_overlap_threshold),
        "--noisy-max-attempts",
        str(args.noisy_max_attempts),
    ]
    if args.base_url:
        command.extend(["--base-url", args.base_url])
    if args.resume or spec["output"].exists():
        command.append("--resume")
    return command


def merge_records(
    input_ids: list[str], existing: list[dict[str, Any]], shard_outputs: list[Path]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    by_id: dict[str, dict[str, Any]] = {}
    duplicate_ids = 0
    broken_lines = 0
    total_rows = 0
    for record in existing:
        row_id = str(record.get("id", ""))
        if not row_id:
            continue
        total_rows += 1
        if row_id in by_id:
            duplicate_ids += 1
            continue
        by_id[row_id] = record
    for path in shard_outputs:
        records, summary = scan_jsonl(path)
        broken_lines += summary["broken_lines"]
        for record in records:
            row_id = str(record.get("id", ""))
            if not row_id:
                continue
            total_rows += 1
            if row_id in by_id:
                duplicate_ids += 1
                continue
            by_id[row_id] = record
    merged = [by_id[row_id] for row_id in input_ids if row_id in by_id]
    summary = {
        "rows_seen": total_rows,
        "unique_ids": len(by_id),
        "duplicate_ids": duplicate_ids,
        "broken_lines": broken_lines,
        "missing_ids": len(input_ids) - len(merged),
        "merged_rows": len(merged),
        "empty_answers": sum(1 for row in merged if not str(row.get("generated_answer", "")).strip()),
        "error_records": sum(1 for row in merged if row.get("metadata", {}).get("error")),
    }
    return merged, summary


def load_clean_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records, _summary = scan_jsonl(path)
    by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        row_id = str(record.get("id", ""))
        if row_id and row_id not in by_id:
            by_id[row_id] = record
    return list(by_id.values())


def scan_jsonl(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    records: list[dict[str, Any]] = []
    broken = 0
    if not path.exists():
        return records, {"broken_lines": 0}
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                broken += 1
                continue
            if isinstance(obj, dict):
                records.append(obj)
    return records, {"broken_lines": broken}


if __name__ == "__main__":
    main()
