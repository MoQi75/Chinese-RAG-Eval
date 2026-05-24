"""重跑指定样本并替换 generation JSONL 中的对应记录。

用于修复少量 API error 或空答案样本，不会重跑整组实验。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.run_generation import (
    _canonical_generator,
    _generate_record,
    _prepare_generation_examples,
    _prepare_openai_client,
)
from src.data_utils import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="重跑并替换少量 generation 样本")
    parser.add_argument("--input", default="data/processed/chronoqa_pilot.jsonl")
    parser.add_argument("--generation", required=True, help="需要被替换记录的 generation JSONL")
    parser.add_argument("--ids", nargs="+", required=True, help="需要重跑的样本 id")
    parser.add_argument("--generator", default="openai_compatible_rag")
    parser.add_argument("--model", default="qwen3.5-flash")
    parser.add_argument("--base-url", default=None)
    parser.add_argument(
        "--api-mode",
        default="chat_completions",
        choices=["responses", "chat_completions"],
    )
    parser.add_argument(
        "--rag-mode",
        default="clean",
        choices=["clean", "no_evidence", "first_only", "noisy"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--request-timeout", type=float, default=90.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=5.0)
    args = parser.parse_args()

    input_path = Path(args.input)
    generation_path = Path(args.generation)
    if not input_path.exists():
        print(f"输入文件不存在：{input_path}")
        return
    if not generation_path.exists():
        print(f"generation 文件不存在：{generation_path}")
        return

    source_examples = read_jsonl(input_path)
    existing_records = read_jsonl(generation_path)
    requested_ids = set(args.ids)
    selected = [example for example in source_examples if example.get("id") in requested_ids]
    missing = sorted(requested_ids - {example.get("id") for example in selected})
    if missing:
        print(f"这些 id 不在输入数据中，已跳过：{missing}")

    generation_examples = _prepare_generation_examples(selected, args.rag_mode, args.seed)
    generator = _canonical_generator(args.generator)
    openai_client, openai_error = _prepare_openai_client(
        generator, args.base_url, args.request_timeout
    )

    replacements: dict[str, dict[str, Any]] = {}
    for example in generation_examples:
        record = _generate_record(
            example=example,
            generator=generator,
            model=args.model,
            api_mode=args.api_mode,
            rag_mode=args.rag_mode,
            openai_client=openai_client,
            openai_error=openai_error,
            request_timeout=args.request_timeout,
            max_retries=args.max_retries,
            retry_sleep=args.retry_sleep,
        )
        replacements[str(record.get("id"))] = record
        status = "error" if record.get("error") else "ok"
        print(f"重跑完成：{record.get('id')} ({status})")

    merged = [replacements.get(str(record.get("id")), record) for record in existing_records]
    write_jsonl(merged, generation_path)
    print(f"已替换 {len(replacements)} 条记录：{generation_path}")


if __name__ == "__main__":
    main()
