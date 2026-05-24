"""打印 DeepSeek pilot 实验中的典型诊断案例。

只做读取和展示，不调用模型 API，也不进行人工标注。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_utils import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="展示 RAG 诊断案例")
    parser.add_argument(
        "--generations",
        default="outputs/generations/deepseek_chronoqa_pilot_50.jsonl",
        help="generation JSONL 路径",
    )
    parser.add_argument(
        "--evaluations",
        default="outputs/evaluations/deepseek_chronoqa_pilot_50_eval.jsonl",
        help="evaluation JSONL 路径",
    )
    parser.add_argument(
        "--citations",
        default="outputs/evaluations/deepseek_chronoqa_pilot_50_citation_diag.jsonl",
        help="citation diagnostic JSONL 路径",
    )
    parser.add_argument("--max-cases", type=int, default=5, help="每类最多展示多少条")
    parser.add_argument(
        "--ids",
        nargs="*",
        default=None,
        help="只打印指定 id；设置后不再按诊断类别筛选",
    )
    args = parser.parse_args()

    generations = _load_by_id(args.generations)
    evaluations = _load_by_id(args.evaluations)
    citations = _load_by_id(args.citations)

    if not generations:
        print("未读取到 generation 数据。")
        return

    if args.ids:
        _print_case_group(
            "selected_ids",
            args.ids,
            generations,
            evaluations,
            citations,
            max_cases=len(args.ids),
        )
        return

    no_citation = [
        item_id
        for item_id, citation in citations.items()
        if citation.get("citation_coverage_status") == "no_citation"
    ]
    valid_with_repetition = [
        item_id
        for item_id, citation in citations.items()
        if citation.get("citation_coverage_status") == "valid_with_repetition"
    ]
    mismatch_with_citation = [
        item_id
        for item_id, evaluation in evaluations.items()
        if not evaluation.get("exact_contains") and citations.get(item_id, {}).get("has_citation")
    ]

    _print_case_group("no_citation", no_citation, generations, evaluations, citations, args.max_cases)
    _print_case_group(
        "valid_with_repetition",
        valid_with_repetition,
        generations,
        evaluations,
        citations,
        args.max_cases,
    )
    _print_case_group(
        "mismatch_with_citation",
        mismatch_with_citation,
        generations,
        evaluations,
        citations,
        args.max_cases,
    )


def _load_by_id(path: str | Path) -> dict[str, dict[str, Any]]:
    input_path = Path(path)
    if not input_path.exists():
        print(f"文件不存在，已跳过：{input_path}")
        return {}
    records = read_jsonl(input_path)
    return {str(record.get("id")): record for record in records if record.get("id")}


def _print_case_group(
    title: str,
    item_ids: list[str],
    generations: dict[str, dict[str, Any]],
    evaluations: dict[str, dict[str, Any]],
    citations: dict[str, dict[str, Any]],
    max_cases: int,
) -> None:
    print("\n" + "=" * 100)
    print(f"{title}：共 {len(item_ids)} 条，展示前 {min(len(item_ids), max_cases)} 条")
    print("=" * 100)

    for item_id in item_ids[:max_cases]:
        generation = generations.get(item_id, {})
        evaluation = evaluations.get(item_id, {})
        citation = citations.get(item_id, {})

        print(f"\nid: {item_id}")
        print(f"question: {generation.get('question', '')}")
        print(f"reference_answer: {generation.get('reference_answer', '')}")
        print(f"generated_answer: {generation.get('generated_answer', '')}")
        print("passages:")
        _print_passages(generation)
        print(f"char_f1: {evaluation.get('char_f1', '')}")
        print(f"exact_contains: {evaluation.get('exact_contains', '')}")
        print("citation diagnosis:")
        print(json.dumps(citation, ensure_ascii=False, indent=2))


def _print_passages(generation: dict[str, Any]) -> None:
    # generation 文件不保存完整 passages，只保存了可用 passage id；这里打印可诊断的元信息。
    metadata = generation.get("metadata") or {}
    passage_ids = metadata.get("available_passage_ids", [])
    print(f"  available_passage_ids: {passage_ids}")
    print(f"  num_passages: {metadata.get('num_passages', '')}")
    print(f"  passage_quality: {metadata.get('passage_quality', '')}")


if __name__ == "__main__":
    main()
