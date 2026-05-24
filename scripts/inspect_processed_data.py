"""检查已标准化的 RAG JSONL 数据质量。"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_utils import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="检查 processed JSONL 数据质量")
    parser.add_argument(
        "--input",
        default="data/processed/chronoqa_pilot.jsonl",
        help="待检查的 JSONL 文件路径",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"输入文件不存在：{input_path}")
        print("请先运行：python scripts/build_rag_inputs.py --config configs/default.yaml")
        return

    try:
        records = read_jsonl(input_path)
    except Exception as exc:
        print(f"读取输入文件失败：{exc}")
        return

    print("=" * 80)
    print("数据质量报告")
    print("=" * 80)
    print(f"输入文件：{input_path}")
    print(f"总样本数：{len(records)}")

    if not records:
        print("数据为空，无法继续统计。")
        return

    print("\n前 5 条样本预览")
    print("-" * 80)
    for idx, record in enumerate(records[:5], start=1):
        _print_record_preview(idx, record)

    stats = _compute_stats(records)
    issues = _inspect_issues(records)

    print("\n基础统计")
    print("-" * 80)
    print(f"平均 passage 数量：{stats['avg_passage_count']:.2f}")
    print(f"question 平均长度：{stats['avg_question_len']:.2f}")
    print(f"reference_answer 平均长度：{stats['avg_reference_answer_len']:.2f}")
    print(f"passage 平均长度：{stats['avg_passage_len']:.2f}")

    print("\n异常样本检查")
    print("-" * 80)
    print(f"空 question：{len(issues['empty_question'])}")
    print(f"空 reference_answer：{len(issues['empty_reference_answer'])}")
    print(f"空 passages：{len(issues['empty_passages'])}")
    print(f"passage text 为空：{len(issues['empty_passage_text'])}")
    print(f"passage text 少于 20 个字符：{len(issues['short_passage_text'])}")

    print("\n结论")
    print("-" * 80)
    total_issue_count = sum(len(values) for values in issues.values())
    if total_issue_count == 0:
        print("未发现上述结构性异常。")
    else:
        print(f"共发现 {total_issue_count} 个结构性异常标记。")
        print("异常样本 id 示例：")
        for issue_name, ids in issues.items():
            if ids:
                print(f"- {issue_name}: {', '.join(ids[:5])}")


def _print_record_preview(idx: int, record: dict[str, Any]) -> None:
    passages = record.get("passages") or []
    first_passage = passages[0] if passages and isinstance(passages[0], dict) else {}
    first_text = str(first_passage.get("text") or "")

    print(f"\n样本 {idx}")
    print(f"id: {record.get('id', '')}")
    print(f"dataset: {record.get('dataset', '')}")
    print(f"question: {record.get('question', '')}")
    print(f"reference_answer: {record.get('reference_answer', '')}")
    print(f"passages 数量: {len(passages) if isinstance(passages, list) else 0}")
    print(f"第一个 passage 前 300 字: {first_text[:300]}")
    print("metadata:")
    print(json.dumps(record.get("metadata", {}), ensure_ascii=False, indent=2))


def _compute_stats(records: list[dict[str, Any]]) -> dict[str, float]:
    passage_counts: list[int] = []
    question_lengths: list[int] = []
    answer_lengths: list[int] = []
    passage_lengths: list[int] = []

    for record in records:
        question_lengths.append(len(str(record.get("question") or "")))
        answer_lengths.append(len(str(record.get("reference_answer") or "")))

        passages = record.get("passages") or []
        if not isinstance(passages, list):
            passages = []
        passage_counts.append(len(passages))

        for passage in passages:
            if isinstance(passage, dict):
                passage_lengths.append(len(str(passage.get("text") or "")))

    return {
        "avg_passage_count": _mean(passage_counts),
        "avg_question_len": _mean(question_lengths),
        "avg_reference_answer_len": _mean(answer_lengths),
        "avg_passage_len": _mean(passage_lengths),
    }


def _inspect_issues(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    issues: dict[str, list[str]] = {
        "empty_question": [],
        "empty_reference_answer": [],
        "empty_passages": [],
        "empty_passage_text": [],
        "short_passage_text": [],
    }

    for idx, record in enumerate(records, start=1):
        record_id = str(record.get("id") or f"row_{idx}")

        if not str(record.get("question") or "").strip():
            issues["empty_question"].append(record_id)
        if not str(record.get("reference_answer") or "").strip():
            issues["empty_reference_answer"].append(record_id)

        passages = record.get("passages") or []
        if not isinstance(passages, list) or not passages:
            issues["empty_passages"].append(record_id)
            continue

        for passage in passages:
            text = ""
            if isinstance(passage, dict):
                text = str(passage.get("text") or "").strip()
            if not text:
                issues["empty_passage_text"].append(record_id)
            elif len(text) < 20:
                issues["short_passage_text"].append(record_id)

    return issues


def _mean(values: list[int]) -> float:
    if not values:
        return 0.0
    return float(statistics.mean(values))


if __name__ == "__main__":
    main()
