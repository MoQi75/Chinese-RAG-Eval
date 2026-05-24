"""将公开中文 QA/RAG 原始样本转换为统一 JSONL schema。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_utils import (
    ensure_default_config,
    normalize_example,
    read_data_file,
    scan_data_files,
    write_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="构建统一格式的 RAG 输入 JSONL")
    parser.add_argument("--config", default="configs/default.yaml", help="配置文件路径")
    args = parser.parse_args()

    config = ensure_default_config(args.config)
    dataset_name = str(config["dataset_name"])
    raw_data_dir = Path(config["raw_data_dir"])
    output_path = Path(config["processed_output"])
    pilot_size = int(config["pilot_size"])

    data_files = scan_data_files(raw_data_dir)
    print("找到的数据文件：")
    if data_files:
        for path in data_files:
            print(f"- {path}")
    else:
        print(f"- 未找到数据文件，请先将 .json/.jsonl/.csv 放入 {raw_data_dir}")
        return

    raw_count = 0
    valid_count = 0
    normalized_records: list[dict] = []

    for path in data_files:
        try:
            records = read_data_file(path)
        except Exception as exc:
            print(f"读取失败，已跳过 {path}: {exc}")
            continue

        for record in records:
            raw_count += 1
            try:
                normalized = normalize_example(record, dataset_name, raw_count)
            except Exception as exc:
                print(f"样本标准化失败，已跳过：{exc}")
                continue

            if not _is_valid_normalized_example(normalized):
                continue

            valid_count += 1
            if len(normalized_records) < pilot_size:
                normalized_records.append(normalized)

    write_jsonl(normalized_records, output_path)

    print(f"原始样本数量：{raw_count}")
    print(f"有效样本数量：{valid_count}")
    print(f"导出样本数量：{len(normalized_records)}")
    print(f"输出文件路径：{output_path}")
    print("前 2 条标准化样本预览：")
    for record in normalized_records[:2]:
        print(json.dumps(record, ensure_ascii=False, indent=2))


def _is_valid_normalized_example(example: dict) -> bool:
    """过滤缺少 question、passage 或 reference_answer 的样本。"""
    return bool(
        example.get("question")
        and example.get("reference_answer")
        and example.get("passages")
    )


if __name__ == "__main__":
    main()
