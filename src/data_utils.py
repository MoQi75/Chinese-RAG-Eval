"""中文 QA/RAG 数据读取与标准化工具。"""

from __future__ import annotations

import csv
import json
import ast
from pathlib import Path
from typing import Any, Iterable

import yaml


DATA_EXTENSIONS = {".json", ".jsonl", ".csv"}


DEFAULT_CONFIG: dict[str, Any] = {
    "dataset_name": "chronoqa",
    "raw_data_dir": "data/raw/chronoqa",
    "processed_output": "data/processed/chronoqa_pilot.jsonl",
    "pilot_size": 50,
    "download": {
        "enabled": True,
        "source_type": "auto",
        "urls": [],
        "hf_dataset": "",
        "github_repo": "czy1999/ChronoQA",
    },
}


def ensure_default_config(path: str | Path) -> dict[str, Any]:
    """如果配置文件不存在，创建一个最小可运行的默认配置。"""
    config_path = Path(path)
    if not config_path.exists():
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with config_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(_default_config_file(), f, allow_unicode=True, sort_keys=False)
        return load_config(config_path)
    return load_config(config_path)


def load_config(path: str | Path) -> dict[str, Any]:
    """读取 YAML 配置，并补齐数据准备所需的默认字段。

    返回值同时保留原始配置段，避免影响后续 generation/evaluation 脚本。
    """
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}

    result = dict(loaded)
    data_config = dict(DEFAULT_CONFIG)
    data_config.update(_extract_data_config(loaded))
    result.update(data_config)
    result["download"] = _extract_download_config(loaded)

    # 兼容旧脚本使用的 config["data"]["rag_inputs_path"] 等字段。
    data_section = dict(result.get("data", {}) if isinstance(result.get("data"), dict) else {})
    data_section.setdefault("dataset_name", data_config["dataset_name"])
    data_section.setdefault("raw_data_dir", data_config["raw_data_dir"])
    data_section.setdefault("raw_dir", str(Path(data_config["raw_data_dir"]).parent))
    data_section.setdefault("processed_output", data_config["processed_output"])
    data_section.setdefault("rag_inputs_path", data_config["processed_output"])
    data_section.setdefault("processed_dir", str(Path(data_config["processed_output"]).parent))
    data_section.setdefault("pilot_size", data_config["pilot_size"])
    result["data"] = data_section
    return result


def _extract_data_config(config: dict[str, Any]) -> dict[str, Any]:
    """兼容顶层配置和旧版 data.* 配置。"""
    data = config.get("data", {}) if isinstance(config.get("data"), dict) else {}
    extracted: dict[str, Any] = {}

    if "dataset_name" in config:
        extracted["dataset_name"] = config["dataset_name"]
    elif "dataset_name" in data:
        extracted["dataset_name"] = data["dataset_name"]

    if "raw_data_dir" in config:
        extracted["raw_data_dir"] = config["raw_data_dir"]
    elif "raw_data_dir" in data:
        extracted["raw_data_dir"] = data["raw_data_dir"]
    elif "raw_dir" in data:
        raw_dir = Path(data["raw_dir"])
        dataset_name = extracted.get("dataset_name", DEFAULT_CONFIG["dataset_name"])
        extracted["raw_data_dir"] = str(raw_dir / dataset_name)

    if "processed_output" in config:
        extracted["processed_output"] = config["processed_output"]
    elif "processed_output" in data:
        extracted["processed_output"] = data["processed_output"]
    elif "rag_inputs_path" in data:
        extracted["processed_output"] = data["rag_inputs_path"]

    if "pilot_size" in config:
        extracted["pilot_size"] = config["pilot_size"]
    elif "pilot_size" in data:
        extracted["pilot_size"] = data["pilot_size"]

    return extracted


def _extract_download_config(config: dict[str, Any]) -> dict[str, Any]:
    """读取下载配置，并补齐默认值。"""
    default_download = DEFAULT_CONFIG["download"]
    loaded_download = config.get("download", {})
    if not isinstance(loaded_download, dict):
        loaded_download = {}
    return {**default_download, **loaded_download}


def _default_config_file() -> dict[str, Any]:
    """生成写入磁盘的默认配置内容。"""
    return {
        **DEFAULT_CONFIG,
        "data": {
            "dataset_name": DEFAULT_CONFIG["dataset_name"],
            "raw_data_dir": DEFAULT_CONFIG["raw_data_dir"],
            "raw_dir": "data/raw",
            "processed_dir": "data/processed",
            "processed_output": DEFAULT_CONFIG["processed_output"],
            "rag_inputs_path": DEFAULT_CONFIG["processed_output"],
            "pilot_size": DEFAULT_CONFIG["pilot_size"],
        },
        "download": DEFAULT_CONFIG["download"],
    }


def read_json(path: str | Path) -> list[dict[str, Any]]:
    """读取 JSON 文件，支持顶层列表或包含 data/examples/items 的对象。"""
    with Path(path).open("r", encoding="utf-8") as f:
        obj = json.load(f)
    return _records_from_json_object(obj)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读取 UTF-8 JSONL 文件。"""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip().lstrip("\ufeff")
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} 第 {line_no} 行不是合法 JSON") from exc
            if isinstance(obj, dict):
                records.append(obj)
    return records


def read_csv(path: str | Path) -> list[dict[str, Any]]:
    """读取 CSV 文件，返回字典列表。"""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def read_data_file(path: str | Path) -> list[dict[str, Any]]:
    """根据扩展名读取 JSON、JSONL 或 CSV 数据文件。"""
    data_path = Path(path)
    suffix = data_path.suffix.lower()
    if suffix == ".json":
        return read_json(data_path)
    if suffix == ".jsonl":
        return read_jsonl(data_path)
    if suffix == ".csv":
        return read_csv(data_path)
    raise ValueError(f"不支持的数据文件类型：{data_path}")


def write_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> None:
    """将字典序列写入 UTF-8 JSONL。"""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def scan_data_files(raw_data_dir: str | Path) -> list[Path]:
    """扫描原始数据目录，查找 JSON、JSONL、CSV 文件。"""
    raw_dir = Path(raw_data_dir)
    if not raw_dir.exists():
        return []
    return sorted(
        path
        for path in raw_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in DATA_EXTENSIONS
    )


def preview_examples(path: str | Path, n: int = 3) -> None:
    """打印前 n 条样本和字段名，便于快速检查原始数据。"""
    try:
        records = read_data_file(path)
    except Exception as exc:
        print(f"无法预览 {path}: {exc}")
        return

    print(f"预览文件：{path}")
    for idx, record in enumerate(records[:n], start=1):
        print(f"样本 {idx} 字段：{list(record.keys())}")
        print(json.dumps(record, ensure_ascii=False, indent=2)[:1200])


def normalize_example(example: dict[str, Any], dataset_name: str, idx: int) -> dict[str, Any]:
    """将不同来源的 QA/RAG 样本尽量归一化为统一 schema。"""
    question = _first_text(example, ["question", "query", "q"])
    reference_answer = _first_answer(
        example, ["answer", "answers", "reference_answer", "gold_answer"]
    )
    passage_values = _first_present(
        example,
        [
            "passage",
            "passages",
            "context",
            "contexts",
            "documents",
            "evidence",
            "golden_chunks",
            "gold_chunks",
        ],
    )
    passages = _normalize_passages(passage_values)

    raw_id = _first_text(example, ["id", "qid", "question_id", "uid"])
    normalized_id = raw_id or f"{dataset_name}_{idx:06d}"

    return {
        "id": str(normalized_id),
        "dataset": dataset_name,
        "question": question,
        "passages": passages,
        "reference_answer": reference_answer,
        "metadata": {
            "source_index": idx,
            "source_id": raw_id,
            "source_fields": sorted(str(key) for key in example.keys()),
            "passage_quality": _passage_quality(passages),
        },
    }


def _records_from_json_object(obj: Any) -> list[dict[str, Any]]:
    """从常见 JSON 结构中抽取样本列表。"""
    if isinstance(obj, list):
        return [item for item in obj if isinstance(item, dict)]
    if isinstance(obj, dict):
        for key in ("data", "examples", "items", "records"):
            value = obj.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [obj]
    return []


def _first_present(example: dict[str, Any], keys: list[str]) -> Any:
    """按候选字段名返回第一个非空值。"""
    lower_to_key = {str(key).lower(): key for key in example.keys()}
    for key in keys:
        source_key = lower_to_key.get(key.lower())
        if source_key is None:
            continue
        value = example.get(source_key)
        if value not in (None, "", [], {}):
            return value
    return None


def _first_text(example: dict[str, Any], keys: list[str]) -> str:
    value = _first_present(example, keys)
    return _to_text(value)


def _first_answer(example: dict[str, Any], keys: list[str]) -> str:
    value = _first_present(example, keys)
    if isinstance(value, list):
        texts = [_to_text(item) for item in value]
        return "；".join(text for text in texts if text)
    return _to_text(value)


def _normalize_passages(value: Any) -> list[dict[str, str]]:
    """把字符串、列表或文档对象统一为 passages 列表。"""
    if value in (None, "", [], {}):
        return []

    # CSV 中常见的列表字段会被读成字符串，这里尽量还原为真实列表。
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                value = parsed
        except (SyntaxError, ValueError):
            pass

    items = value if isinstance(value, list) else [value]
    passages: list[dict[str, str]] = []
    for idx, item in enumerate(items, start=1):
        text = _passage_text(item)
        if text:
            passages.append({"pid": f"p{idx}", "text": text})
    return passages


def _passage_quality(passages: list[dict[str, str]]) -> str:
    """给证据段落打轻量质量标记；不用于过滤样本。"""
    if not passages:
        return "empty"
    if any(len(str(passage.get("text") or "").strip()) < 20 for passage in passages):
        return "short"
    return "normal"


def _passage_text(item: Any) -> str:
    if isinstance(item, dict):
        text = _first_text(item, ["text", "content", "passage", "context", "document", "evidence"])
        if text:
            return text
        # 有些公开数据把标题和正文分开放置。
        title = _first_text(item, ["title"])
        body = _first_text(item, ["body"])
        return " ".join(part for part in [title, body] if part).strip()
    return _to_text(item)


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, dict):
        for key in ("text", "answer", "content", "value"):
            if key in value:
                return _to_text(value[key])
    return str(value).strip()
