"""准备公开中文 QA/RAG 数据。

脚本采用“能自动下载就自动下载，不能自动下载就提示手动下载”的策略：
- 用户显式配置 URL 时，尝试直接下载；
- 用户配置 Hugging Face dataset 时，尝试用 datasets 导出 split；
- 用户配置 GitHub 仓库时，只检测并尝试下载仓库中的轻量数据文件；
- 如果都没有拿到 JSON/JSONL/CSV 数据文件，不把流程视为崩溃。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_utils import DATA_EXTENSIONS, ensure_default_config, scan_data_files


MAX_GITHUB_DATA_FILE_BYTES = 50 * 1024 * 1024


def main() -> None:
    parser = argparse.ArgumentParser(description="准备中文 QA/RAG 原始数据")
    parser.add_argument("--config", default="configs/default.yaml", help="配置文件路径")
    args = parser.parse_args()

    config = ensure_default_config(args.config)
    raw_data_dir = Path(config["raw_data_dir"])
    raw_data_dir.mkdir(parents=True, exist_ok=True)

    data_files = scan_data_files(raw_data_dir)
    if data_files:
        print("已检测到本地数据文件，跳过下载。")
        _print_files(data_files)
        return

    download_config = config.get("download", {})
    if not download_config.get("enabled", True):
        print("配置中 download.enabled=false，已跳过自动下载。")
        _print_manual_instructions(raw_data_dir, download_config)
        return

    urls = download_config.get("urls") or []
    if urls:
        _download_from_urls(urls, raw_data_dir)
        data_files = scan_data_files(raw_data_dir)
        if data_files:
            print("已通过配置 URL 下载到本地数据文件。")
            _print_files(data_files)
            return

    hf_dataset = str(download_config.get("hf_dataset") or "").strip()
    if hf_dataset:
        _download_from_huggingface(hf_dataset, raw_data_dir)
        data_files = scan_data_files(raw_data_dir)
        if data_files:
            print("已通过 Hugging Face dataset 导出本地数据文件。")
            _print_files(data_files)
            return

    github_repo = str(download_config.get("github_repo") or "").strip()
    if github_repo:
        _try_github_repo(github_repo, raw_data_dir)
        data_files = scan_data_files(raw_data_dir)
        if data_files:
            print("已从 GitHub 仓库获取到本地数据文件。")
            _print_files(data_files)
            return

    _print_manual_instructions(raw_data_dir, download_config)


def _download_from_urls(urls: list[str], raw_data_dir: Path) -> None:
    """按用户显式配置的 URL 下载文件。"""
    requests = _import_requests()
    if requests is None:
        print("无法使用 URL 自动下载：未安装 requests。请运行：pip install requests")
        return

    for url in urls:
        if not isinstance(url, str) or not url.strip():
            continue

        filename = _filename_from_url(url)
        output_path = raw_data_dir / filename
        try:
            print(f"正在下载：{url}")
            with requests.get(url, stream=True, timeout=30) as response:
                response.raise_for_status()
                with output_path.open("wb") as f:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            print(f"已保存：{output_path}")
        except Exception as exc:
            print(f"下载失败，已跳过 {url}: {exc}")
            if output_path.exists():
                output_path.unlink()


def _download_from_huggingface(hf_dataset: str, raw_data_dir: Path) -> None:
    """尝试用 datasets.load_dataset 下载并导出 Hugging Face 数据集。"""
    try:
        from datasets import DatasetDict, load_dataset
    except ImportError:
        print("无法使用 Hugging Face 自动下载：未安装 datasets。请运行：pip install datasets")
        return

    try:
        print(f"正在尝试加载 Hugging Face dataset：{hf_dataset}")
        dataset = load_dataset(hf_dataset)
    except Exception as exc:
        print(f"Hugging Face dataset 加载失败，已跳过：{exc}")
        return

    try:
        if isinstance(dataset, DatasetDict):
            for split_name, split_data in dataset.items():
                output_path = raw_data_dir / f"{_safe_name(split_name)}.jsonl"
                split_data.to_json(str(output_path), force_ascii=False)
                print(f"已导出 split {split_name}: {output_path}")
        else:
            output_path = raw_data_dir / "hf_dataset.jsonl"
            dataset.to_json(str(output_path), force_ascii=False)
            print(f"已导出 dataset: {output_path}")
    except Exception as exc:
        print(f"Hugging Face dataset 导出失败，已跳过：{exc}")


def _try_github_repo(github_repo: str, raw_data_dir: Path) -> None:
    """检测 GitHub 仓库中是否有可直接获取的轻量数据文件。"""
    print(f"配置的 GitHub 仓库：https://github.com/{github_repo}")

    requests = _import_requests()
    if requests is None:
        print("无法检测 GitHub 仓库：未安装 requests。请运行：pip install requests")
        return

    try:
        api_url = f"https://api.github.com/repos/{github_repo}/git/trees/HEAD?recursive=1"
        response = requests.get(api_url, timeout=30)
        response.raise_for_status()
        tree = response.json().get("tree", [])
    except Exception as exc:
        print(f"GitHub 仓库数据文件检测失败，已跳过自动获取：{exc}")
        return

    candidates = [
        item
        for item in tree
        if item.get("type") == "blob"
        and Path(str(item.get("path", ""))).suffix.lower() in DATA_EXTENSIONS
        and int(item.get("size") or 0) <= MAX_GITHUB_DATA_FILE_BYTES
    ]

    if not candidates:
        print("GitHub 仓库中未检测到可直接下载的 .json/.jsonl/.csv 轻量数据文件。")
        return

    print("GitHub 仓库中检测到候选数据文件：")
    for item in candidates:
        print(f"- {item['path']}")

    for item in candidates:
        source_path = item["path"]
        filename = Path(source_path).name
        output_path = raw_data_dir / filename
        raw_url = f"https://raw.githubusercontent.com/{github_repo}/HEAD/{source_path}"
        try:
            print(f"正在尝试下载 GitHub 数据文件：{source_path}")
            response = requests.get(raw_url, timeout=30)
            response.raise_for_status()
            output_path.write_bytes(response.content)
            print(f"已保存：{output_path}")
        except Exception as exc:
            print(f"下载 GitHub 文件失败，已跳过 {source_path}: {exc}")
            if output_path.exists():
                output_path.unlink()


def _filename_from_url(url: str) -> str:
    """从 URL 推断文件名，无法推断时使用通用 JSONL 名称。"""
    path = unquote(urlparse(url).path)
    filename = Path(path).name or "downloaded_data.jsonl"
    suffix = Path(filename).suffix.lower()
    if suffix not in DATA_EXTENSIONS:
        filename = f"{filename}.jsonl"
    return _safe_name(filename)


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in value)


def _import_requests():
    try:
        import requests
    except ImportError:
        return None
    return requests


def _print_files(paths: list[Path]) -> None:
    print("检测到的数据文件：")
    for path in paths:
        print(f"- {path}")


def _print_manual_instructions(raw_data_dir: Path, download_config: dict) -> None:
    github_repo = str(download_config.get("github_repo") or "czy1999/ChronoQA").strip()
    github_url = f"https://github.com/{github_repo}" if github_repo else "ChronoQA 官方 GitHub"

    print("当前没有检测到可直接下载的数据文件。")
    print(f"请用户访问 ChronoQA 官方 GitHub 或论文页面：{github_url}")
    print(f"将公开数据文件手动放入：{raw_data_dir}")
    print("支持 .json、.jsonl、.csv。")
    print("脚本不会硬编码不确定的网盘链接，也不会假装下载成功。")


if __name__ == "__main__":
    main()
