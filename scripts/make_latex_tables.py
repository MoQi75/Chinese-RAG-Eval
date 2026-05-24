"""把跨模型结果 CSV 转换为论文用 LaTeX 表格。

只读取已有 CSV，不调用 API，也不修改原 CSV。
"""

from __future__ import annotations

import csv
from pathlib import Path


INPUT_PATH = Path("outputs/tables/model_mode_comparison_500.csv")
OUTPUT_PATH = Path("outputs/tables/model_mode_comparison_500.tex")

MODEL_NAMES = {
    "deepseek-chat": "DeepSeek-Chat",
    "qwen3.5-flash": "Qwen3.5-Flash",
}

SETTING_NAMES = {
    "clean": "Clean",
    "no_evidence": "No Evidence",
    "noisy": "Noisy",
}


def main() -> None:
    rows = _read_rows(INPUT_PATH)
    latex = _build_table(rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(latex, encoding="utf-8")
    print(f"已写出 LaTeX 表格：{OUTPUT_PATH}")


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"缺少输入文件：{path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _build_table(rows: list[dict[str, str]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Model & Setting & Char-F1 & Exact-Contains & Citation Presence & Avg. Citations & Invalid Citation \\",
        r"\midrule",
    ]

    for row in rows:
        lines.append(
            " & ".join(
                [
                    MODEL_NAMES.get(row["model"], row["model"]),
                    SETTING_NAMES.get(row["setting"], row["setting"]),
                    _fmt(row["avg_char_f1"]),
                    _fmt(row["exact_contains_rate"]),
                    _fmt(row["citation_presence_rate"]),
                    _fmt(row["avg_num_citations"]),
                    _fmt(row["invalid_citation_rate"]),
                ]
            )
            + r" \\"
        )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Automatic evaluation results under clean, no-evidence, and noisy-evidence settings on 500 ChronoQA examples.}",
            r"\label{tab:model-mode-comparison-500}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def _fmt(value: str) -> str:
    return f"{float(value):.3f}"


if __name__ == "__main__":
    main()
