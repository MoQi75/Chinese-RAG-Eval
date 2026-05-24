"""Analyze aggregate scores and diagnostic metric disagreements."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.analysis import find_metric_disagreements, save_summary_table, summarize_metrics
from src.data_utils import load_config, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    evaluations = read_jsonl(config["evaluation"]["output_path"])

    tables_dir = Path(config["analysis"]["tables_dir"])
    summary = summarize_metrics(evaluations)
    disagreements = find_metric_disagreements(evaluations)

    save_summary_table(summary, tables_dir / "metric_summary.csv")
    disagreements.to_csv(tables_dir / "metric_disagreements.csv", index=False)
    print(f"Wrote analysis tables to {tables_dir}")


if __name__ == "__main__":
    main()
