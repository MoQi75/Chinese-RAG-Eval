"""Diagnostic analysis utilities for Chinese RAG evaluation results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def summarize_metrics(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Create a one-row summary table for numeric evaluation metrics."""
    df = pd.DataFrame(records)
    numeric_cols = df.select_dtypes(include="number").columns
    if len(numeric_cols) == 0:
        return pd.DataFrame()
    return df[numeric_cols].mean().to_frame(name="mean").reset_index(names="metric")


def save_summary_table(summary: pd.DataFrame, output_path: str | Path) -> None:
    """Save a metric summary table as CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(path, index=False)


def find_metric_disagreements(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Flag examples where lexical match and evidence overlap disagree."""
    df = pd.DataFrame(records)
    required = {"id", "token_f1", "citation_overlap"}
    if not required.issubset(df.columns):
        return pd.DataFrame(columns=["id", "token_f1", "citation_overlap"])
    return df.loc[
        (df["token_f1"] < 0.3) & (df["citation_overlap"] > 0.7),
        ["id", "token_f1", "citation_overlap"],
    ]
