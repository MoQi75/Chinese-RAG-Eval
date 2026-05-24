"""Convert the DRCD development split to the project RAG JSONL schema.

Expected input is the official DRCD SQuAD-style JSON file, typically named
``dev.json`` or ``DRCD_dev.json`` under ``data/raw/drcd/``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


TRADITIONAL_HINTS = set("國學臺灣臺體內會這個對於與為發說時後們來標題關係")
SIMPLIFIED_HINTS = set("国学台湾台体内会这个对于与为发说时后们来标题关系")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DRCD dev RAG inputs")
    parser.add_argument("--input", default="data/raw/drcd/dev.json")
    parser.add_argument("--output", default="data/processed/drcd_dev_full.jsonl")
    parser.add_argument("--ids-output", default="data/processed/drcd_dev_full_ids.txt")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    ids_output_path = Path(args.ids_output)

    if not input_path.exists():
        raise SystemExit(f"Input file does not exist: {input_path}")
    if output_path.exists() and not args.overwrite:
        raise SystemExit(f"Output already exists: {output_path}. Use --overwrite to replace it.")
    if ids_output_path.exists() and not args.overwrite:
        raise SystemExit(f"IDs output already exists: {ids_output_path}. Use --overwrite to replace it.")

    data = json.loads(input_path.read_text(encoding="utf-8"))
    records = convert_drcd_dev(data)
    summary = summarize(records)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with ids_output_path.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(str(record["id"]) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote: {output_path}")
    print(f"Wrote: {ids_output_path}")


def convert_drcd_dev(data: dict[str, Any]) -> list[dict[str, Any]]:
    articles = data.get("data")
    if not isinstance(articles, list):
        raise ValueError("DRCD input must be SQuAD-style JSON with a top-level data list.")

    records: list[dict[str, Any]] = []
    counter = 0
    for article_idx, article in enumerate(articles):
        title = str(article.get("title") or "")
        paragraphs = article.get("paragraphs") or []
        if not isinstance(paragraphs, list):
            continue
        for paragraph_idx, paragraph in enumerate(paragraphs):
            context = str(paragraph.get("context") or "").strip()
            qas = paragraph.get("qas") or []
            if not context or not isinstance(qas, list):
                continue
            script = detect_script(context)
            for qa in qas:
                question = str(qa.get("question") or "").strip()
                answers = qa.get("answers") or []
                if not question or not isinstance(answers, list) or not answers:
                    continue
                answer_texts = [str(answer.get("text") or "").strip() for answer in answers if answer.get("text")]
                answer_starts = [answer.get("answer_start") for answer in answers]
                if not answer_texts:
                    continue
                counter += 1
                record_id = f"drcd_dev_{counter:06d}"
                records.append(
                    {
                        "id": record_id,
                        "dataset": "drcd",
                        "question": question,
                        "passages": [{"pid": "p1", "text": context}],
                        "reference_answer": answer_texts[0],
                        "metadata": {
                            "source_split": "dev",
                            "source_qa_id": str(qa.get("id") or ""),
                            "title": title,
                            "article_index": article_idx,
                            "paragraph_id": f"dev_article{article_idx:05d}_para{paragraph_idx:04d}",
                            "paragraph_index": paragraph_idx,
                            "all_answers": answer_texts,
                            "answer_start": answer_starts[0] if answer_starts else None,
                            "all_answer_starts": answer_starts,
                            "script": script,
                        },
                    }
                )
    return records


def detect_script(text: str) -> str:
    traditional = sum(1 for char in text if char in TRADITIONAL_HINTS)
    simplified = sum(1 for char in text if char in SIMPLIFIED_HINTS)
    if traditional > simplified:
        return "traditional"
    if simplified > traditional:
        return "simplified"
    return "unknown"


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    ids = [str(record.get("id") or "") for record in records]
    passage_counts = [len(record.get("passages") or []) for record in records]
    passage_lengths = [
        len(str((record.get("passages") or [{}])[0].get("text") or ""))
        for record in records
        if record.get("passages")
    ]
    answer_not_in_passage = 0
    for record in records:
        answer = str(record.get("reference_answer") or "")
        passage_text = "".join(str(p.get("text") or "") for p in record.get("passages") or [])
        if answer and answer not in passage_text:
            answer_not_in_passage += 1
    scripts: dict[str, int] = {}
    for record in records:
        script = str((record.get("metadata") or {}).get("script") or "unknown")
        scripts[script] = scripts.get(script, 0) + 1
    return {
        "rows": len(records),
        "unique_ids": len(set(ids)),
        "empty_question": sum(1 for record in records if not record.get("question")),
        "empty_reference_answer": sum(1 for record in records if not record.get("reference_answer")),
        "empty_passages": sum(1 for record in records if not record.get("passages")),
        "passage_count_distribution": {
            str(count): passage_counts.count(count) for count in sorted(set(passage_counts))
        },
        "avg_passage_length": sum(passage_lengths) / len(passage_lengths) if passage_lengths else 0.0,
        "answer_not_in_passage": answer_not_in_passage,
        "script_distribution": scripts,
    }


if __name__ == "__main__":
    main()
