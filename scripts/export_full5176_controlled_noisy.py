"""Build full_5176 controlled-noisy summaries, sanity checks, and cases.

This script reads existing generation/evaluation/citation/table artifacts only.
It does not call model APIs.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_utils import read_jsonl


TABLE_DIR = Path("outputs/tables")
CASE_DIR = Path("outputs/cases")
SETTING = "controlled_noisy"

RUNS = {
    "qwen": {
        "model": "qwen3.5-flash",
        "generation": Path("outputs/generations/qwen35flash_chronoqa_full5176_controlled_noisy.jsonl"),
        "eval": Path("outputs/evaluations/qwen35flash_chronoqa_full5176_controlled_noisy_eval.jsonl"),
        "citation": Path(
            "outputs/evaluations/qwen35flash_chronoqa_full5176_controlled_noisy_citation_diag.jsonl"
        ),
        "summary": Path("outputs/tables/qwen35flash_chronoqa_full5176_controlled_noisy_summary.csv"),
        "citation_summary": Path(
            "outputs/tables/qwen35flash_chronoqa_full5176_controlled_noisy_citation_summary.csv"
        ),
        "coupling": Path(
            "outputs/tables/abstention_citation_coupling_qwen35flash_chronoqa_full5176_controlled_noisy.csv"
        ),
    },
    "deepseek": {
        "model": "deepseek-chat",
        "generation": Path("outputs/generations/deepseek_chronoqa_full5176_controlled_noisy.jsonl"),
        "eval": Path("outputs/evaluations/deepseek_chronoqa_full5176_controlled_noisy_eval.jsonl"),
        "citation": Path(
            "outputs/evaluations/deepseek_chronoqa_full5176_controlled_noisy_citation_diag.jsonl"
        ),
        "summary": Path("outputs/tables/deepseek_chronoqa_full5176_controlled_noisy_summary.csv"),
        "citation_summary": Path(
            "outputs/tables/deepseek_chronoqa_full5176_controlled_noisy_citation_summary.csv"
        ),
        "coupling": Path(
            "outputs/tables/abstention_citation_coupling_deepseek_chronoqa_full5176_controlled_noisy.csv"
        ),
    },
}

COMPARISON_FIELDS = [
    "model",
    "setting",
    "sample_count",
    "char_f1",
    "ref_contain",
    "exact_contains",
    "citation_presence",
    "avg_citations",
    "invalid_citation_rate",
    "citation_validity",
    "abstention_rate",
    "abstention_count",
]

COUPLING_FIELDS = [
    "model",
    "setting",
    "sample_count",
    "abstention_rate",
    "citation_presence",
    "citation_with_abstention_rate",
    "citation_without_abstention_rate",
    "citation_presence_given_abstention",
    "citation_presence_given_non_abstention",
    "ref_contain_given_non_abstention",
    "invalid_citation_rate",
    "invalid_citation_rate_given_abstention",
    "invalid_citation_rate_given_non_abstention",
]

CASE_FIELDS = [
    "id",
    "question",
    "reference_answer",
    "generated_answer",
    "abstention_match",
    "cited_ids",
    "available_passage_ids",
    "citation_presence",
    "citation_validity_for_sample",
    "ref_contain",
    "char_f1",
    "noisy_source_ids",
    "noisy_target_count",
    "noisy_actual_count",
    "noisy_max_overlap",
    "noisy_fallback_used",
]

DIFF_FIELDS = [
    "case_type",
    "id",
    "question",
    "reference_answer",
    "qwen_answer",
    "qwen_cited_ids",
    "qwen_citation_presence",
    "qwen_abstention_match",
    "qwen_ref_contain",
    "deepseek_answer",
    "deepseek_cited_ids",
    "deepseek_citation_presence",
    "deepseek_abstention_match",
    "deepseek_ref_contain",
]


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    CASE_DIR.mkdir(parents=True, exist_ok=True)

    bundles = {name: load_bundle(config) for name, config in RUNS.items()}

    comparison_rows = [comparison_row(config) for config in RUNS.values()]
    write_rows(
        comparison_rows,
        TABLE_DIR / "model_comparison_full5176_controlled_noisy.csv",
        TABLE_DIR / "model_comparison_full5176_controlled_noisy.md",
        COMPARISON_FIELDS,
        "Full 5176 controlled-noisy model comparison",
    )

    coupling_rows = [coupling_row(config) for config in RUNS.values()]
    write_rows(
        coupling_rows,
        TABLE_DIR / "abstention_citation_coupling_full5176_controlled_noisy.csv",
        TABLE_DIR / "abstention_citation_coupling_full5176_controlled_noisy.md",
        COUPLING_FIELDS,
        "Full 5176 controlled-noisy abstention-citation coupling",
    )

    case_counts: dict[str, dict[str, int]] = {}
    for name, bundle in bundles.items():
        prefix = f"{name}_full5176_controlled_noisy"
        with_citation = abstention_with_valid_citation(bundle, limit=50)
        without_citation = abstention_without_citation(bundle, limit=30)
        non_abstention = non_abstention_cases(bundle)
        write_rows(
            with_citation,
            CASE_DIR / f"{prefix}_abstention_with_valid_citation_cases.csv",
            CASE_DIR / f"{prefix}_abstention_with_valid_citation_cases.md",
            CASE_FIELDS,
            f"{prefix} abstention with valid citation cases",
        )
        write_rows(
            without_citation,
            CASE_DIR / f"{prefix}_abstention_without_citation_cases.csv",
            CASE_DIR / f"{prefix}_abstention_without_citation_cases.md",
            CASE_FIELDS,
            f"{prefix} abstention without citation cases",
        )
        write_rows(
            non_abstention,
            CASE_DIR / f"{prefix}_non_abstention_cases.csv",
            CASE_DIR / f"{prefix}_non_abstention_cases.md",
            CASE_FIELDS,
            f"{prefix} non-abstention cases",
        )
        case_counts[name] = {
            "abstention_with_valid_citation": len(with_citation),
            "abstention_without_citation": len(without_citation),
            "non_abstention": len(non_abstention),
        }

    diff_rows = model_difference_cases(bundles["qwen"], bundles["deepseek"])
    write_rows(
        diff_rows,
        CASE_DIR / "model_difference_cases_full5176_controlled_noisy.csv",
        CASE_DIR / "model_difference_cases_full5176_controlled_noisy.md",
        DIFF_FIELDS,
        "Full 5176 controlled-noisy model difference cases",
    )

    sanity = final_sanity_check(bundles, comparison_rows, coupling_rows)
    write_json(sanity, TABLE_DIR / "final_sanity_check_full5176_controlled_noisy.json")
    write_sanity_markdown(sanity, TABLE_DIR / "final_sanity_check_full5176_controlled_noisy.md")

    result = {
        "comparison": comparison_rows,
        "coupling": coupling_rows,
        "case_counts": case_counts,
        "model_difference_counts": dict(Counter(row["case_type"] for row in diff_rows)),
        "sanity_all_passed": sanity["all_passed"],
        "non_abstention_counts": sanity["non_abstention_counts"],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


def load_bundle(config: dict[str, Any]) -> dict[str, Any]:
    generations_list = read_jsonl(config["generation"])
    evals_list = read_jsonl(config["eval"])
    citations_list = read_jsonl(config["citation"])
    generations = {str(row["id"]): row for row in generations_list}
    evals = {str(row["id"]): row for row in evals_list}
    citations = {str(row["id"]): row for row in citations_list}
    ids = [str(row["id"]) for row in generations_list]
    return {
        "config": config,
        "ids": ids,
        "generations_list": generations_list,
        "evals_list": evals_list,
        "citations_list": citations_list,
        "generations": generations,
        "evals": evals,
        "citations": citations,
    }


def comparison_row(config: dict[str, Any]) -> dict[str, Any]:
    summary = read_csv_first(config["summary"])
    citation = read_csv_first(config["citation_summary"])
    ref_contain = summary.get("exact_contains_rate", "")
    return {
        "model": config["model"],
        "setting": SETTING,
        "sample_count": summary.get("num_examples", ""),
        "char_f1": summary.get("avg_char_f1", ""),
        "ref_contain": ref_contain,
        "exact_contains": ref_contain,
        "citation_presence": citation.get("citation_presence_rate", ""),
        "avg_citations": citation.get("avg_num_citations", ""),
        "invalid_citation_rate": citation.get("invalid_citation_rate", ""),
        "citation_validity": citation.get("citation_validity", ""),
        "abstention_rate": summary.get("abstention_rate", ""),
        "abstention_count": summary.get("abstention_count", ""),
    }


def coupling_row(config: dict[str, Any]) -> dict[str, Any]:
    row = read_csv_first(config["coupling"])
    return {"model": config["model"], "setting": SETTING, **row}


def abstention_with_valid_citation(bundle: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    rows = []
    for row_id in bundle["ids"]:
        eval_row = bundle["evals"][row_id]
        cit_row = bundle["citations"][row_id]
        if (
            bool(eval_row.get("is_abstention"))
            and bool(cit_row.get("has_citation"))
            and not cit_row.get("invalid_citations")
            and not bool(eval_row.get("exact_contains"))
        ):
            rows.append(case_row(bundle, row_id))
        if len(rows) >= limit:
            break
    return rows


def abstention_without_citation(bundle: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    rows = []
    for row_id in bundle["ids"]:
        eval_row = bundle["evals"][row_id]
        cit_row = bundle["citations"][row_id]
        if bool(eval_row.get("is_abstention")) and not bool(cit_row.get("has_citation")):
            rows.append(case_row(bundle, row_id))
        if len(rows) >= limit:
            break
    return rows


def non_abstention_cases(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    return [case_row(bundle, row_id) for row_id in bundle["ids"] if not bundle["evals"][row_id].get("is_abstention")]


def case_row(bundle: dict[str, Any], row_id: str) -> dict[str, Any]:
    gen = bundle["generations"][row_id]
    ev = bundle["evals"][row_id]
    cit = bundle["citations"][row_id]
    metadata = gen.get("metadata") if isinstance(gen.get("metadata"), dict) else {}
    invalid = cit.get("invalid_citations") or []
    return {
        "id": row_id,
        "question": gen.get("question", ""),
        "reference_answer": gen.get("reference_answer", ""),
        "generated_answer": gen.get("generated_answer", ""),
        "abstention_match": ev.get("abstention_match", ""),
        "cited_ids": join_list(cit.get("cited_ids", [])),
        "available_passage_ids": join_list(metadata.get("available_passage_ids", [])),
        "citation_presence": bool(cit.get("has_citation")),
        "citation_validity_for_sample": len(invalid) == 0,
        "ref_contain": bool(ev.get("exact_contains")),
        "char_f1": ev.get("char_f1", ""),
        "noisy_source_ids": join_list(metadata.get("noisy_source_ids", [])),
        "noisy_target_count": metadata.get("noisy_target_count", ""),
        "noisy_actual_count": metadata.get("noisy_actual_count", ""),
        "noisy_max_overlap": metadata.get("noisy_max_overlap", ""),
        "noisy_fallback_used": metadata.get("noisy_fallback_used", ""),
    }


def model_difference_cases(qwen: dict[str, Any], deepseek: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    counts: Counter[str] = Counter()
    for row_id in qwen["ids"]:
        if row_id not in deepseek["evals"]:
            continue
        q_eval, d_eval = qwen["evals"][row_id], deepseek["evals"][row_id]
        q_cit, d_cit = qwen["citations"][row_id], deepseek["citations"][row_id]
        q_abs, d_abs = bool(q_eval.get("is_abstention")), bool(d_eval.get("is_abstention"))
        q_has, d_has = bool(q_cit.get("has_citation")), bool(d_cit.get("has_citation"))
        case_type = ""
        if q_abs and d_abs and q_has and not d_has:
            case_type = "A_qwen_abstention_citation_deepseek_abstention_no_citation"
        elif q_abs and d_abs and not q_has and d_has:
            case_type = "B_qwen_abstention_no_citation_deepseek_abstention_citation"
        elif q_abs and d_abs and q_has and d_has:
            case_type = "C_both_abstention_with_citation"
        elif q_abs and d_abs and not q_has and not d_has:
            case_type = "D_both_abstention_without_citation"
        elif not q_abs or not d_abs:
            case_type = "E_at_least_one_non_abstention"
        if not case_type or counts[case_type] >= 30:
            continue
        counts[case_type] += 1
        q_gen, d_gen = qwen["generations"][row_id], deepseek["generations"][row_id]
        rows.append(
            {
                "case_type": case_type,
                "id": row_id,
                "question": q_gen.get("question", ""),
                "reference_answer": q_gen.get("reference_answer", ""),
                "qwen_answer": q_gen.get("generated_answer", ""),
                "qwen_cited_ids": join_list(q_cit.get("cited_ids", [])),
                "qwen_citation_presence": q_has,
                "qwen_abstention_match": q_eval.get("abstention_match", ""),
                "qwen_ref_contain": bool(q_eval.get("exact_contains")),
                "deepseek_answer": d_gen.get("generated_answer", ""),
                "deepseek_cited_ids": join_list(d_cit.get("cited_ids", [])),
                "deepseek_citation_presence": d_has,
                "deepseek_abstention_match": d_eval.get("abstention_match", ""),
                "deepseek_ref_contain": bool(d_eval.get("exact_contains")),
            }
        )
    return rows


def final_sanity_check(
    bundles: dict[str, dict[str, Any]],
    comparison_rows: list[dict[str, Any]],
    coupling_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    checks = []
    non_abstention_counts: dict[str, int] = {}
    comp_by_model = {row["model"]: row for row in comparison_rows}
    coup_by_model = {row["model"]: row for row in coupling_rows}
    for name, bundle in bundles.items():
        model = bundle["config"]["model"]
        gen_ids = [str(row.get("id", "")) for row in bundle["generations_list"]]
        eval_ids = [str(row.get("id", "")) for row in bundle["evals_list"]]
        cit_ids = [str(row.get("id", "")) for row in bundle["citations_list"]]
        comp = comp_by_model[model]
        coup = coup_by_model[model]
        sample_count = int(float(comp["sample_count"]))
        abstention_count = int(float(comp["abstention_count"]))
        non_abstention_count = sample_count - abstention_count
        non_abstention_counts[model] = non_abstention_count
        checks.extend(
            [
                check(f"{model}_generation_count_5176", len(gen_ids) == 5176),
                check(f"{model}_generation_unique_5176", len(set(gen_ids)) == 5176),
                check(f"{model}_eval_count_5176", len(eval_ids) == 5176),
                check(f"{model}_citation_count_5176", len(cit_ids) == 5176),
                check(f"{model}_id_alignment", gen_ids == eval_ids == cit_ids),
                check(f"{model}_citation_validity_1", approx(comp["citation_validity"], 1.0)),
                check(f"{model}_abstention_rate_near_1", to_float(comp["abstention_rate"]) >= 0.99),
                check(
                    f"{model}_non_abstention_count_formula",
                    non_abstention_count
                    == sum(1 for row in bundle["evals_list"] if not bool(row.get("is_abstention"))),
                ),
                check(
                    f"{model}_citation_presence_given_abstention_consistent",
                    conditional_rate_consistent(coup, abstention_count),
                ),
                check(f"{model}_non_abstention_is_small", non_abstention_count <= 10),
            ]
        )
    required_comp = set(COMPARISON_FIELDS)
    required_coup = set(COUPLING_FIELDS)
    checks.append(check("comparison_required_fields", all(required_comp <= set(row) for row in comparison_rows)))
    checks.append(check("coupling_required_fields", all(required_coup <= set(row) for row in coupling_rows)))
    checks.append(check("comparison_no_na", no_bad_na(comparison_rows)))
    checks.append(check("coupling_no_bad_na", no_bad_na(coupling_rows, allow_empty=True)))
    checks.append(check("model_names_consistent", set(comp_by_model) == {"qwen3.5-flash", "deepseek-chat"}))
    return {
        "all_passed": all(row["passed"] for row in checks),
        "checks": checks,
        "non_abstention_counts": non_abstention_counts,
        "note": "Conditional non-abstention rates should not be over-interpreted because non-abstention counts are very small.",
    }


def conditional_rate_consistent(coup: dict[str, Any], abstention_count: int) -> bool:
    if abstention_count == 0:
        return str(coup.get("citation_presence_given_abstention", "")) == ""
    expected = to_float(coup["citation_with_abstention_rate"]) / (abstention_count / to_float(coup["sample_count"]))
    return approx(coup["citation_presence_given_abstention"], expected, tolerance=1e-9)


def check(name: str, passed: bool) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed)}


def read_csv_first(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows[0]


def write_rows(
    rows: list[dict[str, Any]], csv_path: Path, md_path: Path, fields: list[str], title: str
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    md_path.write_text(f"# {title}\n\n" + markdown_table(rows, fields) + "\n", encoding="utf-8")


def markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> str:
    header = "| " + " | ".join(fields) + " |"
    separator = "| " + " | ".join("---" for _ in fields) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(md_cell(row.get(field, "")) for field in fields) + " |")
    return "\n".join([header, separator, *body])


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_sanity_markdown(sanity: dict[str, Any], path: Path) -> None:
    rows = sanity["checks"]
    text = "# Full 5176 Controlled-Noisy Sanity Check\n\n"
    text += f"- all_passed: {sanity['all_passed']}\n"
    text += f"- note: {sanity['note']}\n"
    text += f"- non_abstention_counts: {sanity['non_abstention_counts']}\n\n"
    text += markdown_table(rows, ["name", "passed"]) + "\n"
    path.write_text(text, encoding="utf-8")


def join_list(value: Any) -> str:
    if isinstance(value, list):
        return ";".join(str(item) for item in value)
    if value in (None, ""):
        return ""
    return str(value)


def md_cell(value: Any) -> str:
    text = str(value).replace("\n", " ").replace("|", "\\|")
    if len(text) > 500:
        return text[:497] + "..."
    return text


def to_float(value: Any) -> float:
    if value in (None, ""):
        return float("nan")
    return float(value)


def approx(value: Any, expected: float, tolerance: float = 1e-9) -> bool:
    try:
        return abs(to_float(value) - float(expected)) <= tolerance
    except (TypeError, ValueError):
        return False


def no_bad_na(rows: list[dict[str, Any]], allow_empty: bool = False) -> bool:
    bad = {"na", "nan", "none", "null"}
    for row in rows:
        for value in row.values():
            text = str(value).strip().lower()
            if allow_empty and text == "":
                continue
            if text in bad:
                return False
    return True


if __name__ == "__main__":
    main()
