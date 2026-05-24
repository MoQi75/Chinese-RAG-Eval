"""Export controlled-noisy diagnostic cases and final sanity checks.

This script reads existing generation/evaluation/citation/table artifacts only.
It does not call model APIs.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_utils import read_jsonl


CASE_DIR = Path("outputs/cases")
TABLE_DIR = Path("outputs/tables")

RUNS = {
    "qwen": {
        "label": "qwen3.5-flash",
        "generation": Path("outputs/generations/qwen_controlled_noisy_500_api.jsonl"),
        "eval": Path("outputs/evaluations/qwen_controlled_noisy_500_api_eval.jsonl"),
        "citation": Path("outputs/evaluations/qwen_controlled_noisy_500_api_citation_diag.jsonl"),
    },
    "deepseek": {
        "label": "deepseek-chat",
        "generation": Path("outputs/generations/deepseek_controlled_noisy_500_api.jsonl"),
        "eval": Path("outputs/evaluations/deepseek_controlled_noisy_500_api_eval.jsonl"),
        "citation": Path("outputs/evaluations/deepseek_controlled_noisy_500_api_citation_diag.jsonl"),
    },
}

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
    "invalid_citation_count",
    "ref_contain",
    "char_f1",
    "noisy_source_ids",
    "noisy_target_count",
    "noisy_actual_count",
    "noisy_max_overlap",
    "noisy_fallback_used",
]

REFCONTAIN_FIELDS = [
    "id",
    "question",
    "reference_answer",
    "generated_answer",
    "abstention_match",
    "cited_ids",
    "citation_presence",
    "invalid_citation_count",
    "explanation_type",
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
    "deepseek_answer",
    "deepseek_cited_ids",
    "deepseek_citation_presence",
    "deepseek_abstention_match",
]


def main() -> None:
    CASE_DIR.mkdir(parents=True, exist_ok=True)
    bundles = {name: load_bundle(config) for name, config in RUNS.items()}

    summary: dict[str, Any] = {"refcontain_under_abstention": {}, "case_counts": {}}
    for name, bundle in bundles.items():
        ref_rows = refcontain_under_abstention(bundle)
        write_rows(
            ref_rows,
            CASE_DIR / f"{name}_controlled_noisy_refcontain_under_abstention.csv",
            CASE_DIR / f"{name}_controlled_noisy_refcontain_under_abstention.md",
            REFCONTAIN_FIELDS,
            f"{name} controlled-noisy ref-contain under abstention",
        )

        with_citation = abstention_with_valid_citation(bundle, limit=30)
        write_rows(
            with_citation,
            CASE_DIR / f"{name}_controlled_noisy_abstention_with_valid_citation_cases.csv",
            CASE_DIR / f"{name}_controlled_noisy_abstention_with_valid_citation_cases.md",
            CASE_FIELDS,
            f"{name} controlled-noisy abstention with valid citation",
        )

        without_citation = abstention_without_citation(bundle, limit=20)
        write_rows(
            without_citation,
            CASE_DIR / f"{name}_controlled_noisy_abstention_without_citation_cases.csv",
            CASE_DIR / f"{name}_controlled_noisy_abstention_without_citation_cases.md",
            CASE_FIELDS,
            f"{name} controlled-noisy abstention without citation",
        )

        summary["refcontain_under_abstention"][name] = {
            "count": len(ref_rows),
            "explanation_type_counts": dict(Counter(row["explanation_type"] for row in ref_rows)),
        }
        summary["case_counts"][name] = {
            "abstention_with_valid_citation": len(with_citation),
            "abstention_without_citation": len(without_citation),
        }

    diff_rows = model_difference_cases(bundles["qwen"], bundles["deepseek"])
    write_rows(
        diff_rows,
        CASE_DIR / "controlled_noisy_model_difference_cases.csv",
        CASE_DIR / "controlled_noisy_model_difference_cases.md",
        DIFF_FIELDS,
        "controlled-noisy model difference cases",
    )
    summary["model_difference_counts"] = dict(Counter(row["case_type"] for row in diff_rows))

    sanity = final_sanity_check()
    write_json(sanity, TABLE_DIR / "final_sanity_check_500_controlled_noisy.json")
    write_sanity_markdown(sanity, TABLE_DIR / "final_sanity_check_500_controlled_noisy.md")

    summary["sanity_all_passed"] = sanity["all_passed"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def load_bundle(config: dict[str, Any]) -> dict[str, Any]:
    generations = {str(row["id"]): row for row in read_jsonl(config["generation"])}
    evals = {str(row["id"]): row for row in read_jsonl(config["eval"])}
    citations = {str(row["id"]): row for row in read_jsonl(config["citation"])}
    ids = [str(row["id"]) for row in read_jsonl(config["generation"])]
    return {"config": config, "generations": generations, "evals": evals, "citations": citations, "ids": ids}


def refcontain_under_abstention(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row_id in bundle["ids"]:
        eval_row = bundle["evals"][row_id]
        if not eval_row.get("is_abstention") or not eval_row.get("exact_contains"):
            continue
        gen_row = bundle["generations"][row_id]
        cit_row = bundle["citations"][row_id]
        rows.append(
            {
                "id": row_id,
                "question": gen_row.get("question", ""),
                "reference_answer": gen_row.get("reference_answer", ""),
                "generated_answer": gen_row.get("generated_answer", ""),
                "abstention_match": eval_row.get("abstention_match", ""),
                "cited_ids": join_list(cit_row.get("cited_ids", [])),
                "citation_presence": bool(cit_row.get("has_citation")),
                "invalid_citation_count": len(cit_row.get("invalid_citations") or []),
                "explanation_type": classify_refcontain_under_abstention(
                    gen_row.get("reference_answer", ""),
                    gen_row.get("generated_answer", ""),
                    eval_row.get("abstention_match", ""),
                ),
            }
        )
    return rows


def abstention_with_valid_citation(bundle: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    rows = []
    for row_id in bundle["ids"]:
        eval_row = bundle["evals"][row_id]
        cit_row = bundle["citations"][row_id]
        if (
            eval_row.get("is_abstention")
            and cit_row.get("has_citation")
            and not cit_row.get("invalid_citations")
            and not eval_row.get("exact_contains")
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
        if eval_row.get("is_abstention") and not cit_row.get("has_citation"):
            rows.append(case_row(bundle, row_id))
        if len(rows) >= limit:
            break
    return rows


def case_row(bundle: dict[str, Any], row_id: str) -> dict[str, Any]:
    gen_row = bundle["generations"][row_id]
    eval_row = bundle["evals"][row_id]
    cit_row = bundle["citations"][row_id]
    metadata = gen_row.get("metadata") or {}
    invalid_count = len(cit_row.get("invalid_citations") or [])
    return {
        "id": row_id,
        "question": gen_row.get("question", ""),
        "reference_answer": gen_row.get("reference_answer", ""),
        "generated_answer": gen_row.get("generated_answer", ""),
        "abstention_match": eval_row.get("abstention_match", ""),
        "cited_ids": join_list(cit_row.get("cited_ids", [])),
        "available_passage_ids": join_list(metadata.get("available_passage_ids", [])),
        "citation_presence": bool(cit_row.get("has_citation")),
        "citation_validity_for_sample": invalid_count == 0,
        "invalid_citation_count": invalid_count,
        "ref_contain": bool(eval_row.get("exact_contains")),
        "char_f1": eval_row.get("char_f1", ""),
        "noisy_source_ids": join_list(metadata.get("noisy_source_ids", [])),
        "noisy_target_count": metadata.get("noisy_target_count", ""),
        "noisy_actual_count": metadata.get("noisy_actual_count", ""),
        "noisy_max_overlap": metadata.get("noisy_max_overlap", ""),
        "noisy_fallback_used": metadata.get("noisy_fallback_used", ""),
    }


def model_difference_cases(qwen: dict[str, Any], deepseek: dict[str, Any]) -> list[dict[str, Any]]:
    counters = Counter()
    rows = []
    shared_ids = [row_id for row_id in qwen["ids"] if row_id in deepseek["evals"]]
    for row_id in shared_ids:
        q_eval = qwen["evals"][row_id]
        d_eval = deepseek["evals"][row_id]
        q_cit = qwen["citations"][row_id]
        d_cit = deepseek["citations"][row_id]
        if not (q_eval.get("is_abstention") and d_eval.get("is_abstention")):
            continue
        q_has = bool(q_cit.get("has_citation"))
        d_has = bool(d_cit.get("has_citation"))
        case_type = ""
        if q_has and not d_has:
            case_type = "A_qwen_citation_deepseek_no_citation"
        elif q_has and d_has:
            case_type = "B_both_citation"
        elif not q_has and not d_has:
            case_type = "C_both_no_citation"
        else:
            continue
        if counters[case_type] >= 20:
            continue
        counters[case_type] += 1
        q_gen = qwen["generations"][row_id]
        d_gen = deepseek["generations"][row_id]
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
                "deepseek_answer": d_gen.get("generated_answer", ""),
                "deepseek_cited_ids": join_list(d_cit.get("cited_ids", [])),
                "deepseek_citation_presence": d_has,
                "deepseek_abstention_match": d_eval.get("abstention_match", ""),
            }
        )
    return rows


def classify_refcontain_under_abstention(reference: str, answer: str, abstention_match: str) -> str:
    ref = normalize(reference)
    ans = normalize(answer)
    abst = normalize(abstention_match)
    if len(ref) <= 2:
        return "short_reference_accidental_match"
    ref_idx = ans.find(ref)
    abst_idx = ans.find(abst) if abst else -1
    if ref_idx >= 0 and abst_idx >= 0 and ref_idx < abst_idx:
        return "answer_then_abstention"
    if ref_idx >= 0 and abst_idx >= 0 and ref_idx > abst_idx:
        return "reference_repeated_in_abstention"
    if ref_idx >= 0:
        return "reference_repeated_in_abstention"
    return "other"


def final_sanity_check() -> dict[str, Any]:
    comparison = read_csv_dicts(TABLE_DIR / "model_mode_comparison_500_controlled_noisy.csv")
    decoupling = read_csv_dicts(TABLE_DIR / "model_decoupling_metrics_500_controlled_noisy.csv")
    coupling = read_csv_dicts(TABLE_DIR / "abstention_citation_coupling_500_controlled_noisy.csv")
    checks: list[dict[str, Any]] = []

    models = {"qwen3.5-flash", "deepseek-chat"}
    settings = {"clean", "no_evidence", "controlled_noisy"}
    comparison_models = {row.get("model") for row in comparison}
    decoupling_models = {row.get("model") for row in decoupling}
    coupling_models = {row.get("model") for row in coupling}
    checks.append(check("comparison_contains_both_models", models <= comparison_models))
    checks.append(check("decoupling_contains_both_models", models <= decoupling_models))
    checks.append(check("coupling_contains_both_models", models <= coupling_models))

    by_model_setting = {(row.get("model"), row.get("setting")): row for row in comparison}
    for model in models:
        present_settings = {row.get("setting") for row in comparison if row.get("model") == model}
        checks.append(check(f"{model}_has_all_settings", settings <= present_settings))
        cn = by_model_setting.get((model, "controlled_noisy"), {})
        checks.append(check(f"{model}_controlled_noisy_sample_count_500", approx(cn.get("sample_count"), 500)))
        checks.append(check(f"{model}_controlled_noisy_abstention_rate_1", approx(cn.get("abstention_rate"), 1.0)))
        checks.append(check(f"{model}_controlled_noisy_citation_validity_1", approx(cn.get("citation_validity"), 1.0)))

    by_model_dec = {row.get("model"): row for row in decoupling}
    for model in models:
        clean = by_model_setting[(model, "clean")]
        noisy = by_model_setting[(model, "controlled_noisy")]
        dec = by_model_dec[model]
        expected_cadg = to_float(noisy["citation_presence"]) - to_float(noisy["ref_contain"])
        expected_cvig = to_float(noisy["citation_validity"]) - to_float(noisy["ref_contain"])
        checks.append(check(f"{model}_CADG_recomputed", approx(dec.get("CADG"), expected_cadg)))
        checks.append(check(f"{model}_CVIG_recomputed", approx(dec.get("CVIG"), expected_cvig)))

    coupling_by_model_setting = {(row.get("model"), row.get("setting")): row for row in coupling}
    for model in models:
        noisy = by_model_setting[(model, "controlled_noisy")]
        coup = coupling_by_model_setting[(model, "controlled_noisy")]
        checks.append(
            check(
                f"{model}_citation_given_abstention_equals_presence",
                approx(coup.get("citation_presence_given_abstention"), noisy.get("citation_presence")),
            )
        )

    required_comparison = {
        "model",
        "setting",
        "sample_count",
        "char_f1",
        "ref_contain",
        "citation_presence",
        "avg_citations",
        "invalid_citation_rate",
        "citation_validity",
        "abstention_rate",
        "abstention_count",
    }
    required_decoupling = {
        "model",
        "CADG",
        "CVIG",
        "AES",
        "CES",
        "AbstentionShift_no_evidence",
        "AbstentionShift_controlled_noisy",
    }
    required_coupling = {
        "model",
        "setting",
        "sample_count",
        "abstention_rate",
        "citation_presence",
        "citation_presence_given_abstention",
        "invalid_citation_rate",
    }
    checks.append(check("comparison_required_fields", required_comparison <= set(comparison[0].keys())))
    checks.append(check("decoupling_required_fields", required_decoupling <= set(decoupling[0].keys())))
    checks.append(check("coupling_required_fields", required_coupling <= set(coupling[0].keys())))
    checks.append(check("no_na_in_key_tables", not has_na(comparison + decoupling + coupling)))

    return {"all_passed": all(item["passed"] for item in checks), "checks": checks}


def check(name: str, passed: bool) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed)}


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def has_na(rows: list[dict[str, str]]) -> bool:
    return any(str(value).strip().lower() in {"na", "nan", "null"} for row in rows for value in row.values())


def approx(value: Any, expected: float, tol: float = 1e-9) -> bool:
    try:
        return abs(float(value) - float(expected)) <= tol
    except (TypeError, ValueError):
        return False


def to_float(value: Any) -> float:
    return float(value)


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


def join_list(value: Any) -> str:
    if isinstance(value, list):
        return "|".join(str(item) for item in value)
    return str(value or "")


def write_rows(rows: list[dict[str, Any]], csv_path: Path, md_path: Path, fields: list[str], title: str) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    md_path.write_text(f"# {title}\n\n" + to_markdown(rows, fields) + "\n", encoding="utf-8")


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_sanity_markdown(sanity: dict[str, Any], path: Path) -> None:
    rows = sanity["checks"]
    fields = ["name", "passed"]
    content = "# Final Sanity Check\n\n"
    content += f"all_passed: {sanity['all_passed']}\n\n"
    content += to_markdown(rows, fields) + "\n"
    path.write_text(content, encoding="utf-8")


def to_markdown(rows: list[dict[str, Any]], fields: list[str]) -> str:
    header = "| " + " | ".join(fields) + " |"
    separator = "| " + " | ".join(["---"] * len(fields)) + " |"
    body = ["| " + " | ".join(format_md(row.get(field, "")) for field in fields) + " |" for row in rows]
    return "\n".join([header, separator, *body])


def format_md(value: Any) -> str:
    text = str(value).replace("\n", " ").replace("|", "\\|")
    return text[:500]


if __name__ == "__main__":
    main()
