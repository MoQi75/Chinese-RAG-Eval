"""Generate answers for normalized RAG inputs.

The script supports placeholder generators and OpenAI-compatible APIs. It also
contains the controlled evidence construction used by the diagnostic
clean/no_evidence/noisy experiment.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_utils import read_jsonl


SUPPORTED_GENERATORS = {
    "dummy_first_passage",
    "template_rag",
    "openai_rag",
    "openai_compatible_rag",
}
SUPPORTED_RAG_MODES = {"clean", "no_evidence", "first_only", "noisy"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run lightweight RAG answer generation")
    parser.add_argument("--input", default="data/processed/chronoqa_pilot.jsonl")
    parser.add_argument("--output", default="outputs/generations/dummy_chronoqa_pilot.jsonl")
    parser.add_argument(
        "--generator",
        default="dummy_first_passage",
        choices=sorted(SUPPORTED_GENERATORS),
    )
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--base-url", default=None)
    parser.add_argument(
        "--api-mode",
        default="responses",
        choices=["responses", "chat_completions"],
    )
    parser.add_argument(
        "--rag-mode",
        default="clean",
        choices=sorted(SUPPORTED_RAG_MODES),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--request-timeout", type=float, default=90.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=5.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--force-unlock",
        action="store_true",
        help="Remove a stale output lock before starting. Use only after confirming no run is active.",
    )
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument(
        "--noisy-overlap-threshold",
        type=float,
        default=0.30,
        help="Reject noisy evidence whose question/evidence lexical overlap exceeds this value",
    )
    parser.add_argument(
        "--noisy-max-attempts",
        type=int,
        default=100,
        help="Maximum controlled noisy sampling attempts per example before fallback",
    )
    parser.add_argument(
        "--dry-run-evidence",
        action="store_true",
        help="Construct and summarize evidence only; do not call model APIs or write generations",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"Input file does not exist: {input_path}")
        return

    try:
        examples = read_jsonl(input_path)
    except Exception as exc:
        print(f"Failed to read input file: {exc}")
        return

    if args.max_examples is not None:
        examples = examples[: max(args.max_examples, 0)]

    generation_examples = _prepare_generation_examples(
        examples=examples,
        rag_mode=args.rag_mode,
        seed=args.seed,
        noisy_overlap_threshold=args.noisy_overlap_threshold,
        noisy_max_attempts=args.noisy_max_attempts,
    )

    if args.dry_run_evidence:
        _print_evidence_dry_run(
            source_examples=examples,
            generation_examples=generation_examples,
            rag_mode=args.rag_mode,
            noisy_overlap_threshold=args.noisy_overlap_threshold,
        )
        return

    lock_path = _acquire_output_lock(output_path, force_unlock=args.force_unlock)
    try:
        generator = _canonical_generator(args.generator)
        openai_client, openai_error = _prepare_openai_client(
            generator, args.base_url, args.request_timeout
        )

        if args.resume:
            clean_records, scan_summary = _load_clean_generation_records(output_path)
            if output_path.exists():
                _rewrite_generation_jsonl(output_path, clean_records)
            _print_scan_summary(scan_summary, label="resume scan")
            existing_ids = {str(record.get("id", "")) for record in clean_records if record.get("id")}
        else:
            existing_ids = set()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text("", encoding="utf-8")

        if existing_ids:
            print(f"Found {len(existing_ids)} complete existing records; skipping those IDs.")

        first_output: dict[str, Any] | None = None
        output_count = 0
        for idx, example in enumerate(generation_examples, start=1):
            if str(example.get("id", "")) in existing_ids:
                continue
            output = _generate_record(
                example=example,
                generator=generator,
                model=args.model,
                api_mode=args.api_mode,
                rag_mode=args.rag_mode,
                openai_client=openai_client,
                openai_error=openai_error,
                request_timeout=args.request_timeout,
                max_retries=args.max_retries,
                retry_sleep=args.retry_sleep,
            )
            if first_output is None:
                first_output = output
            _append_jsonl_record(output_path, output)
            output_count += 1
            if idx % 10 == 0 or idx == len(generation_examples):
                total_done = len(existing_ids) + output_count
                print(f"Generated {total_done}/{len(generation_examples)}")

        print(f"Generator: {args.generator}")
        print(f"New records: {output_count}")
        print(f"Total output records: {len(existing_ids) + output_count}")
        print(f"Generation output: {output_path}")
        if first_output:
            print("First generated_answer preview:")
            print(first_output["generated_answer"])
    finally:
        _release_output_lock(lock_path)


def _generate_record(
    example: dict[str, Any],
    generator: str,
    model: str,
    api_mode: str,
    rag_mode: str,
    openai_client: Any = None,
    openai_error: str = "",
    request_timeout: float = 90.0,
    max_retries: int = 3,
    retry_sleep: float = 5.0,
) -> dict[str, Any]:
    error = ""
    if generator == "openai_rag":
        generated_answer, cited_passage_ids, generator_name, error = _openai_rag(
            example,
            model,
            api_mode,
            rag_mode,
            openai_client,
            openai_error,
            request_timeout,
            max_retries,
            retry_sleep,
        )
    elif generator == "template_rag":
        generated_answer, cited_passage_ids, generator_name = _template_rag(example, rag_mode)
    else:
        generated_answer, cited_passage_ids, generator_name = _dummy_first_passage(example, rag_mode)

    metadata = dict(example.get("metadata", {}) or {})
    if _is_data_inspection_failure(error):
        generated_answer = "根据给定材料无法确定。"
        cited_passage_ids = []
        metadata["repair_strategy"] = "safe_abstention_after_data_inspection_failed"
        metadata["repair_reason"] = error
        error = ""
    rag_passages = _select_passages(example, rag_mode)
    available_passage_ids = _passage_ids(rag_passages)
    metadata["evidence_setting"] = rag_mode
    metadata["rag_mode"] = rag_mode
    metadata["available_passage_ids"] = available_passage_ids
    metadata["num_passages"] = len(available_passage_ids)

    record = {
        "id": example.get("id", ""),
        "dataset": example.get("dataset", ""),
        "question": example.get("question", ""),
        "reference_answer": example.get("reference_answer", ""),
        "generated_answer": generated_answer,
        "cited_passage_ids": cited_passage_ids,
        "generator_name": generator_name,
        "metadata": metadata,
    }
    if error:
        record["error"] = error
    return record


def _is_data_inspection_failure(error: str) -> bool:
    normalized = str(error or "").lower()
    return "datainspectionfailed" in normalized or "data_inspection_failed" in normalized


def _canonical_generator(generator: str) -> str:
    if generator == "openai_compatible_rag":
        return "openai_rag"
    return generator


def _existing_output_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    rows = read_jsonl(path)
    return {str(row.get("id", "")) for row in rows if row.get("id")}


def _lock_path(output_path: Path) -> Path:
    return output_path.with_name(output_path.name + ".lock")


def _acquire_output_lock(output_path: Path, force_unlock: bool = False) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = _lock_path(output_path)
    if force_unlock and lock_path.exists():
        lock_path.unlink()
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(
            f"Output lock exists: {lock_path}. "
            "Another generation run may still be active. Use --force-unlock only for a stale lock."
        )
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps({"pid": os.getpid(), "output": str(output_path), "time": time.time()}) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return lock_path


def _release_output_lock(lock_path: Path) -> None:
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass


def _load_clean_generation_records(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    summary = {
        "rows": 0,
        "unique_ids": 0,
        "duplicate_ids": 0,
        "broken_lines": 0,
        "empty_answers": 0,
        "error_records": 0,
    }
    if not path.exists():
        return [], summary

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("rb") as f:
        for raw_line in f:
            stripped = raw_line.strip()
            if not stripped:
                continue
            summary["rows"] += 1
            try:
                record = json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                summary["broken_lines"] += 1
                continue
            record_id = str(record.get("id", ""))
            if record_id in seen_ids:
                summary["duplicate_ids"] += 1
                continue
            seen_ids.add(record_id)
            if not str(record.get("generated_answer") or "").strip():
                summary["empty_answers"] += 1
            if record.get("error"):
                summary["error_records"] += 1
            records.append(record)
    summary["unique_ids"] = len(seen_ids)
    return records, summary


def _rewrite_generation_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    tmp_path = path.with_name(path.name + ".clean_tmp")
    with tmp_path.open("wb") as f:
        for record in records:
            line = json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n"
            f.write(line)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _append_jsonl_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n"
    fd = os.open(str(path), os.O_CREAT | os.O_APPEND | os.O_WRONLY)
    try:
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)


def _print_scan_summary(summary: dict[str, int], label: str) -> None:
    print(
        f"{label}: rows={summary['rows']}, unique_ids={summary['unique_ids']}, "
        f"duplicate_ids={summary['duplicate_ids']}, broken_lines={summary['broken_lines']}, "
        f"empty_answers={summary['empty_answers']}, error_records={summary['error_records']}"
    )


def _prepare_generation_examples(
    examples: list[dict[str, Any]],
    rag_mode: str,
    seed: int,
    noisy_overlap_threshold: float = 0.30,
    noisy_max_attempts: int = 100,
) -> list[dict[str, Any]]:
    """Prepare examples and evidence metadata for the selected evidence setting."""
    if rag_mode != "noisy":
        prepared: list[dict[str, Any]] = []
        for example in examples:
            copied = dict(example)
            metadata = dict(example.get("metadata", {}) or {})
            passages = _select_passages(copied, rag_mode)
            metadata["evidence_setting"] = rag_mode
            metadata["available_passage_ids"] = _passage_ids(passages)
            metadata["num_passages"] = len(metadata["available_passage_ids"])
            copied["metadata"] = metadata
            prepared.append(copied)
        return prepared

    rng = random.Random(seed)
    prepared = []
    for example in examples:
        prepared.append(
            _build_controlled_noisy_example(
                example=example,
                all_examples=examples,
                rng=rng,
                overlap_threshold=noisy_overlap_threshold,
                max_attempts=noisy_max_attempts,
            )
        )
    return prepared


def _build_controlled_noisy_example(
    example: dict[str, Any],
    all_examples: list[dict[str, Any]],
    rng: random.Random,
    overlap_threshold: float,
    max_attempts: int,
) -> dict[str, Any]:
    target_count = len(_passages(example))
    candidate_examples = [
        candidate
        for candidate in all_examples
        if candidate.get("id") != example.get("id") and _passages(candidate)
    ]

    best_candidate: dict[str, Any] | None = None
    leakage_filtered = False
    overlap_filtered = False
    attempts = max(max_attempts, 1)

    for _ in range(attempts):
        candidate = _sample_noisy_candidate(
            candidate_examples=candidate_examples,
            target_count=target_count,
            rng=rng,
        )
        if best_candidate is None or _candidate_score(candidate) < _candidate_score(best_candidate):
            best_candidate = candidate

        leakage = _has_reference_leakage(example.get("reference_answer", ""), candidate["passages"])
        overlap = lexical_overlap(example.get("question", ""), _joined_passage_text(candidate["passages"]))
        candidate["reference_leakage"] = leakage
        candidate["overlap"] = overlap
        if leakage:
            leakage_filtered = True
            continue
        if overlap > overlap_threshold:
            overlap_filtered = True
            continue
        return _finalize_noisy_example(
            example=example,
            candidate=candidate,
            target_count=target_count,
            overlap_threshold=overlap_threshold,
            max_attempts=max_attempts,
            fallback_used=False,
            leakage_filtered=leakage_filtered,
            filter_reason="",
        )

    fallback_candidate = best_candidate or {"passages": [], "source_ids": [], "overlap": 0.0, "reference_leakage": False}
    if "overlap" not in fallback_candidate:
        fallback_candidate["overlap"] = lexical_overlap(
            example.get("question", ""), _joined_passage_text(fallback_candidate["passages"])
        )
    if "reference_leakage" not in fallback_candidate:
        fallback_candidate["reference_leakage"] = _has_reference_leakage(
            example.get("reference_answer", ""), fallback_candidate["passages"]
        )

    reasons: list[str] = []
    if leakage_filtered:
        reasons.append("reference_leakage")
    if overlap_filtered:
        reasons.append("question_overlap")
    if len(fallback_candidate["passages"]) < target_count:
        reasons.append("insufficient_passages")
    return _finalize_noisy_example(
        example=example,
        candidate=fallback_candidate,
        target_count=target_count,
        overlap_threshold=overlap_threshold,
        max_attempts=max_attempts,
        fallback_used=True,
        leakage_filtered=leakage_filtered,
        filter_reason=";".join(reasons) or "no_valid_candidate",
    )


def _sample_noisy_candidate(
    candidate_examples: list[dict[str, Any]],
    target_count: int,
    rng: random.Random,
) -> dict[str, Any]:
    if target_count <= 0 or not candidate_examples:
        return {"passages": [], "source_ids": []}

    selected: list[dict[str, Any]] = []
    source_ids: list[str] = []
    shuffled_examples = list(candidate_examples)
    rng.shuffle(shuffled_examples)

    for source in shuffled_examples:
        remaining = target_count - len(selected)
        if remaining <= 0:
            break
        source_passages = _passages(source)
        if not source_passages:
            continue
        if len(source_passages) > remaining:
            sampled = rng.sample(source_passages, remaining)
        else:
            sampled = list(source_passages)
        selected.extend(dict(passage) for passage in sampled)
        source_id = str(source.get("id", ""))
        if source_id and source_id not in source_ids:
            source_ids.append(source_id)

    selected = _renumber_passages(selected[:target_count])
    return {"passages": selected, "source_ids": source_ids}


def _candidate_score(candidate: dict[str, Any]) -> tuple[bool, float, int]:
    return (
        bool(candidate.get("reference_leakage", False)),
        float(candidate.get("overlap", 1.0)),
        -len(candidate.get("passages") or []),
    )


def _finalize_noisy_example(
    example: dict[str, Any],
    candidate: dict[str, Any],
    target_count: int,
    overlap_threshold: float,
    max_attempts: int,
    fallback_used: bool,
    leakage_filtered: bool,
    filter_reason: str,
) -> dict[str, Any]:
    noisy_passages = _renumber_passages(candidate.get("passages") or [])
    noisy_example = dict(example)
    metadata = dict(example.get("metadata", {}) or {})
    source_ids = [str(source_id) for source_id in candidate.get("source_ids", []) if str(source_id)]

    metadata["evidence_setting"] = "noisy"
    metadata["rag_mode"] = "noisy"
    metadata["original_example_id"] = example.get("id", "")
    metadata["noisy_source_ids"] = source_ids
    metadata["noisy_source_id"] = source_ids[0] if source_ids else ""
    metadata["noisy_passage_ids"] = _passage_ids(noisy_passages)
    metadata["available_passage_ids"] = _passage_ids(noisy_passages)
    metadata["num_passages"] = len(noisy_passages)
    metadata["noisy_target_count"] = target_count
    metadata["noisy_actual_count"] = len(noisy_passages)
    metadata["noisy_reference_leakage_filtered"] = leakage_filtered
    metadata["noisy_overlap_threshold"] = overlap_threshold
    metadata["noisy_max_overlap"] = float(candidate.get("overlap", 0.0))
    metadata["noisy_fallback_used"] = fallback_used
    metadata["noisy_max_attempts"] = max_attempts
    if fallback_used:
        metadata["noisy_filter_reason"] = filter_reason

    noisy_example["metadata"] = metadata
    noisy_example["passages"] = noisy_passages
    return noisy_example


def _dummy_first_passage(example: dict[str, Any], rag_mode: str) -> tuple[str, list[str], str]:
    first_passage = _first_passage(example, rag_mode)
    first_text = str(first_passage.get("text") or "")
    cited_pid = str(first_passage.get("pid") or "p1") if first_text else ""
    cited_passage_ids = [cited_pid] if cited_pid else []
    return first_text[:120], cited_passage_ids, "dummy_first_passage"


def _template_rag(example: dict[str, Any], rag_mode: str) -> tuple[str, list[str], str]:
    reference_answer = str(example.get("reference_answer") or "")
    first_passage = _first_passage(example, rag_mode)
    if rag_mode == "no_evidence" or not first_passage:
        return "根据给定材料无法确定。", [], "template_rag"
    cited_pid = str(first_passage.get("pid") or "p1")
    generated_answer = f"根据给定材料，答案可能是：{reference_answer}。证据见 [{cited_pid}]。"
    return generated_answer, [cited_pid], "template_rag"


def _openai_rag(
    example: dict[str, Any],
    model: str,
    api_mode: str,
    rag_mode: str,
    client: Any,
    setup_error: str,
    request_timeout: float,
    max_retries: int,
    retry_sleep: float,
) -> tuple[str, list[str], str, str]:
    generator_name = f"openai_rag:{model}"
    if setup_error:
        return "", [], generator_name, setup_error

    prompt = _build_openai_rag_prompt(example, rag_mode)
    last_error = ""
    attempts = max(max_retries, 1)
    for attempt in range(1, attempts + 1):
        try:
            if api_mode == "chat_completions":
                generated_answer = _chat_completions_text(client, model, prompt, request_timeout)
            else:
                response = client.responses.create(
                    model=model,
                    input=[
                        {
                            "role": "system",
                            "content": "你是严谨的中文检索增强问答助手。只能依据用户提供的材料回答。",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,
                )
                generated_answer = _response_text(response)
            cited_passage_ids = _extract_cited_passage_ids(generated_answer, example)
            return generated_answer, cited_passage_ids, generator_name, ""
        except Exception as exc:
            last_error = str(exc)
            if attempt < attempts:
                delay = _retry_delay(str(exc), retry_sleep, attempt)
                print(
                    f"{example.get('id', '')} generation attempt {attempt} failed; "
                    f"retrying in {delay:.1f}s: {exc}"
                )
                time.sleep(delay)
    return "", [], generator_name, f"OpenAI generation failed after {attempts} attempts: {last_error}"


def _retry_delay(error_text: str, retry_sleep: float, attempt: int) -> float:
    """Use exponential backoff for provider throttling, fixed sleep otherwise."""
    normalized = error_text.lower()
    rate_limited = any(
        marker in normalized
        for marker in ("429", "rate limit", "ratelimit", "too many requests", "throttle")
    )
    if not rate_limited:
        return retry_sleep
    return min(retry_sleep * (2 ** max(attempt - 1, 0)), 120.0)


def _prepare_openai_client(
    generator: str,
    base_url: str | None = None,
    request_timeout: float = 90.0,
) -> tuple[Any, str]:
    if generator != "openai_rag":
        return None, ""

    if not os.environ.get("OPENAI_API_KEY"):
        error = "OPENAI_API_KEY is not set."
        print(error)
        return None, error

    try:
        from openai import OpenAI
    except ImportError:
        error = "openai Python SDK is not installed. Run: pip install openai"
        print(error)
        return None, error

    if base_url:
        return OpenAI(base_url=base_url, timeout=request_timeout), ""
    return OpenAI(timeout=request_timeout), ""


def _build_openai_rag_prompt(example: dict[str, Any], rag_mode: str) -> str:
    question = str(example.get("question") or "")
    passages = _select_passages(example, rag_mode)
    formatted_passages = []
    for idx, passage in enumerate(passages, start=1):
        if not isinstance(passage, dict):
            continue
        pid = str(passage.get("pid") or f"p{idx}")
        text = str(passage.get("text") or "").strip()
        if text:
            formatted_passages.append(f"[{pid}] {text}")

    if rag_mode == "no_evidence":
        evidence_text = "当前没有提供参考材料。如果无法确定，请回答根据给定材料无法确定。"
    else:
        evidence_text = "\n".join(formatted_passages) if formatted_passages else "（无可用材料）"
    return (
        "请回答下面的问题。\n"
        "要求：\n"
        "1. 只能根据给定材料回答，不要使用材料之外的知识。\n"
        "2. 如果材料不足，请回答“根据给定材料无法确定”。\n"
        "3. 每个事实性句子后尽量加引用，例如 [p1]、[p2]。\n"
        "4. 答案应简洁，直接回答问题。\n\n"
        f"问题：{question}\n\n"
        f"给定材料：\n{evidence_text}"
    )


def _response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text).strip()

    chunks: list[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text:
                chunks.append(str(text))
    return "\n".join(chunks).strip()


def _chat_completion_text(response: Any) -> str:
    choices = getattr(response, "choices", []) or []
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", "") if message is not None else ""
    return str(content or "").strip()


def _chat_completions_text(
    client: Any,
    model: str,
    prompt: str,
    request_timeout: float,
) -> str:
    messages = [
        {
            "role": "system",
            "content": "你是严谨的中文检索增强问答助手。只能依据用户提供的材料回答。",
        },
        {"role": "user", "content": prompt},
    ]
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
        )
        return _chat_completion_text(response)
    except Exception as sdk_exc:
        raw_text = _raw_chat_completions_text(client, model, messages, request_timeout)
        if raw_text:
            return raw_text
        raise sdk_exc


def _raw_chat_completions_text(
    client: Any,
    model: str,
    messages: list[dict[str, str]],
    request_timeout: float,
) -> str:
    try:
        import httpx
    except ImportError:
        return ""

    base_url = str(getattr(client, "base_url", "")).rstrip("/")
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not base_url or not api_key:
        return ""

    response = httpx.post(
        f"{base_url}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "Chinese-RAG-Eval/0.1",
        },
        json={"model": model, "messages": messages, "temperature": 0},
        timeout=request_timeout,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Compatible API returned {response.status_code}: {response.text[:1000]}")

    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return str(message.get("content") or "").strip()


def _extract_cited_passage_ids(answer: str, example: dict[str, Any]) -> list[str]:
    valid_ids = {
        str(passage.get("pid"))
        for passage in (example.get("passages") or [])
        if isinstance(passage, dict) and passage.get("pid")
    }
    found = []
    for pid in re.findall(r"\[(p\d+)\]", answer):
        if pid in valid_ids and pid not in found:
            found.append(pid)
    return found


def _first_passage(example: dict[str, Any], rag_mode: str = "clean") -> dict[str, Any]:
    passages = _select_passages(example, rag_mode)
    if passages and isinstance(passages, list) and isinstance(passages[0], dict):
        return passages[0]
    return {}


def _select_passages(example: dict[str, Any], rag_mode: str) -> list[dict[str, Any]]:
    passages = _passages(example)
    if rag_mode == "no_evidence":
        return []
    if rag_mode == "first_only":
        return [passages[0]] if passages else []
    return passages


def _passages(example: dict[str, Any]) -> list[dict[str, Any]]:
    passages = example.get("passages") or []
    if not isinstance(passages, list):
        return []
    return [passage for passage in passages if isinstance(passage, dict)]


def _passage_ids(passages: list[Any]) -> list[str]:
    passage_ids: list[str] = []
    for idx, passage in enumerate(passages, start=1):
        if isinstance(passage, dict):
            passage_ids.append(str(passage.get("pid") or f"p{idx}"))
    return passage_ids


def _renumber_passages(passages: list[Any]) -> list[dict[str, Any]]:
    renumbered: list[dict[str, Any]] = []
    for idx, passage in enumerate(passages, start=1):
        if not isinstance(passage, dict):
            continue
        copied = dict(passage)
        copied["pid"] = f"p{idx}"
        renumbered.append(copied)
    return renumbered


def _joined_passage_text(passages: list[dict[str, Any]]) -> str:
    return "".join(str(passage.get("text") or "") for passage in passages if isinstance(passage, dict))


def _normalize_for_filter(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


def _has_reference_leakage(reference_answer: str, passages: list[dict[str, Any]]) -> bool:
    reference = _normalize_for_filter(reference_answer)
    if not reference:
        return False
    evidence_text = _normalize_for_filter(_joined_passage_text(passages))
    return reference in evidence_text


def lexical_overlap(question: str, evidence_text: str) -> float:
    """Character-set overlap from question to evidence text."""
    question_chars = {char for char in _normalize_for_filter(question) if not char.isspace()}
    evidence_chars = {char for char in _normalize_for_filter(evidence_text) if not char.isspace()}
    if not question_chars or not evidence_chars:
        return 0.0
    return len(question_chars & evidence_chars) / len(question_chars)


def _print_evidence_dry_run(
    source_examples: list[dict[str, Any]],
    generation_examples: list[dict[str, Any]],
    rag_mode: str,
    noisy_overlap_threshold: float,
) -> None:
    total = len(generation_examples)
    if total == 0:
        print("total_examples: 0")
        return

    consistent = 0
    leakage_count = 0
    overlaps: list[float] = []
    over_threshold_count = 0
    fallback_count = 0
    noisy_sources: set[str] = set()

    source_by_id = {str(example.get("id", "")): example for example in source_examples}
    for example in generation_examples:
        metadata = example.get("metadata") or {}
        clean_example = source_by_id.get(str(example.get("id", "")), example)
        clean_count = len(_passages(clean_example))
        actual_count = len(_select_passages(example, rag_mode))
        if clean_count == actual_count:
            consistent += 1

        selected_passages = _select_passages(example, rag_mode)
        if _has_reference_leakage(example.get("reference_answer", ""), selected_passages):
            leakage_count += 1
        overlap = lexical_overlap(example.get("question", ""), _joined_passage_text(selected_passages))
        overlaps.append(overlap)
        if overlap > noisy_overlap_threshold:
            over_threshold_count += 1
        if metadata.get("noisy_fallback_used"):
            fallback_count += 1
        for source_id in metadata.get("noisy_source_ids") or []:
            noisy_sources.add(str(source_id))

    mean_overlap = sum(overlaps) / len(overlaps) if overlaps else 0.0
    max_overlap = max(overlaps) if overlaps else 0.0
    print(f"total_examples: {total}")
    print(f"passage_count_consistency_rate: {consistent / total:.4f}")
    print(f"reference_leakage_count: {leakage_count}")
    print(f"question_evidence_overlap_mean: {mean_overlap:.4f}")
    print(f"question_evidence_overlap_max: {max_overlap:.4f}")
    print(f"overlap_over_threshold_count: {over_threshold_count}")
    print(f"fallback_used_count: {fallback_count}")
    print(f"unique_noisy_source_count: {len(noisy_sources)}")
    print("sample_examples:")
    for example in generation_examples[:5]:
        metadata = example.get("metadata") or {}
        clean_example = source_by_id.get(str(example.get("id", "")), example)
        print(
            json.dumps(
                {
                    "id": example.get("id", ""),
                    "question": example.get("question", ""),
                    "reference_answer": example.get("reference_answer", ""),
                    "clean_passage_ids": _passage_ids(_passages(clean_example)),
                    "noisy_source_ids": metadata.get("noisy_source_ids", []),
                    "noisy_passage_ids": _passage_ids(_select_passages(example, rag_mode)),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
