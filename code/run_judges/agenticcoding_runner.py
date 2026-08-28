"""Generate AgenticCoding checklist predictions for RuVerBench."""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prompting import agenticcoding_prompt
from runtime import APIModel, fallback_binary_label


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
        if isinstance(value, dict):
            records.append(value)
    return records


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)


def extract_json(text: str) -> Any:
    starts = [index for index in (text.find("["), text.find("{")) if index >= 0]
    if not starts:
        raise ValueError("judge response contains no JSON")
    start = min(starts)
    end = max(text.rfind("]"), text.rfind("}"))
    if end < start:
        raise ValueError("judge response contains incomplete JSON")
    return json.loads(text[start : end + 1])


def limit_text(value: Any, limit: int) -> Any:
    if not isinstance(value, str) or limit <= 0 or len(value) <= limit:
        return value
    half = max(1, (limit - 50) // 2)
    return value[:half] + "\n[content truncated]\n" + value[-half:]


def context_strings(record: dict[str, Any], max_chars: int) -> tuple[str, str]:
    tools = record.get("tools", [])
    messages = []
    for original in record.get("messages", []):
        message = deepcopy(original)
        if message.get("role") == "tool":
            message["content"] = limit_text(message.get("content", ""), 5000)
        elif message.get("role") == "assistant":
            message["content"] = limit_text(message.get("content", ""), 50000)
            message["reasoning_content"] = limit_text(message.get("reasoning_content", ""), 50000)
        messages.append(message)
    tools_text = "\n".join(json.dumps(item, ensure_ascii=False) for item in tools)
    messages_text = "\n".join(json.dumps(item, ensure_ascii=False) for item in messages)
    if max_chars > 0 and len(tools_text) + len(messages_text) > max_chars:
        tool_budget = min(len(tools_text), max_chars // 3)
        message_budget = max_chars - tool_budget
        tools_text = limit_text(tools_text, tool_budget)
        messages_text = limit_text(messages_text, message_budget)
    return tools_text, messages_text


def find_trajectory(path: str | Path, instance_id: str) -> dict[str, Any] | None:
    target = Path(path)
    files = [target] if target.is_file() else sorted(target.glob("*.jsonl"))
    candidates = []
    for file in files:
        for record in read_jsonl(file):
            if record.get("meta", {}).get("session_id") == instance_id:
                candidates.append(record)
    if not candidates:
        return None
    with_tools = [item for item in candidates if item.get("tools")]
    return max(with_tools or candidates, key=lambda item: len(item.get("messages", [])))


def flatten_checks(case: dict[str, Any]) -> list[dict[str, Any]]:
    checks = []
    for category, group in case.get("checklist", {}).items():
        for item in group.get("checks", []):
            check = dict(item)
            check["category"] = category
            checks.append(check)
    return checks


def normalize_result(value: Any) -> str:
    result = str(value).strip().lower()
    if result in {"success", "fail"}:
        return result
    raise ValueError(f"invalid result value: {value!r}")


def fallback_check(check_id: str, reason: str, key: str = "") -> dict[str, str]:
    result = "success" if fallback_binary_label(key or check_id) else "fail"
    return {
        "check_id": check_id,
        "result": result,
        "reasoning": f"{reason}; assigned uniformly random {result} label",
    }


def parse_checks(
    raw: str | None,
    expected: list[dict[str, Any]],
    fallback_prefix: str = "",
) -> list[dict[str, str]]:
    expected_ids = [str(item["check_id"]) for item in expected]
    def fallback(check_id: str, reason: str) -> dict[str, str]:
        key = f"{fallback_prefix}::{check_id}" if fallback_prefix else check_id
        return fallback_check(check_id, reason, key)
    try:
        parsed = extract_json(raw or "")
        values = parsed if isinstance(parsed, list) else [parsed]
        by_id: dict[str, dict[str, Any]] = {}
        duplicate: set[str] = set()
        for value in values:
            if not isinstance(value, dict) or "check_id" not in value:
                continue
            check_id = str(value["check_id"])
            if check_id in by_id:
                duplicate.add(check_id)
            else:
                by_id[check_id] = value
        output = []
        for check_id in expected_ids:
            if check_id in duplicate:
                output.append(fallback(check_id, "duplicate check_id in judge output"))
                continue
            value = by_id.get(check_id)
            if value is None:
                output.append(fallback(check_id, "judge output omitted this check_id"))
                continue
            try:
                result = normalize_result(value.get("result"))
            except ValueError as exc:
                output.append(fallback(check_id, str(exc)))
                continue
            output.append({
                "check_id": check_id,
                "result": result,
                "reasoning": str(value.get("reasoning", "")),
            })
        return output
    except Exception as exc:
        return [fallback(check_id, f"judge output could not be parsed: {exc}") for check_id in expected_ids]


def evaluate_case(case: dict[str, Any], trajectory: dict[str, Any], api: APIModel, batch_size: int, style: str, max_chars: int) -> dict[str, Any]:
    checks = flatten_checks(case)
    tools_text, messages_text = context_strings(trajectory, max_chars)
    evaluated: list[dict[str, str]] = []
    for start in range(0, len(checks), batch_size):
        batch = checks[start : start + batch_size]
        prompt = agenticcoding_prompt(tools_text, messages_text, batch, style)
        try:
            raw = api.generate_chat([{"role": "user", "content": prompt}], max_tokens=1024, temperature=0.0)
        except Exception as exc:
            raw = None
            parsed = [
                fallback_check(
                    str(item["check_id"]),
                    f"judge request failed: {exc}",
                    f"{case['instance_id']}::{item['check_id']}",
                )
                for item in batch
            ]
        else:
            parsed = parse_checks(raw, batch, fallback_prefix=str(case["instance_id"]))
        evaluated.extend(parsed)

    by_category: dict[str, dict[str, Any]] = {}
    for check, result in zip(checks, evaluated):
        category = check["category"]
        by_category.setdefault(category, {"description": case["checklist"][category].get("description", ""), "checks": []})
        by_category[category]["checks"].append({
            "instance_id": case["instance_id"],
            "category": category,
            **result,
        })
    success_count = sum(item["result"] == "success" for item in evaluated)
    reward = round(success_count / len(evaluated), 3) if evaluated else 0.0
    return {
        "instance_id": case["instance_id"],
        "success": True,
        "eval_result": {"model": api.model_name},
        **by_category,
        "reward": reward,
        "binary_reward": int(reward == 1.0),
    }


def run(args: argparse.Namespace) -> Path:
    cases = {row["instance_id"]: row for row in read_jsonl(args.data)}
    case_ids = [args.case] if args.case else list(cases)
    case_ids = [key for key in case_ids if key in cases]
    if args.limit > 0:
        case_ids = case_ids[: args.limit]
    if not case_ids:
        raise ValueError("no matching AgenticCoding cases")

    output = Path(args.output)
    api = APIModel(output.parent / "cache" / safe_name(args.model), args.judge_base_url, args.model, args.judge_api_key)
    results: list[dict[str, Any]] = []
    try:
        tasks = []
        for instance_id in case_ids:
            trajectory = find_trajectory(args.trajectories, instance_id)
            if trajectory is not None:
                tasks.append((cases[instance_id], trajectory))
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {
                pool.submit(evaluate_case, case, trajectory, api, max(1, args.batch_size), args.prompt_style, args.max_prompt_chars): case["instance_id"]
                for case, trajectory in tasks
            }
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
        results.sort(key=lambda item: case_ids.index(item["instance_id"]))
    finally:
        api.save_cache()
    summary = {
        "total": len(results),
        "success_count": sum(item.get("success", False) for item in results),
        "avg_reward": round(sum(item.get("reward", 0.0) for item in results) / len(results), 3) if results else 0.0,
        "pass_count": sum(item.get("binary_reward") == 1 for item in results),
    }
    write_json(output, {"results": results, "summary": summary})
    return output


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", value).strip("._") or "judge"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate AgenticCoding checklist predictions.")
    p.add_argument("--trajectories", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--judge-base-url", required=True)
    p.add_argument("--judge-api-key", default="EMPTY")
    p.add_argument("--case", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--prompt-style", default="standard", choices=["standard", "strict", "semantic", "evidence_first"])
    p.add_argument("--max-prompt-chars", type=int, default=0)
    return p


if __name__ == "__main__":
    print(run(parser().parse_args()))
