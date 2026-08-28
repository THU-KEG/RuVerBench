"""Generate DeepResearch rubric predictions for RuVerBench."""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prompting import deepresearch_batch_prompt, deepresearch_single_prompt
from runtime import APIModel, fallback_binary_label


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", value).strip("._") or "judge"


def extract_json(text: str) -> Any:
    start = min((i for i in (text.find("["), text.find("{")) if i >= 0), default=-1)
    if start < 0:
        raise ValueError("judge response contains no JSON")
    end = max(text.rfind("]"), text.rfind("}"))
    if end < start:
        raise ValueError("judge response contains incomplete JSON")
    return json.loads(text[start : end + 1])


def normalize_answer(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text.startswith("yes") or text in {"1", "true", "positive"}:
        return True
    if text.startswith("no") or text in {"0", "false", "negative"}:
        return False
    raise ValueError(f"invalid coverage value: {value!r}")


def parse_single_answer(raw: str | None) -> tuple[bool, str]:
    text = (raw or "").strip()
    lowered = text.lower()
    if lowered.startswith("yes"):
        return True, text[3:].lstrip(": ")
    if lowered.startswith("no"):
        return False, text[2:].lstrip(": ")
    parsed = extract_json(text)
    item = parsed[0] if isinstance(parsed, list) and parsed else parsed
    if not isinstance(item, dict):
        raise ValueError("single judge output is not an object")
    value = item.get("covered", item.get("answer"))
    return normalize_answer(value), str(item.get("justification", item.get("reasoning", "")))


def evaluate_item(
    item: dict[str, Any],
    rubric_item: dict[str, Any],
    api: APIModel,
    batch_size: int,
    style: str,
    model_name: str = "response",
) -> dict[str, Any]:
    points = rubric_item.get("rubric", [])
    response = item.get("response", "")
    question = item.get("question", "")
    outputs: list[dict[str, Any]] = []
    for start in range(0, len(points), batch_size):
        batch = points[start : start + batch_size]
        if len(batch) == 1:
            prompt = deepresearch_single_prompt(question, response, batch[0], style)
        else:
            prompt = deepresearch_batch_prompt(question, response, batch, style, index_offset=start)
        try:
            system = (
                "You are a helpful assistant that helps determine if a rubric is covered in an AI response."
                if len(batch) == 1
                else "You are a helpful assistant that helps determine if rubrics are covered in an AI response."
            )
            raw = api.generate_chat(
                [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                max_tokens=8192,
                temperature=0.0,
            )
            if len(batch) == 1:
                covered, justification = parse_single_answer(raw)
                by_index = {start: {"covered": covered, "justification": justification}}
            else:
                parsed = extract_json(raw or "")
                parsed_items = parsed if isinstance(parsed, list) else [parsed]
                by_index = {int(x["point_index"]): x for x in parsed_items if isinstance(x, dict) and "point_index" in x}
        except Exception as exc:
            by_index = {}
            parse_error = f"judge output could not be parsed: {exc}"
        else:
            parse_error = ""
        for offset, point in enumerate(batch):
            index = start + offset
            candidate = by_index.get(index)
            try:
                covered = normalize_answer(candidate.get("covered")) if candidate else None
            except (AttributeError, ValueError) as exc:
                covered = None
                parse_error = parse_error or f"invalid coverage value: {exc}"
            if covered is None:
                covered = fallback_binary_label(f"{item['id']}::{index}")
                justification = (
                    f"{parse_error or 'missing point_index'}; assigned uniformly random "
                    f"{'positive' if covered else 'negative'} label"
                )
            else:
                justification = str(candidate.get("justification", ""))
            weight = point.get("weight", 1)
            outputs.append({"point": point["point"], "weight": weight, "covered": covered, "justification": justification})
    total_weight = sum(point.get("weight", 1) for point in points)
    covered_weight = sum(row["weight"] for row in outputs if row["covered"])
    return {
        "id": item["id"],
        "model": model_name,
        "metric": "Evaluation",
        "evaluator": api.model_name,
        "result": {
            "m_weighted": covered_weight,
            "total_weight": total_weight,
            "recall": round(covered_weight / total_weight, 4) if total_weight else 0.0,
            "coverage_results": outputs,
        },
    }


def run(args: argparse.Namespace) -> Path:
    responses = {str(row["id"]): row for row in read_json(args.model_file)}
    rubric_rows = {str(row["id"]): row for row in read_json(args.rubrics_file)}
    selected = [(key, responses[key], rubric_rows[key]) for key in responses if key in rubric_rows]
    if args.limit > 0:
        selected = selected[: args.limit]
    if not selected:
        raise ValueError("no matching response/rubric records")

    judge_dir = Path(args.result_dir) / "rubric_eval" / safe_name(args.judge_model)
    output = judge_dir / f"{Path(args.model_file).stem}_evaluation_results.json"
    api = APIModel(Path(args.result_dir) / "cache" / safe_name(args.judge_model), args.judge_base_url, args.judge_model, args.judge_api_key)
    try:
        results: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
            futures = {
                pool.submit(
                    evaluate_item,
                    response,
                    rubric,
                    api,
                    max(1, args.batch_size),
                    args.prompt_style,
                    Path(args.model_file).stem,
                ): key
                for key, response, rubric in selected
            }
            for future in as_completed(futures):
                result = future.result()
                results[str(result["id"])] = result
        ordered = [results[key] for key, _, _ in selected]
        atomic_json(output, ordered)
    finally:
        api.save_cache()
    return output


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate DeepResearch rubric predictions.")
    p.add_argument("--model_file", required=True)
    p.add_argument("--rubrics_file", required=True)
    p.add_argument("--result_dir", required=True)
    p.add_argument("--judge_model", required=True)
    p.add_argument("--judge_base_url", required=True)
    p.add_argument("--judge_api_key", default="EMPTY")
    p.add_argument("--max_workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--prompt_style", default="standard", choices=["standard", "strict", "semantic", "evidence_first"])
    return p


if __name__ == "__main__":
    print(run(parser().parse_args()))
