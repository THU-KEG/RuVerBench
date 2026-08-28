#!/usr/bin/env python3
"""Validate packaged RuVerBench data, taxonomy, examples, and result artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def read_json(relative: str) -> Any:
    path = ROOT / relative
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(relative: str) -> list[dict[str, Any]]:
    path = ROOT / relative
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{relative}:{line_number} is not a JSON object")
        rows.append(value)
    return rows


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def ac_dataset_keys(rows: list[dict[str, Any]]) -> set[tuple[str, str, str]]:
    return {
        (str(row["instance_id"]), str(category), str(check["check_id"]))
        for row in rows
        for category, group in row.get("checklist", {}).items()
        for check in group.get("checks", [])
    }


def ac_label_keys(payload: dict[str, Any]) -> tuple[set[tuple[str, str, str]], dict[tuple[str, str, str], bool]]:
    keys: set[tuple[str, str, str]] = set()
    labels: dict[tuple[str, str, str], bool] = {}
    for row in payload.get("results", []):
        instance_id = str(row["instance_id"])
        for category, group in row.items():
            if not isinstance(group, dict):
                continue
            for check in group.get("checks", []):
                key = (instance_id, str(check.get("category", category)), str(check["check_id"]))
                result = str(check["result"]).lower()
                require(result in {"success", "fail"}, f"invalid AgenticCoding label: {key}={result}")
                keys.add(key)
                labels[key] = result == "success"
    return keys, labels


def ac_taxonomy_keys(payload: dict[str, Any]) -> set[tuple[str, str, str]]:
    assignments = payload["assignments"]
    groups = assignments.values() if isinstance(assignments, dict) else [assignments]
    return {
        (str(row["instance_id"]), str(row["raw_category"]), str(row["check_id"]))
        for group in groups
        for row in group
    }


def validate_ac_taxonomy_summary(
    payload: dict[str, Any],
    labels: dict[tuple[str, str, str], bool],
) -> None:
    counters: dict[str, dict[str, Any]] = {
        category: {"total": 0, "positive": 0, "atoms": {}}
        for category in payload["category_order"]
    }
    assignments = payload["assignments"]
    groups = assignments.values() if isinstance(assignments, dict) else [assignments]
    for group in groups:
        for row in group:
            key = (str(row["instance_id"]), str(row["raw_category"]), str(row["check_id"]))
            category = str(row["semantic_category"])
            atom = str(row["semantic_atom"])
            counters[category]["total"] += 1
            counters[category]["positive"] += int(labels[key])
            counters[category]["atoms"][atom] = counters[category]["atoms"].get(atom, 0) + 1
    for category, expected in counters.items():
        actual = payload["summary"].get(category, {})
        require(actual.get("total") == expected["total"], f"taxonomy summary total mismatch: {category}")
        require(actual.get("positive") == expected["positive"], f"taxonomy summary positive mismatch: {category}")
        require(actual.get("negative") == expected["total"] - expected["positive"], f"taxonomy summary negative mismatch: {category}")
        require(actual.get("atoms") == expected["atoms"], f"taxonomy summary atom mismatch: {category}")


def validate_deepresearch(prefix: str, expected_rows: int, expected_points: int) -> None:
    dataset = read_json(f"{prefix}_dataset.json")
    responses = read_json("data/benchmark/deepresearch_responses.json")
    labels = read_json(f"{prefix}_labels.json")
    taxonomy = read_json(f"{prefix}_taxonomy.json")
    require(len(dataset) == expected_rows, f"{prefix}: expected {expected_rows} dataset rows")
    require(len(labels) == expected_rows, f"{prefix}: expected {expected_rows} label rows")
    dataset_ids = {str(row["id"]) for row in dataset}
    label_by_id = {str(row["id"]): row for row in labels}
    require(dataset_ids == set(label_by_id), f"{prefix}: dataset/label IDs differ")
    response_ids = {str(row["id"]) for row in responses}
    require(dataset_ids <= response_ids, f"{prefix}: response IDs are incomplete")
    point_count = sum(len(row.get("rubric", [])) for row in dataset)
    label_count = sum(len(row.get("result", {}).get("coverage_results", [])) for row in labels)
    require(point_count == expected_points, f"{prefix}: expected {expected_points} rubric points")
    require(label_count == expected_points, f"{prefix}: expected {expected_points} labels")
    require(len(taxonomy["points"]) == expected_points, f"{prefix}: taxonomy count differs")
    allowed = set(taxonomy["category_order"])
    for point in taxonomy["points"]:
        qid = str(point["question_id"])
        index = int(point["point_index"])
        coverage = label_by_id[qid]["result"]["coverage_results"]
        require(index < len(coverage), f"{prefix}: bad point_index for {point['point_id']}")
        require(str(coverage[index]["point"]) == str(point["point"]), f"{prefix}: point text mismatch")
        require(bool(coverage[index]["covered"]) == bool(point["covered"]), f"{prefix}: label mismatch")
        require(point["category"] in allowed, f"{prefix}: unknown category {point['category']}")


def validate_agenticcoding(
    dataset_path: str,
    labels_path: str,
    taxonomy_path: str,
    expected_rows: int,
    expected_checks: int,
) -> None:
    dataset = read_jsonl(dataset_path)
    labels = read_json(labels_path)
    taxonomy = read_json(taxonomy_path)
    dataset_keys = ac_dataset_keys(dataset)
    label_keys, _ = ac_label_keys(labels)
    taxonomy_keys = ac_taxonomy_keys(taxonomy)
    require(len(dataset) == expected_rows, f"{dataset_path}: expected {expected_rows} rows")
    require(len(dataset_keys) == expected_checks, f"{dataset_path}: expected {expected_checks} checks")
    require(dataset_keys == label_keys, f"{labels_path}: keys do not match dataset")
    require(dataset_keys == taxonomy_keys, f"{taxonomy_path}: assignments do not match dataset")
    _, labels_by_key = ac_label_keys(labels)
    validate_ac_taxonomy_summary(taxonomy, labels_by_key)


def validate_trajectories() -> None:
    cases = read_jsonl("data/benchmark/agenticcoding_dataset.jsonl")
    trajectories = read_jsonl("data/benchmark/agenticcoding_trajectories.jsonl")
    case_ids = {str(row["instance_id"]) for row in cases}
    trajectory_ids = {
        str(row.get("meta", {}).get("session_id"))
        for row in trajectories
        if row.get("meta", {}).get("session_id")
    }
    require(case_ids <= trajectory_ids, "AgenticCoding trajectories are incomplete")


def validate_examples() -> None:
    dr = read_json("data/predictions/examples/deepresearch/prediction_example.json")
    ac = read_json("data/predictions/examples/agenticcoding/prediction_example.json")
    require(isinstance(dr, list) and dr, "DeepResearch prediction example is empty")
    require(all(row.get("result", {}).get("coverage_results") for row in dr), "bad DeepResearch example")
    require(isinstance(ac, dict) and ac.get("results"), "AgenticCoding prediction example is empty")


def validate_result_pairs() -> None:
    stems = [
        "results/strategies/prompt/prompt_sensitivity_table",
        "results/strategies/batch/batch_size_trend",
        "results/strategies/voting/self_voting_gain",
    ]
    for stem in stems:
        json_rows = read_json(f"{stem}.json")
        with (ROOT / f"{stem}.csv").open(encoding="utf-8", newline="") as handle:
            csv_rows = list(csv.DictReader(handle))
        require(len(json_rows) == len(csv_rows), f"{stem}: JSON/CSV row counts differ")
    leaderboard = read_json("results/main_leaderboard/main_leaderboard.json")
    require(set(leaderboard) == {"DeepResearch", "AgenticCoding"}, "bad leaderboard domains")
    require(all(len(leaderboard[domain]) == 18 for domain in leaderboard), "leaderboard must contain 18 models")


def validate_subset_metadata() -> None:
    metadata = read_json("data/strategy_fixed20_subset/subset_metadata.json")
    require(metadata["deepresearch"] == {"questions": 60, "points": 303}, "bad DeepResearch subset metadata")
    require(metadata["agenticcoding"] == {"instances": 42, "checks": 177}, "bad AgenticCoding subset metadata")


def main() -> None:
    validate_deepresearch("data/benchmark/deepresearch", 298, 1615)
    validate_deepresearch("data/strategy_fixed20_subset/deepresearch_subset", 60, 303)
    validate_agenticcoding(
        "data/benchmark/agenticcoding_dataset.jsonl",
        "data/benchmark/agenticcoding_labels.json",
        "data/benchmark/agenticcoding_taxonomy.json",
        210,
        843,
    )
    validate_agenticcoding(
        "data/strategy_fixed20_subset/agenticcoding_subset_dataset.jsonl",
        "data/strategy_fixed20_subset/agenticcoding_subset_labels.json",
        "data/strategy_fixed20_subset/agenticcoding_taxonomy.json",
        42,
        177,
    )
    validate_trajectories()
    validate_examples()
    validate_result_pairs()
    validate_subset_metadata()
    print("RuVerBench package validation passed")


if __name__ == "__main__":
    main()
