#!/usr/bin/env python3
"""Score one fixed-subset strategy prediction, optionally against a baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MAIN_CODE = ROOT / "code" / "main_leaderboard"
if str(MAIN_CODE) not in sys.path:
    sys.path.insert(0, str(MAIN_CODE))

from compute_main_leaderboard import score_agenticcoding_file, score_deepresearch_file

SUBSET = ROOT / "data" / "strategy_fixed20_subset"


def score(domain: str, prediction: Path) -> dict[str, Any]:
    if domain == "deepresearch":
        return score_deepresearch_file(
            prediction,
            SUBSET / "deepresearch_subset_taxonomy.json",
        )
    return score_agenticcoding_file(
        prediction,
        SUBSET / "agenticcoding_taxonomy.json",
        SUBSET / "agenticcoding_subset_labels.json",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=["deepresearch", "agenticcoding"], required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction = args.prediction.resolve()
    if not prediction.is_file():
        raise SystemExit(f"Prediction file does not exist: {prediction}")
    current = score(args.domain, prediction)
    payload: dict[str, Any] = {
        "domain": "DeepResearch" if args.domain == "deepresearch" else "AgenticCoding",
        "prediction_file": str(prediction),
        "score": current,
    }
    if args.baseline:
        baseline_path = args.baseline.resolve()
        if not baseline_path.is_file():
            raise SystemExit(f"Baseline file does not exist: {baseline_path}")
        baseline = score(args.domain, baseline_path)
        payload["baseline_file"] = str(baseline_path)
        payload["baseline_score"] = baseline
        payload["delta_x100"] = {
            "overall": (current["macro_bal_acc"] - baseline["macro_bal_acc"]) * 100,
            "positive_recall": (
                current["macro_positive_recall"] - baseline["macro_positive_recall"]
            ) * 100,
            "negative_recall": (
                current["macro_negative_recall"] - baseline["macro_negative_recall"]
            ) * 100,
        }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(args.output.resolve())
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
