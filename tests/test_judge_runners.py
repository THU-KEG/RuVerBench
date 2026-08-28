import hashlib
import json
import sys
import unittest
from unittest.mock import patch
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "run_judges"))
sys.path.insert(0, str(ROOT / "code" / "main_leaderboard"))

import agenticcoding_runner
import deepresearch_runner
from agenticcoding_runner import evaluate_case, parse_checks
from compute_main_leaderboard import iter_ac_checks
from deepresearch_runner import evaluate_item
from prompting import (
    agenticcoding_prompt,
    deepresearch_batch_prompt,
    deepresearch_single_prompt,
)


class FakeJudge:
    model_name = "mock-judge"

    def generate_chat(self, messages, **kwargs):
        prompt = messages[-1]["content"]
        if "point_index=" in prompt:
            indexes = []
            for line in prompt.splitlines():
                if line.startswith("point_index="):
                    indexes.append(int(line.split("=", 1)[1].split(":", 1)[0]))
            return json.dumps([
                {"point_index": index, "covered": index % 2 == 0, "justification": "mock evidence"}
                for index in indexes
            ])
        if "<criterion>" in prompt:
            return "yes: mock evidence"
        check_ids = []
        for line in prompt.splitlines():
            if "check_id=" in line:
                check_ids.append(line.split("check_id=", 1)[1].split(";", 1)[0])
            elif line.startswith("Check ID:"):
                check_ids.append(line.split(":", 1)[1].strip())
        return json.dumps([
            {"check_id": check_id, "result": "success", "reasoning": "mock evidence"}
            for check_id in check_ids
        ])

    def save_cache(self):
        pass


class UnparseableJudge:
    model_name = "unparseable-judge"

    def generate_chat(self, messages, **kwargs):
        return "not a valid judgment"

    def save_cache(self):
        pass


class RunnerTests(unittest.TestCase):
    def test_run_steps_packaged_result_paths_exist(self):
        run_steps = (ROOT / "RUN_STEPS.md").read_text(encoding="utf-8")
        documented = [
            line.strip()
            for line in run_steps.splitlines()
            if line.strip().startswith("results/")
        ]
        self.assertTrue(documented)
        for relative_path in documented:
            self.assertTrue((ROOT / relative_path).is_file(), relative_path)

    def test_standard_prompt_snapshots(self):
        prompts = {
            "dr_single": deepresearch_single_prompt("Q", "A", {"point": "R"}, "standard"),
            "dr_batch": deepresearch_batch_prompt(
                "Q", "A", [{"point": "R1"}, {"point": "R2\nx"}], "standard", 3
            ),
            "ac_single": agenticcoding_prompt(
                "T", "M", [{"category": "C", "check_id": "I", "description": "D"}], "standard"
            ),
            "ac_batch": agenticcoding_prompt(
                "T",
                "M",
                [
                    {"category": "C", "check_id": "I", "description": "D"},
                    {"category": "C2", "check_id": "I2", "description": "D2"},
                ],
                "standard",
            ),
        }
        expected = {
            "dr_single": "2cd242f5aaf7357fc475a64cb92d2bf460eab354a2a6849ddc8e795390bc3b1e",
            "dr_batch": "24faea8b81c66ec0b3b48f50f5e23cc4781b86ed82fe00388ea708f1d0f07ac3",
            "ac_single": "bee7dbf2ec62a499407a5ef53db10483b531c0723c9a4899420fcff8d581fb52",
            "ac_batch": "a261aebe42d7511984bd08e002757d8ace2cbab29f6756efbc31f7f06180a2d2",
        }
        actual = {
            name: hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            for name, prompt in prompts.items()
        }
        self.assertEqual(actual, expected)

    def test_deepresearch_output_keeps_prediction_schema(self):
        item = {"id": "DRB2_1", "question": "Q", "response": "A"}
        rubrics = {"rubric": [
            {"point": "first", "weight": 1},
            {"point": "second", "weight": 2},
            {"point": "third", "weight": 3},
        ]}
        result = evaluate_item(item, rubrics, FakeJudge(), batch_size=2, style="standard", model_name="fixture")
        self.assertEqual(result["id"], "DRB2_1")
        self.assertEqual(result["model"], "fixture")
        self.assertEqual(len(result["result"]["coverage_results"]), 3)
        self.assertEqual(result["result"]["m_weighted"], 4)
        self.assertEqual(result["result"]["total_weight"], 6)

    def test_agenticcoding_output_keeps_category_schema(self):
        case = {
            "instance_id": "case-1",
            "checklist": {
                "Rules": {
                    "description": "rules",
                    "checks": [
                        {"check_id": "r1", "description": "follow the rule", "check_type": "compliance"}
                    ],
                }
            },
        }
        trajectory = {"tools": [], "messages": [{"role": "assistant", "content": "done"}]}
        result = evaluate_case(case, trajectory, FakeJudge(), batch_size=1, style="standard", max_chars=0)
        self.assertEqual(result["instance_id"], "case-1")
        self.assertEqual(result["reward"], 1.0)
        self.assertEqual(result["Rules"]["checks"][0]["check_id"], "r1")
        self.assertEqual(len(iter_ac_checks({"results": [result]})), 1)

    def test_unparsable_labels_use_random_fallback(self):
        item = {"id": "DRB2_1", "question": "Q", "response": "A"}
        rubrics = {"rubric": [{"point": "first"}, {"point": "second"}]}
        with patch.object(deepresearch_runner, "fallback_binary_label", return_value=True):
            result = evaluate_item(
                item,
                rubrics,
                UnparseableJudge(),
                batch_size=2,
                style="standard",
                model_name="fixture",
            )
        coverage = result["result"]["coverage_results"]
        self.assertEqual([row["covered"] for row in coverage], [True, True])
        self.assertTrue(all("uniformly random positive label" in row["justification"] for row in coverage))

        expected = [{"check_id": "r1"}, {"check_id": "r2"}]
        with patch.object(agenticcoding_runner, "fallback_binary_label", return_value=True):
            parsed = parse_checks("not valid JSON", expected, fallback_prefix="case-1")
        self.assertEqual([item["result"] for item in parsed], ["success", "success"])
        self.assertTrue(all("uniformly random success label" in item["reasoning"] for item in parsed))

    def test_agenticcoding_missing_check_can_be_negative_fallback(self):
        expected = [{"check_id": "r1"}, {"check_id": "r2"}]
        with patch.object(agenticcoding_runner, "fallback_binary_label", return_value=False):
            parsed = parse_checks('[{"check_id": "r1", "result": "success"}]', expected)
        self.assertEqual([item["result"] for item in parsed], ["success", "fail"])
        self.assertEqual(parsed[1]["check_id"], "r2")


if __name__ == "__main__":
    unittest.main()
