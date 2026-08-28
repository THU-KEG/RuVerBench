import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "strategies"))
sys.path.insert(0, str(ROOT / "code" / "main_leaderboard"))

from aggregate_voting_outputs import aggregate_deepresearch, majority_ac, majority_bool
from compute_main_leaderboard import score_agenticcoding_file, score_deepresearch_file


class StrategyToolTests(unittest.TestCase):
    def test_majority_supports_any_odd_vote_count(self):
        self.assertTrue(majority_bool([True]))
        self.assertFalse(majority_bool([True, False, False]))
        self.assertTrue(majority_bool([True, True, True, False, False]))
        self.assertEqual(majority_ac(["success", "fail", "success"]), "success")

    def test_voting_rejects_incomplete_prediction_files(self):
        gold = [{
            "id": "q1",
            "result": {"coverage_results": [{"point": "p1", "covered": True}]},
        }]
        complete = [{
            "id": "q1",
            "result": {"coverage_results": [{"point": "p1", "covered": True}]},
        }]
        incomplete = [{"id": "q1", "result": {"coverage_results": []}}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / name for name in ("gold.json", "complete.json", "incomplete.json")]
            for path, payload in zip(paths, (gold, complete, incomplete)):
                path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Incomplete DeepResearch voter predictions"):
                aggregate_deepresearch(paths[0], paths[1:], root / "output.json", ["a", "b"])

    def test_deepresearch_voting_keeps_zero_rubric_questions(self):
        gold = [
            {"id": "q1", "result": {"coverage_results": [{"point": "p1", "covered": True}]}},
            {"id": "q2", "result": {"coverage_results": []}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gold_path = root / "gold.json"
            output_path = root / "output.json"
            gold_path.write_text(json.dumps(gold), encoding="utf-8")
            aggregate_deepresearch(gold_path, [gold_path], output_path, ["voter1"])
            output = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual([row["id"] for row in output], ["q1", "q2"])
            self.assertEqual(output[1]["result"]["coverage_results"], [])

    def test_prediction_examples_are_scoreable(self):
        deepresearch = score_deepresearch_file(
            ROOT / "data" / "predictions" / "examples" / "deepresearch" / "prediction_example.json"
        )
        agenticcoding = score_agenticcoding_file(
            ROOT / "data" / "predictions" / "examples" / "agenticcoding" / "prediction_example.json"
        )
        self.assertEqual(deepresearch["total"], 1615)
        self.assertEqual(agenticcoding["total"], 843)
        self.assertGreater(deepresearch["coverage"], 0)
        self.assertGreater(agenticcoding["coverage"], 0)


if __name__ == "__main__":
    unittest.main()
