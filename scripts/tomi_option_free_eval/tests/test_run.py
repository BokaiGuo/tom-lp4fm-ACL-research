import sys
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import run


class EvaluationContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        archive = run.get_archive()
        cls.stories = run.parse_stories(archive)

    def test_official_split_and_strata(self):
        self.assertEqual(len(self.stories), 999)
        self.assertEqual(sum(row["discordant"] for row in self.stories), 404)
        self.assertTrue(all(len(row["inputs"]) == 2 for row in self.stories))
        self.assertEqual(sum(len(row["inputs"]) for row in self.stories), 1998)

    def test_mapper_requires_one_full_answer(self):
        names = {"initial": "red bottle", "current": "blue bathtub"}
        self.assertEqual(run.map_answer("RED_BOTTLE\n", names), "initial")
        self.assertEqual(run.map_answer("I choose the blue bathtub.", names), "current")
        self.assertEqual(run.map_answer("Aiden will look in the blue bathtub", names), "current")
        self.assertIsNone(run.map_answer("red", names))
        self.assertIsNone(run.map_answer("red bottle or blue bathtub", names))
        self.assertIsNone(run.map_answer("No answer.", names))

    def test_paired_bootstrap_keeps_unknowns_visible(self):
        stories = [
            dict(discordant=True),
            dict(discordant=True),
            dict(discordant=False),
            dict(discordant=False),
        ]
        records = {
            "qwen": [
                dict(text="red bottle", budget_exhausted=False),
                dict(text="blue bathtub", budget_exhausted=False),
                dict(text="blue bathtub", budget_exhausted=False),
                dict(text="blue bathtub", budget_exhausted=False),
                dict(text="blue bathtub", budget_exhausted=False),
                dict(text="blue bathtub", budget_exhausted=False),
                dict(text="blue bathtub", budget_exhausted=False),
                dict(text="blue bathtub", budget_exhausted=False),
            ],
            "olmo": [
                dict(text="blue bathtub", budget_exhausted=False),
                dict(text="red bottle", budget_exhausted=False),
                dict(text="blue bathtub", budget_exhausted=False),
                dict(text="blue bathtub", budget_exhausted=False),
                dict(text="blue bathtub", budget_exhausted=False),
                dict(text="blue bathtub", budget_exhausted=False),
                dict(text="blue bathtub", budget_exhausted=False),
                dict(text="blue bathtub", budget_exhausted=False),
            ],
        }
        fixtures = [
            dict(discordant=True, names={"initial": "red bottle", "current": "blue bathtub"}),
            dict(discordant=True, names={"initial": "red bottle", "current": "blue bathtub"}),
            dict(discordant=False, names={"initial": "red bottle", "current": "blue bathtub"}),
            dict(discordant=False, names={"initial": "red bottle", "current": "blue bathtub"}),
        ]
        result = run.analyze(fixtures, records, {})["strata"]["discordant"]
        self.assertEqual(result["models"]["qwen"]["both_people_correct"], 1)
        self.assertEqual(result["models"]["qwen"]["coverage"], 1.0)
        self.assertIn("qwen_minus_olmo", result["comparisons"])
        self.assertIn("qwen_minus_always_current", result["comparisons"])

    def test_preflight_records_requested_generation_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, str(HERE / "run.py"), "--preflight-only",
                 "--max-new-tokens", "32", "--output", folder],
                check=True, capture_output=True, text=True,
            )
        self.assertEqual(json.loads(result.stdout)["max_new_tokens"], 32)


if __name__ == "__main__":
    unittest.main()
