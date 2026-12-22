"""Test trial accounting with the Python standard library."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_simplerenv_spatial as scoring


class TestScoring(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        for task in scoring.SREF + scoring.SRSN:
            for seed in scoring.SEEDS:
                episodes = [dict(episode_id=i, seed=seed+i, success=task in scoring.SREF)
                            for i in range(scoring.EPISODES)]
                report = dict(config=dict(subname=task, seed=seed, policy="test"),
                              tasks=[{"episodes": episodes}])
                file = self.root / f"{task}_{seed}_aggregate.json"
                file.write_text(json.dumps(report))
        self.file = next(self.root.glob("*_aggregate.json"))
        self.report = json.loads(self.file.read_text())

    def read(self, partial=False):
        self.file.write_text(json.dumps(self.report))
        return scoring.score(scoring.load([self.root]), partial)

    def test_macro_average(self):
        result = self.read()
        self.assertEqual([result[key] for key in ("SRef", "SRsn", "Avg")], [1, 0, 0.5])
        self.assertEqual(result["incomplete"], [])

    def test_missing(self):
        self.report["tasks"][0]["episodes"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.read()
        self.assertTrue(self.read(partial=True)["incomplete"])

    def test_duplicate(self):
        (self.root / "second_aggregate.json").write_text(json.dumps(self.report))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.read()

    def test_wrong_seed(self):
        self.report["tasks"][0]["episodes"][0]["seed"] = -1
        with self.assertRaisesRegex(ValueError, "episode seed"):
            self.read()

    def test_short_horizon(self):
        self.report["config"]["max_episode_steps"] = 2
        with self.assertRaisesRegex(ValueError, "episode horizon"):
            self.read(partial=True)

    def test_mixed_policy(self):
        self.report["config"]["policy"] = "another"
        with self.assertRaisesRegex(ValueError, "Different policies"):
            self.read()

    def test_failure_overrides_success(self):
        self.assertFalse(scoring.episode_success(dict(success=True, failure_reason="timeout")))

    def test_reject_bad_flag(self):
        with self.assertRaisesRegex(ValueError, "success flag"):
            scoring.episode_success(dict(success="false"))


if __name__ == "__main__":
    unittest.main()
