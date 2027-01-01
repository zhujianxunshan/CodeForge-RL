"""Cross-check anonymous contest records without importing a training backend."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "recipes/codeforge-coder-3b"
with patch.object(sys, "path", [str(ROOT), *sys.path]), patch.dict(sys.modules):
    import verify_scale as scale


class ScaleReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = ROOT / "results/reference7b"
        cls.records = scale.read(cls.folder / "external-counts.json")
        cls.report = scale.summarize(cls.records, draws=32)

    def test_questions_grouped_by_contest_and_seed(self):
        report = self.report
        self.assertEqual(report["catalog"]["tasks"], 416)
        self.assertEqual(report["contests"], 285)
        self.assertEqual(report["catalog"]["fixed_n"], 367)
        self.assertEqual(report["runs"]["q7"]["final"], 24)
        self.assertEqual(report["runs"]["released"]["final"], 23)
        diff = report["contrasts"]["released-q7"]["final"]
        self.assertEqual([diff["left_only"], diff["right_only"]], [12, 13])
        self.assertAlmostEqual(diff["delta_pp"], -100 / 416)
        pooled = report["contrasts"]["solver-q7"]["final"]["delta_pp"]
        self.assertAlmostEqual(pooled, 100 * (59 - 3 * 24) / (3 * 416))
        stored = scale.read(self.folder / "external-summary.json")
        self.assertEqual(report["runs"], stored["runs"])

    def test_corrupted_paired_counts_rejected(self):
        for change in ("transitions", "fixed", "count", "system", "total", "contest"):
            data = copy.deepcopy(self.records)
            header, rows, changes = data["contests"][0]
            if change == "transitions":
                changes[0][0] = header[0] + 1
            if change == "fixed":
                rows[2][scale.FIELDS.index("fixed")] = header[1] + 1
            if change == "count":
                rows[2][0] = True
            if change == "system":
                data["models"].reverse()
            if change == "total":
                header[0] += 1
            if change == "contest":
                data["contests"].pop()
            with self.subTest(change=change), self.assertRaises(ValueError):
                scale.summarize(data, draws=4)

    def test_costs_and_repeat_must_match_initial_sample(self):
        report = self.report
        costs = scale.read(self.folder / "external-generation.json")
        scale.check_cost(costs, report, report["runs"], True)
        costs["q7"]["first"]["tokens"] = 416 * 768 + 1
        with self.assertRaises(ValueError):
            scale.check_cost(costs, report, report["runs"], True)
        repeat = scale.read(self.folder / "external-stability.json")
        result = scale.recheck(report, repeat, {"q7": "ref7ext"})
        self.assertEqual(result["passes_confirmed"], 41)
        self.assertEqual(result["timeouts_passing"], 1)
        repeat["sensitivity"]["ref7ext-own"]["first_original"] += 1
        with self.assertRaises(ValueError):
            scale.recheck(report, repeat, {"q7": "ref7ext"})


if __name__ == "__main__":
    unittest.main()
