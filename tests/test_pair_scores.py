"""Offline checks for pair likelihoods. Never execute example programs."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codeforge import pair_scores
from codeforge.cli import configure, dispatch
from codeforge.io import digest, dump


class PairScores(unittest.TestCase):
    def test_equal_task_weight_and_hidden_regression(self):
        before = [[2, 4, -2.0, -4.0]] * 3
        # The first two pairs improve the margin despite LOWER chosen probability.
        now = [[2, 4, -4.0, -12.0]] * 2 + [[2, 4, -1.0, -1.0]]
        result = pair_scores.summarize(["a", "a", "b"], now, before)
        self.assertEqual((result["pairs"], result["tasks"]), (3, 2))
        self.assertEqual((result["chosen_tokens"], result["rejected_tokens"]), (6, 12))
        pairs, tasks = (result["change"][key] for key in ("pair_mean", "task_mean"))
        self.assertAlmostEqual(pairs["chosen_per_token"], -0.5)
        self.assertAlmostEqual(tasks["chosen_per_token"], -0.25)
        self.assertAlmostEqual(tasks["margin_per_token"], 0.375)
        self.assertAlmostEqual(tasks["margin_up_chosen_down"], 0.5)
        self.assertAlmostEqual(pairs["margin_up_chosen_down"], 2 / 3)
        self.assertAlmostEqual(pairs["chosen_higher_sum"], -1 / 3)
        self.assertAlmostEqual(tasks["margin_sum"], 2.0)

    def test_reference_rejects_corruption_and_incompatible_protocols(self):
        settings = {"base": "fixed", "inputs": "fixture", "micro_batch_tokens": 100}
        sample = dict(
            settings=settings, adapter=None, fields=pair_scores.FIELDS, scores=[[3, 4, -2, -3]]
        )
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "scores.json"

            def make(data):
                data = dict(data, sha256=digest(data))
                file.write_text(json.dumps(data))
                return data

            self.assertEqual(make(sample), pair_scores.reference(file, settings, [[3, 4]]))
            with self.assertRaisesRegex(ValueError, "settings"):
                pair_scores.reference(file, dict(settings, inputs="changed"), [[3, 4]])
            with self.assertRaisesRegex(ValueError, "length"):
                pair_scores.reference(file, settings, [[4, 3]])
            file.write_text(file.read_text().replace("-2", "-6"))
            with self.assertRaisesRegex(ValueError, "checksum"):
                pair_scores.reference(file, settings, [[3, 4]])
            for vals in ([], [[3, 4, 1, 0]], [[3, 4, -1, float("nan")]], [[3, 4, False, -1]]):
                make(dict(sample, scores=vals))
                with self.subTest(scores=vals), self.assertRaises(ValueError):
                    pair_scores.reference(file, settings, [[3, 4]])

    def test_split_verification_before_loading_weights(self):
        pair = dict(
            id="private",
            problem="Output zero.",
            target="print(0)",
            rejected="print(1)",
            split="dev",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data.jsonl"
            dump(data, [pair], lines=True)
            parser = configure()
            flags = ["--model", tmp, "--data", str(data), "--out", str(root / "out")]
            with patch.object(pair_scores, "_measure", side_effect=AssertionError):
                for extra, reason in [
                    ([], "split=train"),
                    (["--split", "test"], "split=test"),
                    (["--micro-batch-tokens", "0"], "positive"),
                ]:
                    with self.assertRaisesRegex(ValueError, reason):
                        dispatch(parser.parse_args(["score-pairs", *flags, *extra]))
                with self.assertRaisesRegex(ValueError, "split=train"):
                    dispatch(parser.parse_args(["train", "--method", "dpo", *flags]))
                data.unlink()
                dump(
                    data,
                    [pair, dict(pair, id="another", problem="Other", split="train")],
                    lines=True,
                )
                with self.assertRaisesRegex(ValueError, "split=dev"):
                    dispatch(parser.parse_args(["score-pairs", "--split", "dev", *flags]))
                self.assertFalse((root / "out").exists())
