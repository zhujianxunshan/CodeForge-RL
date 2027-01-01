"""Verify the published training histories with standard Python."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "recipes" / "codeforge-coder-3b"
with patch.object(sys, "path", [str(ROOT), *sys.path]), patch.dict(sys.modules):
    import verify_engineering
    import verify_targets


class TargetRecords(unittest.TestCase):
    def test_identical_training_inputs_and_cli_parent(self):
        result = verify_engineering.training(ROOT)
        self.assertEqual(result["additional_fits"], 7)
        pairs = result["comparisons"]
        self.assertEqual(len(pairs), 8)
        self.assertEqual(pairs["default_a/default_b"]["first_loss_difference"], 2)
        self.assertFalse(pairs["default_a/default_b"]["identical_files"])
        for k in ("deterministic_a/deterministic_b", "deterministic_b/sft", "rpo_a/rpo_b"):
            self.assertTrue(pairs[k]["identical_files"])
            self.assertIsNone(pairs[k]["first_loss_difference"])

        read = verify_engineering.read

        def changed(path):
            record = read(path)
            if path.name == "strictcli-check.json":
                record["fits"]["rpo_b"]["parent"] = "0" * 64
            return record

        with (
            patch.object(verify_engineering, "read", side_effect=changed),
            self.assertRaisesRegex(ValueError, "deterministic CLI"),
        ):
            verify_engineering.training(ROOT)

    def test_repeatability_checks_distinguish_bytes_from_numerical_agreement(self):
        verify = verify_engineering.verify_pair
        left = {"loss": [1, 0.5], "weights": "a" * 64}
        right = {"loss": [1, 0.5], "weights": "b" * 64}
        pair = {
            "first_loss_difference": None,
            "max_abs_loss_change": 0,
            "unequal_elements": 0,
            "equal_files": False,
            "max_absolute": 0,
            "relative_l2": 0,
        }
        result = verify(left, right, pair, wrapper=True)
        self.assertIsNone(result["first_loss_difference"])
        self.assertFalse(result["identical_files"])
        right["loss"][-1] = 0.25
        with self.assertRaisesRegex(ValueError, "loss difference"):
            verify(left, right, pair, wrapper=True)
        pair.update(first_loss_difference=2, max_abs_loss_change=0.25)
        self.assertEqual(verify(left, right, pair, wrapper=True)["first_loss_difference"], 2)
        with self.assertRaisesRegex(ValueError, "evidence"):
            verify(left, right, dict(pair, equal_files=True), wrapper=True)

    def test_rebuild_supplemental_totals(self):
        expected = {
            "fits": 18,
            "updates": 1548,
            "successful_seconds": 6082,
            "matched_tasks": 339,
            "matched_rows": 682,
        }
        self.assertEqual(verify_targets.verify(ROOT), expected)

    def test_training_history_rejects_missing_invalid_and_inconsistent_steps(self):
        check = verify_targets.history
        rows = [[1.0, 0.01, 3], [0.5, 0.01, 1]]
        meta = dict(steps=2, initial_loss=1.0, final_loss=0.5, micro_batches=4)
        check(rows, meta)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            check(rows[:-1], meta)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            check([rows[0], [float("nan"), 0.01, 1]], meta)
        with self.assertRaisesRegex(ValueError, "disagree"):
            check(rows, dict(meta, micro_batches=5))

    def test_wrong_target_source_parent_or_input_file(self):
        check = verify_targets
        folder = ROOT / "results/targets"
        audit = check.read(folder / "data-audit.json")
        parents = check.stage(folder / "sft", audit)
        child = folder / "rpo"
        counts = check.read(child / "training-counts.json")
        history = check.read(child / "history.json")
        for name in ("parent", "input_sha256", "weights", "token_digest"):
            variant = copy.deepcopy(counts)
            variant["p5rrepair29"][name] = (
                variant["p5rrepair29"]["parent"] if name == "weights" else "0" * 64
            )
            with (
                patch.object(check, "read", side_effect=[variant, history]),
                self.assertRaises(ValueError),
            ):
                check.stage(child, audit, parents=parents)
