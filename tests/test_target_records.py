"""Verify the published training histories with standard Python."""

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "recipes" / "codeforge-coder-3b"
with patch.object(sys, "path", [str(ROOT), *sys.path]), patch.dict(sys.modules):
    import verify_targets


class TargetRecords(unittest.TestCase):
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
