"""Exercise both matched-comparison CLIs on a schema-only model directory."""

import argparse
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codeforge.io import dump

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def module(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


independent = module("independent_runs")
with patch.dict(sys.modules, independent_runs=independent):
    sft = module("matched_sft")
    pairs = module("paired_preferences")


class IndependentFits(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model = self.root / "base"
        self.model.mkdir()
        (self.model / "model.safetensors").write_bytes(b"not loaded")
        self.parent = self.root / "sft"
        self.parent.mkdir()
        (self.parent / "adapter_model.safetensors").write_bytes(b"not loaded")
        dump(self.parent / "adapter_config.json", {})
        self.out = self.root / "new fits"
        self.data = self.root / "examples.jsonl"
        answer = dict(id="a", split="train", problem="Print 1", target="print(1)")
        negative = "print(0)"
        dump(
            self.data,
            [dict(answer, kind="repair", code=negative, feedback="wrong", rejected=negative)],
            lines=True,
        )

    def args(self, *flags):
        parser = argparse.ArgumentParser()
        independent.training_arguments(parser, 8)
        opts = parser.parse_args(flags)
        return argparse.Namespace(
            **vars(opts),
            model=self.model,
            data=self.data,
            adapter=self.parent,
            tasks=None,
            mixed_data=None,
            public_data=None,
            anchor_study=False,
            out=self.out,
        )

    def test_matched_plans_propagate_device_batch_and_recovery_options(self):
        opts = self.args(
            "--profile",
            "fenced",
            "--devices",
            "2",
            "--checkpoint-every",
            "4",
            "--micro-batch-tokens",
            "256",
            "--seeds",
            "17",
            "29",
            "--dry-run",
        )
        for recipe in (sft, pairs):
            configs = dict(recipe.plans(opts))
            self.assertEqual(len(configs), 6)
            for config in configs.values():
                stage = config["stages"][0]
                self.assertEqual(config["profile"], "fenced")
                self.assertEqual(stage["devices"], 2)
                self.assertEqual(stage["batch"], 8)
                self.assertEqual(stage["checkpoint_every"], 4)
                self.assertEqual(stage["micro_batch_tokens"], 256)
            report = independent.train_many(opts, configs, recipe.check_training)
            self.assertEqual(report, dict(training_runs=list(configs), training_tasks=1))
            self.assertFalse(self.out.exists())

    def test_guard_study_keeps_the_same_pair_and_includes_rpo(self):
        opts = self.args("--seeds", "17", "--dry-run")
        opts.guard_study = True
        configs = dict(pairs.plans(opts))
        self.assertEqual(set(configs), {"edits17", "shifted17", "all17", "rpo17"})
        reference = configs["rpo17"]["stages"][0]
        self.assertEqual(reference["preference_loss"], "rpo")
        self.assertNotIn("rpo_token_guard", reference)
        for mode in ("edits", "shifted", "all"):
            self.assertEqual(
                configs[mode + "17"]["stages"][0], dict(reference, rpo_token_guard=mode)
            )
        independent.train_many(opts, configs, pairs.check_training)
        opts.chosen_study = True
        with self.assertRaisesRegex(ValueError, "separate run"):
            dict(pairs.plans(opts))

    def test_chosen_study_compares_one_pool_and_three_losses(self):
        opts = self.args("--seeds", "17", "--dry-run")
        opts.chosen_study = True
        opts.deterministic = True
        configs = dict(pairs.plans(opts))
        self.assertEqual(set(configs), {"dpo17", "rpo17", "dpop17"})
        chosen = configs["dpop17"]["stages"][0]
        self.assertEqual(chosen["dpop_lambda"], 5.0)
        self.assertTrue(all(c["stages"][0]["deterministic"] for c in configs.values()))
        self.assertEqual(chosen["preference_loss"], "dpop")
        independent.train_many(opts, configs, pairs.check_training)
        opts.mixed_data = opts.public_data = opts.data
        with self.assertRaisesRegex(ValueError, "single pair file"):
            dict(pairs.plans(opts))

    def test_fail_before_starting_the_first_model(self):
        opts = self.args("--dry-run")
        configs = dict(pairs.plans(opts))
        configs["simpo17"]["stages"][0]["devices"] = 9
        with self.assertRaisesRegex(ValueError, "simpo17.*devices"):
            independent.train_many(opts, configs, pairs.check_training)
        opts = self.args("--check-tokens")
        with self.assertRaisesRegex(ValueError, "requires --dry-run"):
            sft.run(opts)
        self.assertFalse(self.out.exists())

    def test_token_budgets_keep_every_arm_separate(self):
        opts = self.args("--dry-run", "--check-tokens")
        observed = []

        def preview(path, *, dry_run, until, check_tokens):
            self.assertTrue(dry_run and check_tokens)
            self.assertEqual(until, "train")
            stage = json.loads(path.read_text())["stages"][0]
            observed.append(stage["sft_context"])
            return dict(
                tasks={"train": 1},
                token_budgets={"sft": stage["sft_context"]},
                fingerprint=path.stem,
            )

        with patch.object(independent, "experiment", side_effect=preview):
            report = sft.run(opts)
        self.assertEqual(observed, ["repair", "problem", "balanced"])
        self.assertEqual(report["token_budgets"], {s + "17": {"sft": s} for s in observed})
        self.assertFalse(self.out.exists())
