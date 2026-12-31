"""The matched control changes the target program without changing its prompt."""

import argparse
import copy
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codeforge.io import case_digest, dump

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "match_solution_sources.py"
spec = importlib.util.spec_from_file_location("match_solution_sources", EXAMPLE)
sources = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sources)


def _example(name):
    entry = importlib.util.spec_from_file_location(name, EXAMPLE.parent / (name + ".py"))
    module = importlib.util.module_from_spec(entry)
    entry.loader.exec_module(module)
    return module


helpers = _example("independent_runs")
with patch.dict(sys.modules, independent_runs=helpers):
    train = _example("train_solution_sources")


def judged(identity, number, code, success=True):
    return {
        **identity,
        "trial": number,
        "first": dict(
            status="pass" if success else "wrong_answer",
            code=code,
            public_ok=success,
            feedback="" if success else "wrong value",
        ),
        "repair": None,
    }


class SolutionSources(unittest.TestCase):
    def setUp(self):
        task = dict(
            id="one",
            problem="Read n and print twice its value",
            split="train",
            public=[{"input": "1", "output": "2"}],
            hidden=[{"input": "2", "output": "4"}],
        )
        key = {k: task[k] for k in ("id", "problem", "split")}
        self.key = dict(key, cases_sha256=case_digest(task))
        self.tasks = [task]
        x = "print(int(input()) * 2)"
        y = "print(2 * int(input()))"
        bad = "print(int(input()) * 3)"
        other = "print(int(input()) + 1)"
        self.review = [
            judged(self.key, i, code, i < 2) for i, code in enumerate([x, y, bad, other])
        ]
        self.repairs = [
            dict(self.key, kind="repair", target=x, code=c, feedback="wrong value")
            for c in [bad, other]
        ]
        self.pairs = [dict(self.key, kind="first", target=y, rejected=bad)]
        self.fresh = "print(int(input()) << 1)"
        self.attempts = [judged(self.key, 0, self.fresh)]

    def run_match(self, *args):
        return sources.match(
            self.tasks, self.repairs, self.pairs, self.review, [self.attempts], *args
        )

    def test_row_order_same_prompts_and_no_changes_to_original_input(self):
        before = copy.deepcopy(self.repairs)
        self.attempts.append(judged(self.key, 1, "print(int(input()) // 1 * 2)"))
        pools, audit = self.run_match()
        self.assertEqual(self.repairs, before)
        self.assertEqual(pools["repair"], before)
        for k in pools:
            self.assertEqual(len(pools[k]), 2)
            self.assertEqual(pools[k][1], before[1])
        self.assertEqual(
            pools["relabel"][0], dict(self.key, kind="first", target=before[0]["target"])
        )
        self.assertEqual(pools["fresh"][0], dict(self.key, kind="first", target=self.fresh))
        self.assertEqual(audit["matched_rows"], 1)
        self.assertEqual(audit["matched_tasks"], 1)
        self.assertEqual(audit["eligible_solutions"], 2)
        self.attempts.reverse()
        self.assertEqual(self.run_match(), (pools, audit))

    def test_reproduce_stages_and_detect_input_changes_before_training(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        model = root / "plain"
        model.mkdir()
        (model / "model.safetensors").write_bytes(b"schema only")
        pools, audit = self.run_match()
        for label, rows in pools.items():
            dump(root / (label + ".jsonl"), rows, lines=True)
        dump(root / "audit.json", audit)
        pref = root / "pairs.jsonl"
        dump(pref, self.pairs, lines=True)
        args = argparse.Namespace(
            data=root,
            model=model,
            pairs=pref,
            seeds=[17, 29],
            out=root / "fits",
            profile="plain",
            device="cpu",
            tasks=None,
            batch=2,
            pair_batch=1,
            micro_batch_tokens=512,
            checkpoint_every=2,
            devices=1,
            resume=False,
            dry_run=True,
            check_tokens=False,
        )
        configs = dict(train.plans(args))
        self.assertEqual(len(configs), 6)
        for name, cfg in configs.items():
            a, b = cfg["stages"]
            self.assertEqual([a["method"], b["preference_loss"]], ["sft", "rpo"])
            self.assertEqual(b["data"], str(pref.resolve()))
            self.assertTrue(name.endswith(str(a["seed"])))
            self.assertEqual(a["seed"], b["seed"])
            self.assertEqual([a["checkpoint_every"], b["micro_batch_tokens"]], [2, 512])
        plan = helpers.train_many(args, configs, train.check_training)
        self.assertFalse(args.out.exists())
        self.assertEqual(len(plan["training_runs"]), 6)
        fresh = root / "fresh.jsonl"
        original = fresh.read_bytes()
        fresh.write_bytes((root / "relabel.jsonl").read_bytes())
        with self.assertRaisesRegex(ValueError, "fresh inputs"):
            dict(train.plans(args))
        fresh.write_bytes(original)
        pref.write_text(pref.read_text().replace("* 2", "* 3").replace("2 *", "3 *"))
        with self.assertRaisesRegex(ValueError, "reserved"):
            dict(train.plans(args))

    def test_filter_overlaps_by_syntax_in_both_stages(self):
        self.attempts.extend(
            [
                judged(self.key, 1, "print (int(input())*2) # same"),
                judged(self.key, 2, "print(2*int(input()))"),
                judged(self.key, 3, "print(int(input())*3)"),
                judged(self.key, 4, "print (int(input())+1)"),
            ]
        )
        pools, audit = self.run_match()
        self.assertEqual(audit["excluded_overlap"], 4)
        self.assertEqual(pools["fresh"][0]["target"], self.fresh)

    def test_block_disagreement_and_unparsable_program(self):
        self.attempts.extend(
            [
                judged(self.key, 1, self.fresh + " # same", False),
                judged(self.key, 2, "print("),
            ]
        )
        with self.assertRaisesRegex(ValueError, "No non-overlapping"):
            self.run_match()
        self.attempts.append(judged(self.key, 3, "print(int(input()) // 1 * 2)"))
        _, audit = self.run_match()
        self.assertEqual(audit["conflicts_after_overlap"], 1)
        self.assertEqual(audit["eligible_solutions"], 1)

    def test_no_hidden_feedback_or_unverified_targets(self):
        self.review[2]["first"].update(public_ok=True, feedback="")
        with self.assertRaisesRegex(ValueError, "refresh public"):
            self.run_match()
        self.review.pop(0)
        with self.assertRaisesRegex(ValueError, "Missing program"):
            self.run_match()

    def test_reject_test_data_stale_cases_and_retry_answers(self):
        for changes in [
            {"split": "test"},
            {"cases_sha256": "a" * 64},
            {"problem": "unrelated"},
            {"first": self.review[2]["first"], "repair": self.review[1]["first"]},
        ]:
            self.attempts = [dict(judged(self.key, 0, self.fresh), **changes)]
            with self.assertRaises(ValueError):
                self.run_match()

    def test_strict_length_ratio_no_silent_fallback(self):
        self.attempts = [judged(self.key, 0, "print(int(input()) // 1 * 2)")]
        with self.assertRaisesRegex(ValueError, "No non-overlapping"):
            self.run_match(1)
        for ratio in (True, 0.99, float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "ratio"):
                self.run_match(ratio)
