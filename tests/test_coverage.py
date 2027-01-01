"""Coverage studies preserve the training budget and pin the broad SFT parent."""

import argparse
import copy
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codeforge.io import case_digest, dump
from codeforge.protocol import file_hash


def example(name):
    path = Path(__file__).resolve().parents[1] / "examples" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


runner = example("independent_runs")
with patch.dict(
    sys.modules, independent_runs=runner, match_solution_sources=example("match_solution_sources")
):
    builder = example("balance_task_coverage")
    fit = example("train_task_coverage")


def task(uid, val):
    return dict(
        id=uid,
        split="train",
        problem=f"Output {val} plus the input number",
        public=[dict(input="1", output=str(val + 1))],
        hidden=[dict(input="2", output=str(val + 2))],
    )


def identity(task):
    return dict(
        id=task["id"], problem=task["problem"], split=task["split"], cases_sha256=case_digest(task)
    )


def judged(task, trial, code, status):
    return dict(
        identity(task),
        trial=trial,
        repair=None,
        first=dict(
            code=code,
            status=status,
            public_ok=status == "pass",
            feedback="" if status == "pass" else "wrong",
        ),
    )


class Budget(unittest.TestCase):
    def setUp(self):
        self.tasks = [task(uid, i) for i, uid in enumerate(("a/0", "b/1", "a/2", "a/3", "b/4"))]
        self.refs = []
        self.attempts = []
        self.pairs = []
        self.repair = []
        self.review = []
        for val, t in enumerate(self.tasks):
            solution = f"print(int(input()) + {val})"
            wrongs = [f"print(int(input()) - {val + i + 1})" for i in range(4)]
            ref = judged(t, 0, solution, "pass")
            self.refs.append(ref)
            self.attempts.extend(
                [judged(t, 3, wrongs[3], "wrong_answer"), judged(t, 2, wrongs[2], "wrong_answer")]
            )
            if val > 1:
                continue
            self.review.append(copy.deepcopy(ref))
            self.repair.append(
                dict(identity(t), kind="repair", target=solution, code=wrongs[0], feedback="wrong")
            )
            for i, code in enumerate(wrongs[:3]):
                self.review.append(judged(t, i + 1, code, "wrong_answer"))
                self.pairs.append(dict(identity(t), kind="first", target=solution, rejected=code))

    def prepare(self, others=(), **kw):
        return builder.balance(
            self.tasks,
            self.repair,
            self.pairs,
            self.review,
            self.refs,
            self.attempts,
            others,
            **dict({"batch": 1, "budget": 5, "by_source": True}, **kw),
        )

    def test_equal_budget_source_and_distinct_problem_coverage(self):
        before = copy.deepcopy(self.pairs)
        files, audit = self.prepare()
        self.assertEqual(before, self.pairs)
        self.assertEqual(audit["pair_replacements"], 3)
        self.assertEqual(audit["sources"], audit["repeated_sources"])
        self.assertEqual(
            [audit["outputs"][k]["tasks"] for k in ("narrow", "broad", "original", "spread")],
            [2, 5, 2, 5],
        )
        self.assertEqual(files["narrow"][:4], files["broad"][:4])
        chosen = {r["id"]: r["target"] for r in files["broad"]}
        first_wrong = {r["id"]: r["first"]["code"] for r in self.attempts if r["trial"] == 2}
        for item in files["spread"]:
            if item not in before:
                self.assertEqual(item["target"], chosen[item["id"]])
                self.assertEqual(item["rejected"], first_wrong[item["id"]])
        self.attempts.reverse()
        self.refs.reverse()
        self.assertEqual(self.prepare(), (files, audit))

    def test_conflicts_timeouts_exhaustion_and_batch_rounding(self):
        conflict = judged(self.tasks[4], 0, self.refs[4]["first"]["code"] + "  \n", "timeout")
        _, a = self.prepare([[conflict]])
        self.assertEqual(a["excluded"], {"conflicting": 1})
        self.assertEqual(a["new_tasks"], 2)
        _, a = self.prepare(batch=3)
        self.assertEqual(a["outputs"]["broad"]["rows"], 6)
        self.pairs = self.pairs[::3]
        files, a = self.prepare()
        self.assertNotIn("spread", files)
        self.assertEqual(a["matched_negative_tasks"], 3)
        for x in self.attempts:
            x["first"]["status"] = "timeout"
        self.assertEqual(self.prepare()[1]["matched_negative_tasks"], 0)

    def test_invalid_labels_and_insufficient_coverage(self):
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            self.prepare(min_new=4)
        self.refs[0]["cases_sha256"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.prepare()
        self.refs[0]["cases_sha256"] = case_digest(self.tasks[0])
        self.repair[0]["feedback"] = "includes a hidden answer"
        with self.assertRaisesRegex(ValueError, "feedback"):
            self.prepare()

    def test_separate_parents_and_dry_run_problem_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, info = self.prepare()
            for name, rows in data.items():
                dump(root / (name + ".jsonl"), rows, lines=True)
            dump(root / "audit.json", info)
            model = root / "base"
            model.mkdir()
            (model / "model.safetensors").write_bytes(b"schema only")
            opts = argparse.Namespace(
                profile="plain",
                device="cpu",
                data=root,
                parents=None,
                out=root / "run",
                model=model,
                seeds=[17],
                tasks=None,
                batch=1,
                devices=1,
                checkpoint_every=None,
                micro_batch_tokens=None,
                deterministic=True,
                check_tokens=False,
                resume=False,
                dry_run=True,
            )
            plans = dict(fit.plans(opts))
            dry = runner.train_many(opts, plans, fit.check_training)
            self.assertEqual(dry["training_tasks_by_run"], {"narrow17": 2, "broad17": 5})
            self.assertFalse(opts.out.exists())
            opts.parents = root / "sft"
            for arm in ("narrow", "broad"):
                parent = fit.parent_dir(opts.parents, arm, 17)
                parent.mkdir(parents=True)
                w = parent / "adapter_model.safetensors"
                w.write_bytes(arm.encode())
                dump(parent / "adapter_config.json", {})
                dump(
                    parent / "training.json",
                    dict(
                        method="sft",
                        options=dict(seed=17),
                        normalized_rows_sha256=info["outputs"][arm]["sha256"],
                        adapter_sha256=file_hash(w),
                    ),
                )
            configs = dict(fit.plans(opts))
            control = configs["broad17"]
            self.assertEqual(control["starting_adapter"], configs["spread17"]["starting_adapter"])
            self.assertNotEqual(
                control["starting_adapter"], configs["narrow17"]["starting_adapter"]
            )
            self.assertEqual(control["stages"][0]["data"], configs["narrow17"]["stages"][0]["data"])
            self.assertNotEqual(
                control["stages"][0]["data"], configs["spread17"]["stages"][0]["data"]
            )
            self.assertEqual(
                runner.train_many(opts, configs, fit.check_training)["training_tasks_by_run"][
                    "spread17"
                ],
                5,
            )
            w.write_bytes(b"wrong weights")
            with self.assertRaisesRegex(ValueError, "parent"):
                dict(fit.plans(opts))
            (root / "narrow.jsonl").write_bytes((root / "broad.jsonl").read_bytes())
            with self.assertRaisesRegex(ValueError, "Changed narrow"):
                dict(fit.plans(opts))
