"""Offline regression tests for the 3B profile and recipe boundaries."""

import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codeforge import coder
from codeforge.cli import configure
from codeforge.io import case_digest, digest, dump, read_jsonl
from codeforge.pipeline import collect
from codeforge.training import defaults


def recipe(name):
    folder = Path(__file__).resolve().parents[1] / "recipes" / "codeforge-coder-3b"
    spec = importlib.util.spec_from_file_location("recipe_" + name, folder / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


replay = recipe("replay")
compare = recipe("compare")
with patch.dict("sys.modules", compare=compare):
    summarize = recipe("summarize")
predict = recipe("predict")
prepare = recipe("prepare")
curate = recipe("curate")
review = recipe("review")


TASK = {
    "id": "cf/111/A",
    "problem": "Print the answer.",
    "split": "test",
    "public": [{"input": "3", "output": "4"}],
    "hidden": [{"input": "secret", "output": "private"}],
}
BASE = {"id": "a", "problem": "Print two.", "split": "train", "verified": True}
REPAIR = dict(
    BASE, code="print(3)", feedback="expected 2", target="print(2)", origin="student-self"
)
PASS = {"code": "print(4)", "status": "pass", "feedback": "", "public_ok": True}
BAD = {"code": "print(3)", "status": "wrong_answer", "feedback": "expected 4", "public_ok": False}
HIDDEN = dict(BAD, feedback="", public_ok=True)
INVALID = dict(BAD, code="", feedback="", status="invalid")


def attempt(t, n, first, repair=None):
    return dict(
        {k: t[k] for k in ("id", "split", "problem")},
        trial=n,
        first=first,
        repair=repair,
        cases_sha256=case_digest(t),
    )


class Tok:
    def apply_chat_template(self, chat, *, tokenize, add_generation_prompt):
        return "user " + chat[0]["content"] + " assistant "

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i not in coder.END_IDS)


class PromptTests(unittest.TestCase):
    def test_format_and_budget(self):
        self.assertTrue(coder.template(Tok(), dict(TASK, kind="first")).endswith(coder.OPENING))
        self.assertIn("Failed submission", coder.message(REPAIR))
        self.assertNotIn("print(3)", coder.message(dict(REPAIR, kind="rewrite")))
        for text, reason in (
            ("print(4)", "length"),
            ("print(4)\n```", "fence"),
            ("```", "invalid"),
        ):
            value, stop = coder.decode(Tok(), list(map(ord, text)))
            self.assertEqual(stop, reason)
            self.assertEqual(value, "print(4)" if reason == "fence" else "")
        self.assertEqual(coder.decode(Tok(), [65, coder.END_IDS[0], 66]), ("A", "eos"))
        with self.assertRaises(ValueError):
            coder.message({"kind": "other"})

    def test_generation_profile_uses_research_templates(self):
        calls = []

        def gen(message, seed):
            calls.append(message)
            return "print(4)"

        collect(TASK, {"trial": 0}, generate=gen, profile="coder-3b")
        collect(TASK, attempt(TASK, 0, BAD), generate=gen, profile="coder-3b")
        self.assertEqual(calls[0], coder.message(dict(TASK, kind="first")))
        self.assertEqual(calls[1], coder.message(dict(TASK, **BAD)))
        self.assertNotIn("secret", str(calls))

    def test_defaults(self):
        for method, batch, seed, lr in (
            ("sft", 32, 17, 1e-4),
            ("grpo", 6, 17, 5e-6),
            ("dpo", 16, 43, 4e-5),
        ):
            args = configure().parse_args(
                [
                    "train",
                    "--profile",
                    "coder-3b",
                    "--method",
                    method,
                    "--model",
                    "base",
                    "--data",
                    "data",
                    "--out",
                    "out",
                ]
            )
            defaults(args)
            self.assertEqual(
                (args.batch, args.seed, args.lr, args.max_length), (batch, seed, lr, 3650)
            )


class RecipeTests(unittest.TestCase):
    def test_published_counts_without_install(self):
        folder = Path(compare.__file__).parent / "results"
        env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
        proc = subprocess.run(
            [
                sys.executable,
                "-S",
                str(folder.parent / "summarize.py"),
                str(folder / "contest-counts.json"),
                "--json",
            ],
            cwd=folder,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        result = json.loads(proc.stdout)
        expected = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        intervals = json.loads((folder / "paired.json").read_text(encoding="utf-8"))
        for k in ("tasks", "contests", "fixed_tasks", "fixed_contests", "draws", "seed"):
            self.assertEqual(result["paired"][k], intervals[k])
        for key, bounds in intervals["ci95_pp"].items():
            self.assertAlmostEqual(
                result["paired"]["delta_pp"][key], intervals["delta_pp"][key], places=8
            )
            for a, b in zip(result["paired"]["ci95_pp"][key], bounds):
                self.assertAlmostEqual(a, b, places=8)
        for name in ("base", "adapter"):
            for field, source in (
                ("first", "first_passes"),
                ("final", "final_passes"),
                ("covered", "first_covered_tasks"),
                ("eligible", "visible_failures"),
                ("fixed", "repair_passes"),
                ("copies", "copies"),
            ):
                self.assertEqual(result[name][field], expected[name][source])
            self.assertEqual(result[name]["timeouts"], expected[name]["first_statuses"]["timeout"])
        frozen = expected["adapter_on_base"]
        self.assertEqual(result["fixed"]["adapter_successes"], frozen["repair_passes"])
        self.assertAlmostEqual(result["fixed"]["adapter_macro"], frozen["repair_task_macro"])
        self.assertEqual(result["fixed"]["adapter_copies"], frozen["copies"])

    def test_public_counts_reconstruct_primary_results(self):
        counts = dict(first=0, greedy=0, attempts=2, eligible=2, fixed=0, timeouts=0, copies=1)
        row = dict(
            base=counts,
            adapter=dict(counts, first=1, eligible=1, fixed=1),
            adapter_fixed=1,
            adapter_fixed_copies=0,
        )
        result = summarize.aggregate([[row], [row]], 100)
        self.assertEqual(result["adapter"]["final"], 4)
        self.assertEqual(result["adapter"]["final_covered"], 2)
        self.assertEqual(result["paired"]["delta_pp"]["final_coverage"], 100.0)
        self.assertEqual(result["fixed"]["adapter_macro"], 0.5)
        self.assertEqual(result["coverage"]["gained"], 2)
        self.assertIn("2/4 (50.00%)", summarize.display(result))
        for data in (
            [],
            [[]],
            [[{}]],
            [[dict(row, adapter_fixed=3)]],
            [[dict(row, adapter=dict(counts, greedy=1))]],
            [[dict(row, base=dict(counts, first=True))]],
        ):
            with self.assertRaises(ValueError):
                summarize.aggregate(data, 100)

    def test_raw_first_pool_and_verified_self_repairs(self):
        task = dict(TASK, split="train")
        checks = [
            attempt(task, i, x, y)
            for i, (x, y) in enumerate(((BAD, PASS), (PASS, None), (HIDDEN, None)))
        ]
        raw = [
            dict(id=r["id"], trial=r["trial"], first=r["first"]["code"], tokens_out=5, stop="fence")
            for r in checks
        ]
        data, _ = review.pools(raw, checks, copy.deepcopy(checks), self_repairs=True)
        self.assertEqual([len(data[k]) for k in ("first", "states", "self")], [3, 1, 1])
        self.assertEqual(data["states"][0]["cases_sha256"], case_digest(task))
        self.assertNotIn("hidden", str(data))
        self.assertEqual(curate.repairs(data["self"], (1, 0, 0))[0]["target"], PASS["code"])
        self.assertEqual(curate.preferences(data["first"], 1)[0]["target"], PASS["code"])
        alt = copy.deepcopy(checks)
        alt[0]["first"]["status"] = "timeout"
        data, excluded = review.pools(raw, checks, alt, self_repairs=True)
        self.assertEqual(excluded["unstable_first"], 1)
        self.assertFalse(data["states"])
        with self.assertRaises(ValueError):
            review.pools(raw, checks, checks[:-1])
        with self.assertRaises(ValueError):
            review.pools([dict(raw[0], first="other"), *raw[1:]], checks, checks)
        with self.assertRaises(ValueError):
            review.pools(raw, checks, [dict(r, split="test") for r in checks])

    def test_cases_follow_all_training_pools_and_proofs(self):
        task = dict(TASK, split="train")
        rows = [attempt(task, 0, BAD, PASS), attempt(task, 1, PASS)]
        raw = [
            dict(id=r["id"], trial=r["trial"], first=r["first"]["code"], tokens_out=5, stop="eos")
            for r in rows
        ]
        pools, _ = review.pools(raw, rows, copy.deepcopy(rows), self_repairs=True)
        evidence = []
        selected = {
            "sft": curate.repairs(pools["self"], (1, 0, 0)),
            "grpo": pools["states"],
            "dpo": curate.preferences(pools["first"], 1, evidence=evidence),
            "evidence": evidence,
        }
        for pool in selected.values():
            self.assertEqual(pool[0]["cases_sha256"], case_digest(task))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {key: root / key for key in (*selected, "tasks")}
            for key, data in dict(selected, tasks=[task]).items():
                dump(files[key], data, lines=True)
            audit = prepare.convert(files, root / "ok", strict_cases=True)
            for key in ("sft", "grpo", "dpo"):
                self.assertEqual(audit["case_provenance"][key]["catalog_matched"], 1)
                saved = read_jsonl(root / "ok" / (key + ".jsonl"))
                self.assertEqual(saved[0]["cases_sha256"], case_digest(task))
            for key in ("sft", "dpo", "evidence", "grpo", "tasks"):
                data = read_jsonl(files[key])[0]
                for change in ("changed", "missing"):
                    modified = data.copy()
                    if key == "tasks":
                        modified["casefold"] = True
                    elif change == "changed":
                        modified["cases_sha256"] = "0" * 64
                    else:
                        del modified["cases_sha256"]
                    files[key].write_text(json.dumps(modified))
                    with self.subTest(key=key, change=change), self.assertRaises(ValueError):
                        prepare.convert(files, root / "bad")
                    self.assertFalse((root / "bad").exists())
                files[key].write_text(json.dumps(data))

    def test_non_grpo_case_drift_and_incomplete_catalog(self):
        task = dict(TASK, split="train")
        different = dict(task, id="another", problem="A separate problem")
        repair = dict(
            REPAIR, id=task["id"], problem=task["problem"], cases_sha256=case_digest(task)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {key: root / key for key in ("tasks", "sft", "dpo", "grpo")}
            dump(files["tasks"], [different], lines=True)
            dump(files["sft"], [repair], lines=True)
            dump(files["dpo"], [dict(repair, rejected="print(0)")], lines=True)
            dump(
                files["grpo"],
                [dict(repair, id=different["id"], problem=different["problem"])],
                lines=True,
            )
            audit = prepare.convert(files, root / "ok")
            self.assertEqual(audit["case_provenance"]["sft"]["fingerprint_only"], 1)
            with self.assertRaisesRegex(ValueError, "strict-cases"):
                prepare.convert(files, root / "strict", strict_cases=True)
            files["tasks"].unlink()
            dump(files["tasks"], [different, dict(task, output_kib=128)], lines=True)
            with self.assertRaisesRegex(ValueError, "SFT"):
                prepare.convert(files, root / "bad")

    def test_resume_rejects_corrupted_or_duplicate_output(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "00.jsonl"
            row = {"id": "x", "trial": 0}
            dump(file, [row], lines=True)
            marker = file.with_suffix(".sha256")
            marker.write_text(predict.file_hash(file), encoding="ascii")
            predict.verify_trial(file, [row], 0)
            file.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                predict.verify_trial(file, [row], 0)
            marker.write_text(predict.file_hash(file), encoding="ascii")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                predict.verify_trial(file, [row], 0)

    def test_questions_and_failure_allowlist(self):
        first = [attempt(TASK, i, x) for i, x in enumerate((BAD, HIDDEN, INVALID, PASS))]
        inputs = replay.problems([TASK])
        self.assertEqual(set(inputs[0]), {"id", "problem", "split"})
        self.assertNotIn("secret", str(predict.requests([TASK], 0, False)))
        retries = replay.failures([TASK], first, 4)
        self.assertEqual(len(retries), 1)
        self.assertEqual(set(retries[0]), {"id", "problem", "split", "trial", "code", "feedback"})
        self.assertNotIn("private", str(retries))
        self.assertEqual(predict.requests(retries, 1, True), [])
        for rows in (
            first[:-1],
            first + [first[0]],
            [dict(first[0], cases_sha256="0" * 64), *first[1:]],
        ):
            with self.assertRaises(ValueError):
                replay.failures([TASK], rows, 4)

    def test_prediction_files_check_grid_and_input(self):
        inputs = replay.problems([TASK])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            meta = dict(stage="first", input_sha256=digest(inputs), trials=1, budget=768)
            dump(path / "run.json", meta)
            row = {
                "id": TASK["id"],
                "trial": 0,
                "tokens_out": 4,
                "stop": "fence",
                "first": "print(4)",
            }
            dump(path / "00.jsonl", [row], lines=True)
            self.assertEqual(replay.combine(path, inputs, "first"), [row])
            (path / "run.json").write_text(
                json.dumps(dict(meta, base_files_sha256="f" * 64)), encoding="ascii"
            )
            with self.assertRaisesRegex(ValueError, "checksum"):
                replay.combine(path, inputs, "first")
            marker = path / "00.sha256"
            marker.write_text(predict.file_hash(path / "00.jsonl"), encoding="ascii")
            self.assertEqual(replay.combine(path, inputs, "first"), [row])
            marker.write_text("0" * 64, encoding="ascii")
            with self.assertRaisesRegex(ValueError, "checksum"):
                replay.combine(path, inputs, "first")
            with self.assertRaises(ValueError):
                replay.combine(path, [dict(inputs[0], problem="other")], "first")
            for wrong in (
                [],
                [row, row],
                [dict(row, trial=1)],
                [dict(row, first="")],
                [dict(row, stop="length", first="")],
                [dict(row, tokens_out=769)],
            ):
                with self.assertRaises(ValueError):
                    replay.check_part(wrong, {TASK["id"]}, 0, "first", 768)

    def test_both_comparisons_and_contest_bootstrap(self):
        a, b, c = [], [], []
        for i, task_id in enumerate(("cf/111/A", "cf/111/B", "cf/222/B")):
            t = dict(TASK, id=task_id, problem=f"Task {i}")
            a.extend([attempt(t, 0, BAD, BAD), attempt(t, 1, HIDDEN)])
            b.extend([attempt(t, 0, PASS), attempt(t, 1, HIDDEN)])
            c.extend([attempt(t, 0, BAD, PASS), attempt(t, 1, HIDDEN)])
        counts, summary = compare.paired(a, b, c, 2)
        self.assertNotIn("cf/", json.dumps([counts, summary]))
        stats = compare.bootstrap(counts, 100)
        self.assertEqual((stats["tasks"], stats["contests"]), (3, 2))
        self.assertEqual(stats["ci95_pp"]["first_rate"], [50.0, 50.0])
        self.assertEqual(stats["delta_pp"]["fixed_repair_macro"], 100.0)
        self.assertEqual(stats["delta_pp"]["fixed_copy_macro"], -100.0)
        self.assertEqual(stats, compare.bootstrap(counts, 100))
        with self.assertRaisesRegex(ValueError, "identical"):
            compare.paired(a, b, [dict(c[0], first=dict(BAD, feedback="different")), *c[1:]], 2)
        with self.assertRaises(ValueError):
            compare.paired(a, b, c[:-1], 2)

    def test_curation_priorities_and_split(self):
        other = dict(REPAIR, origin="archived")
        first = curate.repairs([REPAIR, other], (1, 0, 0))
        self.assertEqual(first[0]["origin"], "student-self")
        with self.assertRaises(ValueError):
            curate.repairs([REPAIR, other], (1, 0, 1))
        with self.assertRaises(ValueError):
            curate.repairs([dict(REPAIR, split="dev")], (1, 0, 0))
        good = dict(
            BASE,
            kind="first",
            code="print(2)",
            status="pass",
            tokens_out=10,
            public_ok=True,
            checks=2,
        )
        wrong = dict(good, code="print(1)", public_ok=False, status="wrong_answer")
        hidden = dict(wrong, code="print(4)", public_ok=True, tokens_out=11, checks=1)
        pair = curate.preferences([good, wrong, hidden], 1)[0]
        self.assertEqual(pair["rejected"], hidden["code"])
        for bad in (
            dict(wrong, tokens_out=15),
            dict(wrong, checks=1),
            dict(wrong, code="print( 2 )"),
            dict(wrong, split="test"),
        ):
            with self.assertRaises(ValueError):
                curate.preferences([good, bad], 1)

    def test_curation_verdicts_survive_conversion(self):
        good = dict(
            BASE,
            kind="first",
            code="print(2)",
            status="pass",
            tokens_out=10,
            public_ok=True,
            checks=2,
        )
        wrong = dict(good, code="print(3)", status="wrong_answer", public_ok=False)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            paths = {k: folder / k for k in ("sft", "grpo", "dpo", "tasks", "evidence")}
            dump(paths["sft"], [REPAIR], lines=True)
            dump(paths["grpo"], [REPAIR], lines=True)
            dump(paths["tasks"], [dict(TASK, **BASE)], lines=True)
            pool = folder / "first"
            dump(pool, [good, wrong], lines=True)
            cmd = [
                curate.__file__,
                "dpo",
                "--pool",
                str(pool),
                "--limit",
                "1",
                "--out",
                str(paths["dpo"]),
                "--evidence",
                str(paths["evidence"]),
            ]
            with patch("sys.argv", cmd):
                curate.main()
            proofs = read_jsonl(paths["evidence"])
            self.assertEqual(len(proofs), 1)
            self.assertNotIn("print(", json.dumps(proofs))
            self.assertTrue(proofs[0]["rejected"]["confirmed"])
            stats = prepare.convert(paths, folder / "result")
            self.assertTrue(stats["verified_generation_lengths"])
            self.assertEqual(stats["hidden_only_negatives"], 0)
            with patch("sys.argv", cmd), self.assertRaises(SystemExit), patch("sys.stderr"):
                curate.main()
            self.assertEqual(read_jsonl(paths["evidence"]), proofs)

    def test_preference_proof_rejects_altered_lengths_and_labels(self):
        good = dict(
            BASE,
            kind="first",
            code="print(2)",
            status="pass",
            tokens_out=10,
            public_ok=True,
            checks=2,
        )
        hidden = dict(good, code="print(1)", status="wrong_answer", tokens_out=11, checks=1)
        proofs = []
        pairs = curate.preferences([hidden, good], 1, evidence=proofs)
        self.assertEqual(prepare.pair_evidence(pairs, proofs), 1)
        self.assertFalse(proofs[0]["rejected"]["confirmed"])
        for key, value in (
            ("tokens_out", 12),
            ("ast_sha", "0" * 64),
            ("code_sha", "0" * 64),
            ("public_ok", False),
            ("status", "pass"),
            ("confirmed", 1),
        ):
            altered = copy.deepcopy(proofs)
            altered[0]["rejected"][key] = value
            with self.assertRaises(ValueError):
                prepare.pair_evidence(pairs, altered)
        with self.assertRaises(ValueError):
            prepare.pair_evidence([dict(pairs[0], target_tokens=9)], proofs)
        with self.assertRaises(ValueError):
            prepare.pair_evidence(pairs * 2, proofs * 2)
        left = []
        with self.assertRaises(ValueError):
            curate.preferences([good, hidden], 2, evidence=left)
        self.assertEqual(left, [])
        conflicting = dict(hidden, code="print( 2 )")
        with self.assertRaises(ValueError):
            curate.preferences([good, conflicting, hidden], 1)

    def test_prepare_and_overlap_guards(self):
        with tempfile.TemporaryDirectory() as d:
            here = Path(d)
            paths = {k: here / k for k in ("sft", "grpo", "tasks", "dpo")}
            dump(paths["sft"], [REPAIR], lines=True)
            dump(paths["grpo"], [REPAIR], lines=True)
            dump(
                paths["tasks"],
                [dict(TASK, id="a", problem=BASE["problem"], split="train")],
                lines=True,
            )
            pair = dict(BASE, target="print(2)", rejected="print(1)")
            dump(paths["dpo"], [pair], lines=True)
            result = prepare.convert(paths, here / "out")
            self.assertEqual(result["rows"], {"sft": 1, "grpo": 1, "dpo": 1})
            self.assertFalse(result["verified_generation_lengths"])
            self.assertIn("cases_sha256", read_jsonl(here / "out/grpo.jsonl")[0])
            (here / "grpo").write_text(
                json.dumps(dict(REPAIR, cases_sha256="0" * 64)), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "original judged failure"):
                prepare.convert(paths, here / "wrong-cases")
            self.assertFalse((here / "wrong-cases").exists())
            (here / "grpo").write_text(json.dumps(REPAIR), encoding="utf-8")
            hold = here / "hold"
            dump(hold, [dict(TASK, problem=BASE["problem"])], lines=True)
            with self.assertRaises(ValueError):
                prepare.convert(paths, here / "bad", hold)
            self.assertFalse((here / "bad").exists())
            for split in ("test", None):
                (here / "dpo").write_text(json.dumps(dict(pair, split=split)), encoding="utf8")
                with self.assertRaises(ValueError):
                    prepare.convert(paths, here / "bad")
            with self.assertRaises(ValueError):
                prepare.grpo_tasks([dict(TASK, id="a", split="train", float=True)], [REPAIR])
            with self.assertRaises(ValueError):
                prepare.pair_evidence([pair], [])

    def test_bootstrap_respects_task_weights_and_undefined_subsets(self):
        row = {
            "base": dict(first=0, greedy=0, attempts=1, eligible=0, fixed=0, timeouts=0, copies=0),
            "adapter": dict(
                first=1, greedy=1, attempts=1, eligible=0, fixed=0, timeouts=0, copies=0
            ),
            "adapter_fixed": 0,
            "adapter_fixed_copies": 0,
        }
        null = copy.deepcopy(row)
        null["adapter"]["first"] = 0
        with self.assertRaisesRegex(ValueError, "Impossible"):
            compare.bootstrap([[row, row], [null]], 100, 17)
        null["adapter"]["greedy"] = 0
        stats = compare.bootstrap([[row, row], [null]], 100, 17)
        self.assertAlmostEqual(stats["delta_pp"]["first_rate"], 200 / 3)
        self.assertNotIn("fixed_repair_macro", stats["delta_pp"])
        self.assertEqual(compare.bootstrap([[row]], 100)["ci95_pp"], {})
