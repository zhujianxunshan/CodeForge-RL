"""The numbers remain descriptive until both trial and collection settings match."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codeforge.cli import configure, dispatch
from codeforge.io import dump, read_jsonl
from codeforge.metrics import markdown, report
from codeforge.protocol import file_hash, read_protocol, sidecar

TASK = dict(
    id="twice",
    problem="Double an integer",
    split="dev",
    public=[dict(input="1", output="2")],
    hidden=[dict(input="23", output="46")],
)
BAD = dict(status="wrong_answer", public_ok=False, feedback="Expected 2")
PASS = dict(status="pass", public_ok=True, feedback="")


def attempt(i, ok=False, retry=False):
    return dict(
        id="twice",
        problem=TASK["problem"],
        trial=i,
        split="dev",
        cases_sha256="b" * 64,
        first=dict(PASS if ok else BAD, code="first"),
        repair=dict(PASS, code="second") if retry else None,
    )


def review(a, b, **kwargs):
    return report(a, b, **kwargs)["splits"]["dev"]["comparison"]["comparability"]


class ComparisonTests(unittest.TestCase):
    def test_sampling_budgets_exclude_greedy_and_retry_successes(self):
        decode = dict(
            profile="coder-3b",
            temperature=0.75,
            max_new_tokens=42,
            seed=42,
            version="x",
            batch=dict(
                schedule="greedy-then-sample",
                trials=4,
                batch=5,
                token_budget=4096,
                device="cpu",
                dtype="torch.float32",
                base_files_sha256="a" * 64,
                torch="test",
                transformers="test",
            ),
        )
        judge = dict(image="image", workers=1, timeout=3, version="x")
        meta = dict(
            first_decode=decode,
            first_judge=judge,
            retry_decode=decode,
            retry_judge=judge,
            conditioned_on=None,
            strategy="repair",
        )
        left, right = [], []
        for name, successes in (("one", 1), ("two", 2)):
            for trial in range(4):
                left.append(dict(attempt(trial, trial <= successes, trial > successes), id=name))
                right.append(dict(attempt(trial, not trial, bool(trial)), id=name))
        results = report(
            list(reversed(left)),
            right,
            protocols=(meta, meta),
            bootstrap=200,
            strict=True,
            pass_at=[1, 2, 3],
        )
        data = results["splits"]["dev"]
        self.assertEqual(data["current"]["final_rate"], 1)
        sampled = data["sampled_first"]
        self.assertTrue(sampled["excluded_greedy"])
        self.assertEqual(sampled["samples_per_task"], 3)
        one, two, all_three = sampled["estimates"]
        self.assertAlmostEqual(one["current"], 0.5)
        self.assertAlmostEqual(one["delta_pp"], 50)
        self.assertAlmostEqual(two["current"], 5 / 6)
        self.assertEqual(all_three["current"], 1)
        self.assertEqual(all_three["ci95_pp"], [100, 100])
        self.assertEqual(all_three["baseline"], 0)
        self.assertIn("Greedy trial zero excluded", markdown(results))
        with self.assertRaisesRegex(ValueError, "consecutive"):
            report(left[:-1], protocols=(meta, {}), pass_at=[1])
        with self.assertRaisesRegex(ValueError, "matching sampling"):
            other = dict(meta, first_decode={k: v for k, v in decode.items() if k != "batch"})
            report(left, right, protocols=(meta, other), pass_at=[1])

    def test_sampling_requires_complete_stochastic_trials(self):
        rows = [attempt(0), attempt(1, ok=True)]
        with self.assertRaisesRegex(ValueError, "sampling"):
            report(rows, pass_at=[1])
        info = {"first_decode": {"temperature": 0.75}}
        for ks in ([], [0], [3], [True], [1, 1]):
            with self.subTest(ks=ks), self.assertRaisesRegex(ValueError, "distinct integers"):
                report(rows, protocols=(info, {}), pass_at=ks)
        with self.assertRaisesRegex(ValueError, "consecutive"):
            report([attempt(1)], protocols=(info, {}), pass_at=[1])
        with self.assertRaisesRegex(ValueError, "positive temperature"):
            report(rows, protocols=({"first_decode": {"temperature": 0}}, {}), pass_at=[1])

    def test_retry_settings_checked_when_one_model_solves_everything(self):
        decode = dict(profile="default", temperature=0, max_new_tokens=42, seed=42, version="x")
        judge = dict(image="image", workers=1, timeout=3, version="x")
        meta = dict(
            first_decode=decode,
            first_judge=judge,
            retry_decode=decode,
            retry_judge=judge,
            conditioned_on=None,
            strategy="repair",
        )
        a, b = [attempt(0, ok=True)], [attempt(0, retry=True)]
        self.assertEqual(review(a, b, protocols=(meta, meta), strict=True)["status"], "matched")
        with self.assertRaisesRegex(ValueError, "max_new_tokens"):
            review(
                a,
                b,
                protocols=(dict(meta, retry_decode=dict(decode, max_new_tokens=25)), meta),
                strict=True,
            )
        with self.assertRaisesRegex(ValueError, "policy is missing"):
            review(a, b, protocols=(dict(meta, strategy=None), meta), strict=True)
        changed = review(a, b, protocols=(dict(meta, strategy="resample"), meta), strict=True)
        self.assertTrue(changed["notes"])

    def test_extra_attempt_is_a_budget_change(self):
        a, b = [attempt(0, retry=True), attempt(1, ok=True)], [attempt(0), attempt(1, ok=True)]
        result = report(a, b)
        comp = result["splits"]["dev"]["comparison"]
        self.assertEqual(comp["delta_pp"]["final_rate"], 50)
        self.assertEqual(comp["comparability"]["status"], "mismatch")
        self.assertIn("Unequal retry opportunities", markdown(result))
        with self.assertRaisesRegex(ValueError, "retry opportunities"):
            report(b, a, strict=True)
        with self.assertRaisesRegex(ValueError, "--baseline"):
            report(a, strict=True)

    def test_budget_is_conditional_on_visible_failures(self):
        a = [attempt(0, retry=True), attempt(1, retry=True)]
        b = [attempt(0, ok=True), attempt(1, retry=True)]
        for other in (b, [attempt(0, ok=True), attempt(1, ok=True)]):
            check = review(a, other)
            self.assertEqual(check["status"], "unverified")
            self.assertFalse(any("opportunities" in w for w in check["warnings"]))
        partial = [attempt(0), attempt(1, retry=True)]
        self.assertEqual(review(partial, b)["status"], "mismatch")
        no_hash = attempt(0)
        del no_hash["cases_sha256"]
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            review([no_hash], [no_hash], strict=True)
        with self.assertRaisesRegex(ValueError, "settings are missing"):
            review(a, a, strict=True)

    def test_final_coverage_and_timeout_intervals(self):
        a = [attempt(0, retry=True), dict(attempt(0), id="b", problem="Second")]
        b = [dict(r, repair=None, first=dict(r["first"], status="timeout")) for r in a]
        split = report(a, b, bootstrap=100)["splits"]["dev"]
        self.assertEqual(split["current"]["final_coverage"], 0.5)
        self.assertEqual(split["current"]["retry_statuses"], {"pass": 1})
        comp = split["comparison"]
        self.assertEqual(comp["delta_pp"]["final_coverage"], 50)
        self.assertEqual(comp["bootstrap"]["ci95_pp"]["first_timeout_rate"], [-100, -100])

    def test_visible_and_hidden_timeouts_remain_separate(self):
        timed = dict(BAD, code="first", status="timeout")
        a = [
            dict(attempt(0), first=timed),
            dict(attempt(1), first=dict(timed, public_ok=True, feedback="")),
        ]
        data = report(a)
        metrics = data["splits"]["dev"]["current"]
        self.assertEqual(metrics["public_timeouts"], 1)
        self.assertEqual(metrics["hidden_timeouts"], 1)
        self.assertEqual(metrics["hidden_only_statuses"], {"timeout": 1})
        self.assertEqual(metrics["visible_failures"], 1)
        self.assertIn("After passing public tests", markdown(data))


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tasks = self.root / "tasks.jsonl"
        dump(self.tasks, [TASK], lines=True)
        self.parser = configure()
        for name in ("codeforge.generation.load_generator", "codeforge.pipeline.DockerJudge"):
            p = patch(name)
            self.addCleanup(p.stop)
            if name.endswith("Judge"):
                self.judge = p.start().return_value
                self.judge.image = "sha256:" + "8" * 64
                self.judge.return_value = BAD
            else:
                self.model = p.start().return_value
                self.model.return_value = "print(1)"

    def command(self, *args):
        return dispatch(self.parser.parse_args(list(map(str, args))))

    def stage(self, stage, name, *args):
        out = self.root / (name + ".jsonl")
        model = [] if stage == "judge" else ["--model", self.root]
        self.command(stage, "--out", out, "--tasks", self.tasks, *model, *args)
        return out

    def compare(self, a, b, name):
        self.command(
            "evaluate", "--input", a, "--baseline", b, "--strict", "--out", self.root / name
        )
        return json.loads((self.root / name / "report.json").read_text())["splits"]["dev"][
            "comparison"
        ]

    def test_evaluate_reports_sampled_first_answers_without_a_baseline(self):
        self.judge.side_effect = [BAD, PASS, PASS]
        pair = self.stage("run", "sampled", "--samples", 2)
        out = self.root / "scores"
        self.command("evaluate", "--input", pair, "--out", out, "--pass-at", 1, 2)
        stats = json.loads((out / "report.json").read_text())["splits"]["dev"]["sampled_first"]
        self.assertFalse(stats["excluded_greedy"])
        self.assertEqual(stats["estimates"], [dict(k=1, current=0.5), dict(k=2, current=1)])
        for name in ("report.html", "report.md"):
            self.assertIn("pass@2", (out / name).read_text())

    def test_switch_uses_one_base_and_preserves_both_adapter_hashes(self):
        control = self.stage("run", "control")
        solver, repairer = self.root / "solve", self.root / "fix"
        for path in (solver, repairer):
            path.mkdir()
            (path / "adapter_model.safetensors").write_bytes(path.name.encode())
            (path / "adapter_config.json").write_text("{}")
        self.model.reset_mock()
        self.model.side_effect = ["print(1)", "print(2)", "print(3)"]
        self.judge.side_effect = [BAD, PASS, dict(BAD, public_ok=True, feedback="")]
        pair = self.stage(
            "run", "pair", "--adapter", solver, "--retry-adapter", repairer, "--samples", 2
        )
        self.assertEqual([c.kwargs for c in self.model.call_args_list], [{}, {"retry": True}, {}])
        first, hidden = read_jsonl(pair)
        self.assertEqual(first["repair"]["status"], "pass")
        self.assertIsNone(hidden["repair"])
        self.assertNotIn(str(self.root), sidecar(pair).read_text())
        meta = read_protocol(pair)
        for phase, directory in (("first", solver), ("retry", repairer)):
            self.assertEqual(
                meta[phase + "_decode"]["lora"]["weights"],
                file_hash(directory / "adapter_model.safetensors"),
            )
        self.model.side_effect = None
        self.judge.side_effect = None
        bare = self.stage("run", "bare", "--retry-adapter", repairer)
        self.assertIsNone(read_protocol(bare)["first_decode"]["lora"])
        one = self.root / "unpaired"
        self.command("evaluate", "--input", bare, "--out", one)
        for filename in ("report.md", "report.html"):
            self.assertIn("two-stage policy", (one / filename).read_text())
        change = self.compare(bare, control, "two-stage")["comparability"]
        self.assertEqual(change["status"], "matched")
        self.assertIn("two-stage", change["notes"][0])
        meta["retry_decode"]["lora"]["weights"] = "invalid"
        with self.assertRaisesRegex(ValueError, "Invalid decoding"):
            review([attempt(0, retry=True)], [attempt(0, retry=True)], protocols=(meta, meta))

    def test_split_generation_records_each_adapter_and_flags_a_change(self):
        solver = self.root / "solver"
        solver.mkdir()
        (solver / "adapter_model.safetensors").write_bytes(b"solver")
        (solver / "adapter_config.json").write_text("{}")
        control = self.stage("run", "control", "--adapter", solver)
        own = read_protocol(control)
        self.assertEqual(own["first_decode"]["lora"], own["retry_decode"]["lora"])
        self.assertEqual(
            own["first_decode"]["lora"]["weights"],
            file_hash(solver / "adapter_model.safetensors"),
        )
        raw = self.stage("generate", "raw", "--adapter", solver)
        original = self.stage("judge", "original", "--input", raw)
        repairs = self.stage("repair", "repairs", "--input", original)
        changed = self.stage("judge", "changed", "--first-verdicts", original, "--input", repairs)
        info = read_protocol(changed)
        self.assertEqual(info["first_decode"], own["first_decode"])
        self.assertIsNone(info["retry_decode"]["lora"])
        matched = self.compare(changed, control, "change")
        self.assertIn("two-stage", matched["comparability"]["notes"][0])
        self.assertTrue(matched["fixed_repairs"])

    def test_retry_adapter_is_part_of_resume_identity(self):
        path = self.root / "repairer"
        path.mkdir()
        weight = path / "adapter_model.safetensors"
        weight.write_bytes(b"old")
        (path / "adapter_config.json").write_text("{}")
        self.model.side_effect = ["print(1)", RuntimeError("interrupted")]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.stage("run", "pending", "--retry-adapter", path)
        before = weight.stat()
        weight.write_bytes(b"new")
        os.utime(weight, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "Cannot resume"):
            self.stage("run", "pending", "--retry-adapter", path, "--resume")

    def test_staged_generation_carries_settings_and_frozen_feedback(self):
        base = self.stage("run", "base")
        raw = self.stage("generate", "raw")
        initial = self.stage("judge", "initial", "--input", raw)
        corrections = self.stage("repair", "retry", "--input", initial)
        current = self.stage(
            "judge", "current", "--input", corrections, "--first-verdicts", initial
        )
        comp = self.compare(current, base, "matched")
        self.assertTrue(comp["fixed_repairs"])
        self.assertEqual(comp["comparability"]["status"], "matched")
        self.assertEqual(read_protocol(current)["first_judge"]["image"], self.judge.image)
        self.assertNotIn(str(self.root), sidecar(current).read_text())
        self.assertNotIn("print(", sidecar(current).read_text())
        rows = read_jsonl(initial)
        rows[0]["first"]["feedback"] = "different evidence"
        other = self.root / "other"
        dump(other, rows, lines=True)
        with self.assertRaisesRegex(ValueError, "feedback"):
            self.stage("judge", "shifted", "--input", corrections, "--first-verdicts", other)
        with self.assertRaisesRegex(ValueError, "retry opportunities"):
            self.compare(initial, current, "unfair")
        self.assertFalse((self.root / "unfair").exists())

    def test_strict_rejects_protocol_drift(self):
        base = self.stage("run", "base")
        for option, value in (
            ("temperature", 0),
            ("max-new-tokens", 512),
            ("seed", 44),
            ("profile", "coder-3b"),
            ("timeout", 4),
        ):
            with self.subTest(option=option):
                changed = self.stage("run", option, "--" + option, value)
                with self.assertRaisesRegex(ValueError, option.replace("-", "_")):
                    self.compare(changed, base, "bad")
        other = self.stage("run", "other", "--strategy", "resample")
        comp = self.compare(other, base, "strategy")
        self.assertFalse(comp["fixed_repairs"])
        self.assertTrue(comp["comparability"]["notes"])
        self.judge.image = "sha256:" + "4" * 64
        with self.assertRaisesRegex(ValueError, "image"):
            self.compare(self.stage("run", "different"), base, "bad")

    def test_metadata_binding_and_unknown_sources(self):
        base = self.stage("run", "base")
        two = self.stage("run", "two")
        meta = json.loads(sidecar(two).read_text())
        meta["protocol"]["first_decode"]["temperature"] = 1.5
        sidecar(two).write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.compare(two, base, "bad")
        sidecar(two).unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.compare(two, base, "bad")
        base.write_text(base.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.stage("repair", "changed", "--input", base, "--replace-repairs")
        base.unlink()
        with self.assertRaisesRegex(FileExistsError, "metadata"):
            self.stage("run", "base")
