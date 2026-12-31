"""The numbers remain descriptive until both trial and collection settings match."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codeforge.cli import configure, dispatch
from codeforge.io import dump, read_jsonl
from codeforge.metrics import markdown, report
from codeforge.protocol import read_protocol, sidecar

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
