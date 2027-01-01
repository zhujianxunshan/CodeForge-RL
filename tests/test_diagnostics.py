"""One-worker diagnostics preserve the original observations and retry decisions."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codeforge.cli import configure, dispatch
from codeforge.io import case_digest, dump, read_jsonl
from codeforge.protocol import manifest, sidecar
from codeforge.recheck import _verdicts, recheck

IMAGE = "sha256:" + "1" * 64
JUDGE = dict(image=IMAGE, timeout=3, workers=3, version="test")
PASS = dict(status="pass", public_ok=True, feedback="")
TIMEOUT = dict(status="timeout", public_ok=False, feedback="timeout")
TASK = dict(
    id="a",
    problem="Print 1",
    split="dev",
    public=[dict(input="2", output="1")],
    hidden=[dict(input="3", output="1")],
)


def trial(i, first, retry=None):
    return dict(
        id=TASK["id"],
        trial=i,
        problem=TASK["problem"],
        split=TASK["split"],
        cases_sha256=case_digest(TASK),
        first=first,
        repair=retry,
    )


class Diagnostics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.tasks, self.out = root / "tasks", root / "report"
        self.source, self.second = root / "a.jsonl", root / "b.jsonl"
        self.runs = [f"one={self.source}"]
        self.rows = [
            trial(0, dict(TIMEOUT, code="print(0)"), dict(PASS, code="print(1)")),
            trial(1, dict(TIMEOUT, code="print(2)", public_ok=True, feedback="")),
            trial(2, dict(PASS, code="print(1)")),
        ]
        dump(self.tasks, [TASK], lines=True)
        dump(self.source, self.rows, lines=True)
        self.original = self.source.read_bytes()

    def meta(self, path, first=JUDGE, retry=JUDGE):
        dump(
            sidecar(path),
            manifest(
                path,
                dict(
                    first_judge=first,
                    first_decode=None,
                    retry_decode=None,
                    retry_judge=retry,
                    strategy="repair",
                    conditioned_on=None,
                ),
            ),
        )

    @patch("codeforge.pipeline.DockerJudge")
    def test_serial_recheck_survives_interruption(self, docker):
        self.meta(self.source)
        judge = docker.return_value
        judge.image = IMAGE
        judge.side_effect = [PASS, RuntimeError("interrupted"), TIMEOUT, PASS]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            recheck(self.tasks, self.runs, self.out)
        with self.assertRaisesRegex(ValueError, "different inputs"):
            recheck(self.tasks, self.runs, self.out, resume=True, first_only=True)
        summary = recheck(self.tasks, self.runs, self.out, resume=True)
        self.assertEqual(judge.call_count, 4)
        self.assertEqual(summary["unique_programs"], 3)
        self.assertEqual(summary["groups"]["timeout"]["repeat"], {"timeout": 1, "pass": 1})
        metrics = summary["policies"]["one"]
        self.assertEqual(metrics["confirmed_first_passes"], 1)
        self.assertEqual(metrics["confirmed_final_passes"], 2)
        self.assertEqual(metrics["confirmed_coverage"], 1)
        self.assertEqual(metrics["repair_pass"], {"pass": 1})
        (self.out / "summary.json").unlink()
        for _ in range(2):
            self.assertEqual(recheck(self.tasks, self.runs, self.out, resume=True), summary)
        self.assertEqual(judge.call_count, 4)
        self.assertNotIn("print(", json.dumps(summary))
        self.assertNotIn(str(self.out.parent), json.dumps(summary))
        self.assertEqual(self.source.read_bytes(), self.original)
        self.tasks.write_text(self.tasks.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "different inputs"):
            recheck(self.tasks, self.runs, self.out, resume=True)

    @patch("codeforge.pipeline.DockerJudge")
    def test_deduplication_collisions_and_dry_run(self, docker):
        self.meta(self.source)
        dump(self.second, [trial(0, dict(PASS, code="print(0)"))], lines=True)
        self.meta(self.second)
        argv = [
            "recheck",
            "--tasks",
            str(self.tasks),
            "--out",
            str(self.out),
            "--run",
            self.runs[0],
            "--run",
            f"other={self.second}",
        ]
        plan = dispatch(configure().parse_args([*argv, "--dry-run"]))
        self.assertEqual(plan["unique_programs"], 3)
        self.assertEqual(plan["pass_timeout_overlap"], 1)
        self.assertEqual(plan["selected"], {"pass": 2, "timeout": 1})
        self.assertFalse(self.out.exists())
        docker.assert_not_called()
        judge = docker.return_value
        judge.image = IMAGE
        judge.return_value = PASS
        summary = dispatch(configure().parse_args(argv))
        self.assertEqual(judge.call_count, 3)
        self.assertEqual(summary["policies"]["one"]["first_timeout"], {"pass": 2})
        self.assertEqual(summary["policies"]["one"]["confirmed_first_passes"], 1)
        self.assertEqual(summary["policies"]["other"]["confirmed_first_passes"], 1)
        raw, scored = (read_jsonl(self.out / name) for name in ("programs.jsonl", "rerun.jsonl"))
        with self.assertRaisesRegex(ValueError, "Changed"):
            _verdicts(raw, list(reversed(scored)))

    @patch("codeforge.pipeline.DockerJudge")
    def test_first_timeouts_only_and_empty_selection(self, docker):
        self.meta(self.source, retry=None)
        judge = docker.return_value
        judge.image = IMAGE
        judge.return_value = TIMEOUT
        summary = recheck(self.tasks, self.runs, self.out, statuses=["timeout"], first_only=True)
        self.assertEqual(judge.call_count, 2)
        counts = summary["policies"]["one"]
        self.assertEqual(counts["first_public_timeout"], {"timeout": 1})
        self.assertEqual(counts["first_hidden_timeout"], {"timeout": 1})
        self.assertNotIn("confirmed_final_passes", counts)
        dump(self.second, [self.rows[-1]], lines=True)
        self.meta(self.second)
        docker.reset_mock()
        empty = recheck(
            self.tasks, [f"empty={self.second}"], self.out / "empty", statuses=["timeout"]
        )
        self.assertEqual(empty["unique_programs"], 0)
        docker.assert_not_called()

    def test_mismatches_fail_before_starting_docker(self):
        for runs in (["label"], ["no slash=file"], self.runs):
            with self.assertRaises(ValueError):
                recheck(self.tasks, runs, self.out)
        self.meta(self.source)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            recheck(self.tasks, self.runs * 2, self.out)
        dump(self.second, self.rows, lines=True)
        self.meta(self.second, retry=dict(JUDGE, timeout=5))
        with self.assertRaisesRegex(ValueError, "time limits"):
            recheck(self.tasks, [*self.runs, f"other={self.second}"], self.out)
        self.tasks.write_text(json.dumps(dict(TASK, problem="Print 2")))
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            recheck(self.tasks, self.runs, self.out)
        self.assertFalse(self.out.exists())

    @patch("codeforge.pipeline.DockerJudge")
    def test_sensitivity_reports_ranges_without_changing_records(self, docker):
        self.meta(self.source)
        judge = docker.return_value
        judge.image = IMAGE
        judge.return_value = TIMEOUT
        argv = [
            "recheck",
            "--tasks",
            str(self.tasks),
            "--out",
            str(self.out),
            "--run",
            self.runs[0],
            "--sensitivity",
        ]
        result = dispatch(configure().parse_args(argv))
        counts = result["sensitivity"]["one"]
        self.assertEqual(counts["first_original"], 1)
        self.assertEqual(counts["first_replay"], 0)
        self.assertEqual(counts["retry_replay_on_original_inputs"], 0)
        self.assertEqual(counts["final_original"], 2)
        self.assertEqual(counts["final_confirmed"], 0)
        self.assertEqual(counts["unknown_retries"], 2)
        self.assertEqual([counts["final_replay_lower"], counts["final_replay_upper"]], [0, 2])
        self.assertEqual(self.source.read_bytes(), self.original)
        same = dispatch(configure().parse_args([*argv, "--resume"]))
        self.assertEqual(same, result)
        self.assertEqual(judge.call_count, 3)
        path = self.out / "sensitivity.json"
        self.assertEqual(result["sensitivity"], json.loads(path.read_text()))
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "sensitivity"):
            dispatch(configure().parse_args([*argv, "--resume"]))

    def test_sensitivity_supports_changed_feedback_and_new_hidden_failures(self):
        from codeforge.recheck import _key, _sensitivity

        first = dict(TIMEOUT, code="bad")
        retry = dict(PASS, code="good")
        row = trial(0, first, retry)
        outcomes = {_key(row, "repair"): retry}
        for upd, expected in [
            (first, (1, 1)),
            (dict(first, feedback="another public error"), (0, 1)),
            (dict(first, feedback="", public_ok=True), (0, 0)),
            (dict(first, **PASS), (1, 1)),
        ]:
            outcomes[_key(row, "first")] = upd
            counts = _sensitivity([row], outcomes, False)
            self.assertEqual((counts["final_replay_lower"], counts["final_replay_upper"]), expected)
            self.assertEqual(counts["retry_replay_on_original_inputs"], 1)
            self.assertNotIn("final_original", _sensitivity([row], outcomes, True))
        with self.assertRaisesRegex(ValueError, "both"):
            recheck(self.tasks, self.runs, self.out, statuses=["pass"], sensitivity=True)

    def additional(self, **changes):
        path = self.out.parent / "extra.jsonl"
        path.unlink(missing_ok=True)
        task = dict(TASK, public=[], hidden=[dict(input="4", output="1")])
        dump(path, [dict(task, **changes)], lines=True)
        return path

    @patch("codeforge.pipeline.DockerJudge")
    def test_audit_an_identical_program_once_across_policies_and_phases(self, docker):
        self.meta(self.source)
        extra = self.additional()
        argv = [
            "audit-passes",
            "--tasks",
            str(self.tasks),
            "--extra-tasks",
            str(extra),
            "--run",
            self.runs[0],
            "--run",
            f"two={self.source}",
            "--out",
            str(self.out),
        ]

        def invoke(*options):
            return dispatch(configure().parse_args([*argv, *options]))

        plan = invoke("--dry-run")
        self.assertEqual(plan["unique_programs"], 1)
        self.assertNotIn("passed_both", plan["policies"]["two"]["final"])
        self.assertFalse(self.out.exists())
        docker.assert_not_called()
        judge = docker.return_value
        judge.image = IMAGE
        judge.return_value = dict(status="wrong_answer", public_ok=True, feedback="")
        result = invoke()
        self.assertEqual(result, invoke("--resume"))
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertEqual(judge.call_count, 1)
        task, source = judge.call_args.args
        self.assertEqual(task["public"], [])
        self.assertEqual(task["hidden"], [dict(input="4", output="1")])
        self.assertEqual(source, "print(1)")
        self.assertEqual(result["unique_outcomes"], {"wrong_answer": 1})
        for run in result["policies"].values():
            self.assertEqual(run["first"]["failures"], {"wrong_answer": 1})
            self.assertEqual(run["repair"]["failures"], {"wrong_answer": 1})
            self.assertEqual(run["final"]["original_passes"], 2)
            self.assertEqual(run["final"]["retained"], 0)
        self.assertNotIn("print(1)", json.dumps(result))
        self.additional(hidden=[dict(input="5", output="2")])
        with self.assertRaisesRegex(ValueError, "different inputs"):
            invoke("--resume")
        self.assertEqual(judge.call_count, 1)

    @patch("codeforge.pipeline.DockerJudge")
    def test_uncovered_passes_remain_separate_from_passing_both_suites(self, docker):
        from codeforge.audit_passes import audit

        self.tasks.unlink()
        self.source.unlink()
        other = dict(TASK, id="b", problem="Print a single digit")
        dump(self.tasks, [TASK, other], lines=True)
        extra = self.additional()
        dump(
            self.source,
            [
                *self.rows,
                dict(
                    self.rows[2], id="b", problem=other["problem"], cases_sha256=case_digest(other)
                ),
            ],
            lines=True,
        )
        self.meta(self.source)
        judge = docker.return_value
        judge.image = IMAGE
        judge.return_value = PASS
        result = audit(self.tasks, extra, self.runs, self.out, first_only=True)
        run = result["policies"]["one"]
        self.assertEqual((result["unique_original_passes"], result["unique_uncovered"]), (2, 1))
        self.assertEqual(run["attempts"], 4)
        self.assertEqual(run["covered_attempts"], 3)
        self.assertEqual(
            run["first"],
            dict(original_passes=2, audited=1, uncovered=1, passed_both=1, failures={}, retained=2),
        )
        self.assertNotIn("final", run)
        (self.out / "summary.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Saved audit"):
            audit(self.tasks, extra, self.runs, self.out, first_only=True, resume=True)
        self.assertEqual(judge.call_count, 1)

    @patch("codeforge.pipeline.DockerJudge")
    def test_extra_suite_rejects_changed_comparisons_and_repeated_cases(self, docker):
        from codeforge.audit_passes import audit

        self.meta(self.source)
        same = dict(input="  4\n", output="0")
        for changes in (
            dict(casefold=True),
            dict(output_kib=128),
            dict(problem="Different"),
            dict(split="test"),
            dict(id="z"),
            dict(public=TASK["public"]),
            dict(hidden=[dict(same, input="2 ")]),
            dict(hidden=[dict(same, input="\n3\n")]),
            dict(hidden=[dict(same, input="4"), same]),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                audit(self.tasks, self.additional(**changes), self.runs, self.out)
        self.assertFalse(self.out.exists())
        docker.assert_not_called()

    @patch("codeforge.pipeline.DockerJudge")
    def test_unaudited_failure_counts_as_no_original_pass(self, docker):
        from codeforge.audit_passes import audit

        self.source.unlink()
        dump(self.source, [self.rows[1]], lines=True)
        self.meta(self.source)
        extra = self.additional()
        result = audit(self.tasks, extra, self.runs, self.out)
        self.assertEqual(result, audit(self.tasks, extra, self.runs, self.out, resume=True))
        self.assertEqual(result["unique_programs"], 0)
        self.assertEqual(result["policies"]["one"]["final"]["retained"], 0)
        docker.assert_not_called()
