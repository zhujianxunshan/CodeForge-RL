"""Failure-type pairing is a join over evidence, never a program execution path."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codeforge.cli import configure, dispatch
from codeforge.failure_pairs import build
from codeforge.io import case_digest, digest, dump, read_jsonl
from codeforge.training.coverage import describe

GOOD = "print(input())"
BAD = "print(17)"
CRASH = "print(1 / 0)"
SLOW = "while True: pass"


def task(i):
    return dict(
        id=str(i),
        problem=f"Echo {i}",
        split="train",
        public=[dict(input="a", output="a")],
        hidden=[dict(input="secret-case", output="secret-case")],
    )


def sample(i, code, status, trial=0):
    t = task(i)
    return dict(
        id=t["id"],
        problem=t["problem"],
        split=t["split"],
        cases_sha256=case_digest(t),
        trial=trial,
        first=dict(
            code=code,
            status=status,
            public_ok=status == "pass",
            feedback="" if status == "pass" else "private-trace",
        ),
    )


class FailurePairs(unittest.TestCase):
    def setUp(self):
        self.tasks = [task(i) for i in range(3)]
        self.refs = [sample(i, GOOD, "pass") for i in range(3)]
        self.wrong = [sample(i, BAD, "wrong_answer") for i in range(3)]
        self.crash = [sample(i, CRASH, "runtime_error") for i in range(3)]
        self.slow = [sample(i, SLOW, "timeout") for i in range(3)]

    def test_determinism_priority_and_batch_trimming(self):
        attempts = [self.crash, self.wrong, self.slow]
        first = build(self.tasks, self.refs, attempts, multiple_of=2)
        second = build(
            self.tasks[::-1], self.refs[::-1], [x[::-1] for x in attempts[::-1]], multiple_of=2
        )
        self.assertEqual(first, second)
        rows, report = first
        self.assertEqual(len(rows), 2)
        self.assertEqual(report["rows_sha256"], digest(rows))
        self.assertEqual(report["alternate_status"], {"timeout": 2})
        self.assertEqual(report["excluded"], {"incomplete_batch": 1})
        self.assertFalse(report["execution_verified"])
        for row in rows:
            self.assertEqual(
                (row["target"], row["rejected"], row["rejected_alt"]), (GOOD, BAD, SLOW)
            )
            self.assertEqual(row["cases_sha256"], case_digest(task(row["id"])))
        for field in ("secret-case", "private-trace", "feedback", "public_ok"):
            self.assertNotIn(field, json.dumps(first))
        stage = dict(name="dual", method="dpo", paired_negatives="joint")
        table = describe([(stage, rows)])
        self.assertEqual(table["unique_rejections"], 4)
        self.assertEqual(table["stages"]["dual"]["comparisons"], 4)

    def test_audit_removes_disagreements_without_supplying_candidates(self):
        audit = [
            sample(0, "print( input() ) # inconsistent", "wrong_answer"),
            sample(1, "print( 17 )", "pass"),
            sample(2, SLOW, "timeout"),
        ]
        rows, report = build(self.tasks, self.refs, [self.crash, self.wrong], audit=[audit])
        self.assertEqual([row["id"] for row in rows], ["2"])
        self.assertEqual(rows[0]["rejected_alt"], CRASH)
        self.assertEqual(report["excluded"]["unusable_reference"], 1)
        self.assertEqual(report["excluded"]["no_wrong_answer"], 1)
        with self.assertRaisesRegex(ValueError, "No complete batch"):
            build(
                self.tasks,
                self.refs,
                [self.wrong, self.crash],
                audit=[self.slow, [sample(i, CRASH, "timeout") for i in range(3)]],
            )

    def test_ignores_invalid_unusable_and_overlong_programs(self):
        bad = [
            sample(0, "bad(", "runtime_error"),
            sample(1, "print(1)\n" * 30, "runtime_error"),
            sample(2, "print(2)", "output_limit"),
        ]
        for refs, attempts, multiple in (
            (self.refs, [self.wrong, bad], 1),
            (self.wrong, [self.wrong, self.crash], 1),
            (self.refs, [self.crash, self.wrong], 4),
            (self.refs, [self.crash, self.slow], 1),
        ):
            with self.assertRaisesRegex(ValueError, "No complete batch"):
                build(self.tasks, refs, attempts, multiple_of=multiple)
        for kwargs in (dict(multiple_of=False), dict(max_ratio=float("inf")), dict(max_ratio=0.5)):
            with self.assertRaises(ValueError):
                build(self.tasks, self.refs, [], **kwargs)

    def test_join_refuses_stale_tests_other_splits_or_repairs(self):
        for update in (
            dict(cases_sha256="0" * 64),
            dict(problem="not this task"),
            dict(split="test"),
            dict(id="missing"),
            dict(repair=self.refs[0]["first"]),
        ):
            with self.assertRaisesRegex(ValueError, "Mismatched|first-answer"):
                build(
                    self.tasks, self.refs, [self.crash, self.wrong, [dict(self.wrong[0], **update)]]
                )
        with self.assertRaisesRegex(ValueError, "one reference"):
            build(self.tasks, self.refs + [dict(self.refs[0], trial=1)], [self.crash, self.wrong])

    def test_cli_has_private_exclusive_output_and_no_judge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "private/triples.jsonl"
            args = ["pair-failures", "--out", str(out)]
            for key, rows in (
                ("tasks", self.tasks),
                ("references", self.refs),
                ("attempts", self.wrong),
                ("attempts", self.crash),
                ("audit", self.slow),
            ):
                path = root / f"{key}-{len(args)}.jsonl"
                dump(path, rows, lines=True)
                args.extend(["--" + key, str(path)])
            with patch("codeforge.judge.DockerJudge.preflight") as judge:
                report = dispatch(configure().parse_args(args))
                judge.assert_not_called()
            self.assertEqual(report["rows"], 3)
            self.assertEqual(len(read_jsonl(out)), 3)
            self.assertEqual(out.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                dispatch(configure().parse_args(args))
