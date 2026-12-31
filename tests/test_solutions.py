import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codeforge.cli import configure, dispatch
from codeforge.io import case_digest, dump, read_jsonl
from codeforge.pipeline import identity
from codeforge.protocol import sidecar


class SolutionImportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.task = dict(
            id="1",
            problem="Read a number. Print three times its value.",
            split="train",
            public=[{"input": "1", "output": "3"}],
            hidden=[{"input": "43", "output": "129"}],
        )
        self.dev = dict(self.task, id="dev", problem="Double the input.", split="dev")
        self.tasks = self.root / "tasks.jsonl"
        dump(self.tasks, [self.task, self.dev], lines=True)
        self.source = self.root / "candidates.jsonl"
        self.attempts = self.root / "raw.jsonl"
        self.out = self.root / "private" / "out.jsonl"
        self.base = dict(identity(self.task, 5), first="print(2*int(input()))")
        self.solution = "print(3*int(input()))"
        self.row = dict(self.task, solution=self.solution)
        self.parser = configure()

    def convert(self, *args, path=None):
        options = [
            "import-solutions",
            "--tasks",
            self.tasks,
            "--input",
            path or self.source,
            "--out",
            self.out,
            *args,
        ]
        return dispatch(self.parser.parse_args(list(map(str, options))))

    def test_preserve_first_attempts_and_filter_held_out_before_reading_code(self):
        dump(self.attempts, [self.base], lines=True)
        dump(
            self.source,
            [
                {"id": "dev"},
                dict(self.row, solution=[self.solution, "", self.base["first"]]),
                dict(self.row, solution=None),
                self.row,
            ],
            lines=True,
        )
        with patch("codeforge.pipeline.DockerJudge") as judge:
            counts = self.convert("--attempts", self.attempts)
            judge.assert_not_called()
        self.assertEqual(
            counts,
            dict(
                attempts=1,
                imported=1,
                duplicates=2,
                blank=2,
                excluded_rows=1,
                tasks=1,
                out=str(self.out),
            ),
        )
        self.assertEqual(
            read_jsonl(self.out), [self.base, dict(identity(self.task, 6), first=self.solution)]
        )
        self.assertNotIn("129", self.out.read_text().replace(case_digest(self.task), ""))
        if os.name == "posix":
            self.assertEqual(self.out.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            self.convert()

    def test_nested_fields_shards_and_unknown_ids(self):
        second = self.root / "other.json"
        item = {"meta": {"id": 1}, "text": self.task["problem"], "answers": {"py": [self.solution]}}
        dump(self.source, [item], lines=True)
        dump(second, [dict(item, answers={"py": self.base["first"]})])
        options = (
            "--id-field",
            "meta.id",
            "--problem-field",
            "text",
            "--code-field",
            "answers.py",
            "--input",
            second,
        )
        self.assertEqual(self.convert(*options)["imported"], 2)
        self.assertEqual([r["trial"] for r in read_jsonl(self.out)], [0, 1])
        self.out.unlink()
        second.unlink()
        dump(second, [dict(item, meta={"id": "absent"})])
        with self.assertRaisesRegex(ValueError, "Unknown task"):
            self.convert(*options)
        self.assertFalse(self.out.exists())

    def test_malformed_training_rows_never_publish_partial_output(self):
        for wrong in (
            dict(problem="other"),
            dict(split="test"),
            dict(cases_sha256="0" * 64),
            dict(solution=[False]),
            dict(id=True),
            dict(solution={"score": 1}),
        ):
            with self.subTest(wrong=wrong):
                dump(self.source, [self.row, dict(self.row, **wrong)], lines=True)
                with self.assertRaises(ValueError):
                    self.convert()
                self.assertFalse(self.out.exists())
                self.source.unlink()

    def test_reject_changed_or_repaired_attempts_and_duplicate_trial_ids(self):
        dump(self.source, [self.row], lines=True)
        for wrong in (
            self.base,
            dict(self.base, trial=True),
            dict(self.base, trial=2, cases_sha256="f" * 64),
            dict(self.base, trial=2, repair=self.solution),
            dict(self.base, trial=2, first={"status": "pass"}),
            dict(identity(self.dev, 0), first="print(0)"),
        ):
            dump(self.attempts, [self.base, wrong], lines=True)
            with self.assertRaises(ValueError):
                self.convert("--attempts", self.attempts)
            self.assertFalse(self.out.exists())
            self.attempts.unlink()

    def test_csv_array_is_opt_in(self):
        source = self.root / "answers.csv"
        cell = json.dumps([self.solution, self.base["first"]])
        with source.open("w", encoding="utf-8", newline="") as stream:
            w = csv.writer(stream)
            w.writerow(["id", "problem", "solution"])
            w.writerow(["1", self.task["problem"], cell])
        self.convert(path=source)
        self.assertEqual(read_jsonl(self.out)[0]["first"], cell)
        self.out.unlink()
        self.assertEqual(self.convert("--csv-array", path=source)["imported"], 2)

    def test_empty_input_and_stale_metadata(self):
        dump(self.source, [{"id": "dev"}], lines=True)
        with self.assertRaisesRegex(ValueError, "No usable"):
            self.convert()
        self.assertFalse(self.out.exists())
        sidecar(self.out).write_text("stale")
        with self.assertRaisesRegex(FileExistsError, "metadata"):
            self.convert()
        self.assertFalse(self.out.exists())

    @unittest.skipUnless(
        os.environ.get("CODEFORGE_DOCKER_TESTS") == "1", "Requires the isolated Docker judge"
    )
    def test_reference_programs_are_judged_before_becoming_training_pairs(self):
        examples = Path(__file__).resolve().parents[1] / "examples" / "import-data"
        tasks = self.root / "actual-tasks.jsonl"
        judged = self.root / "checked.jsonl"
        training = self.root / "pools"

        def execute(*args):
            return dispatch(self.parser.parse_args(list(map(str, args))))

        execute(
            "import-data",
            "--input",
            examples / "problems.json",
            "--mapping",
            examples / "mapping.json",
            "--out",
            tasks,
        )
        result = execute(
            "import-solutions",
            "--tasks",
            tasks,
            "--input",
            examples / "solutions.json",
            "--out",
            self.out,
        )
        self.assertEqual(result["imported"], 4)
        execute("judge", "--tasks", tasks, "--input", self.out, "--out", judged)
        self.assertEqual(
            [r["first"]["status"] for r in read_jsonl(judged)], ["pass", "wrong_answer"] * 2
        )
        execute("build-data", "--input", judged, "--sft-source", "first", "--out", training)
        pairs = read_jsonl(training / "dpo.jsonl")
        self.assertEqual(len(pairs), 2)
        self.assertEqual(len(read_jsonl(training / "sft.jsonl")), 2)
        for row in pairs:
            self.assertEqual(row["split"], "train")
            self.assertEqual((row["trial"], row["rejected_trial"]), (0, 1))
