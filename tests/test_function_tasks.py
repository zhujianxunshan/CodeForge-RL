"""Unit tests for function evaluation. No submitted program runs on the host."""

import ast
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from codeforge.cli import configure, dispatch
from codeforge.function_tasks import FORMAT, harness, message, task_from
from codeforge.generation import Generator
from codeforge.io import case_digest, dump, load_tasks, read_jsonl, validate_tasks
from codeforge.judge import DockerJudge
from codeforge.pipeline import collect, eligible, identity
from codeforge.protocol import read_protocol

SOURCE = {
    "task_id": "example",
    "entry_point": "triple",
    "prompt": 'def triple(x: int) -> int:\n    """Return three times x."""\n',
    "test": "def check(candidate):\n    assert candidate(219) == 657\n",
    "canonical_solution": "    return x * 3  # reference only\n",
}
ANSWER = "def triple(x):\n    return 3*x"


class FunctionSuite(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "input.jsonl.gz"
        self.tasks = self.root / "private/tasks.jsonl"
        self.request = self.root / "requests.jsonl"
        self.task = task_from(SOURCE, "test")
        with gzip.open(self.source, "wt", encoding="utf-8") as out:
            print(json.dumps(SOURCE), file=out)

    def cmd(self, *args):
        return dispatch(configure().parse_args(list(map(str, args))))

    def prepare(self):
        info = self.cmd(
            "import-functions", "--input", self.source, "--split", "test", "--out", self.tasks
        )
        self.assertFalse(info["execution_verified"])
        self.assertEqual(load_tasks(self.tasks), [self.task])
        self.cmd(
            "prepare-requests", "--tasks", self.tasks, "--split", "test", "--out", self.request
        )

    def test_import_only_exports_stub_name_and_identity(self):
        self.prepare()
        self.assertEqual(self.tasks.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("reference only", self.tasks.read_text())
        (request,) = read_jsonl(self.request)
        self.assertEqual(set(request), {"id", "problem", "python_entry", "cases_sha256", "split"})
        self.assertEqual(request["problem"], SOURCE["prompt"])
        self.assertEqual(request["python_entry"], "triple")
        self.assertNotIn("657", json.dumps(request))
        self.assertNotIn("reference only", message(request))
        with self.assertRaises(FileExistsError):
            self.cmd(
                "import-functions", "--input", self.source, "--split", "test", "--out", self.tasks
            )

    def test_catalog_identity_includes_the_entry_and_test(self):
        other = task_from(dict(SOURCE, test=SOURCE["test"].replace("219", "218")), "test")
        self.assertNotEqual(case_digest(self.task), case_digest(other))
        plain = dict(self.task)
        del plain["python_entry"]
        self.assertNotEqual(case_digest(plain), case_digest(self.task))
        for update in (
            dict(python_entry="other"),
            dict(problem="def triple(x): pass"),
            dict(split="train"),
            dict(public=[{"input": "x", "output": "y"}]),
            dict(hidden=[]),
            dict(casefold=True),
        ):
            with self.assertRaises(ValueError):
                validate_tasks([dict(self.task, **update)])
        for change in (
            dict(entry_point="return"),
            dict(entry_point="wrong"),
            dict(entry_point="triple(x)"),
            dict(test="def check(candidate): pass"),
            dict(test="def check(): assert False"),
            dict(test="x="),
            dict(prompt="def triple("),
            dict(test=" " * 70000 + "#"),
        ):
            with self.assertRaises(ValueError):
                validate_tasks([task_from(dict(SOURCE, **change), "test")])

    @patch("codeforge.judge._run_case")
    def test_judge_pass_requires_marker_and_no_hidden_feedback(self, execute):
        judge = DockerJudge()
        ok = self.task["hidden"][0]["output"].encode()
        source = harness(self.task, ANSWER)
        ast.parse(source)
        for result, status in [
            (("completed", ok + b"\n"), "pass"),
            (("completed", b"assertion_failed\n"), "wrong_answer"),
            (("completed", b""), "wrong_answer"),
            (("runtime_error", b""), "runtime_error"),
            (("timeout", b""), "timeout"),
        ]:
            execute.return_value = result
            got = judge(self.task, ANSWER)
            self.assertEqual(got, dict(public_ok=True, feedback="", status=status))
            self.assertEqual(execute.call_args.args[2:4], (source, b""))

    def test_collect_never_offers_retry_for_hidden_suite(self):
        generate = Mock(return_value=ANSWER)
        judge = Mock(return_value=dict(public_ok=True, feedback="", status="wrong_answer"))
        trial = identity(self.task, 0)
        row = collect(self.task, trial, judge, generate)
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(generate.call_args.args[0], message(trial))
        self.assertIsNone(row["repair"])
        self.assertFalse(eligible(row["first"]))

    def test_split_collection_preserves_format_and_no_retry(self):
        self.prepare()
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}")
        predictions = self.root / "predictions.jsonl"
        encode = Mock(return_value=[1, 2, 3])
        generate = Mock(return_value=[ANSWER])
        fake = Generator(encode, generate, "cpu", "torch.float32")
        with (
            patch("codeforge.generation.load_generator", return_value=fake),
            patch("codeforge.batch_inference.version", return_value="test"),
        ):
            self.cmd(
                "predict",
                "--input",
                self.request,
                "--model",
                model,
                "--device",
                "cpu",
                "--out",
                predictions,
            )
        self.assertEqual(encode.call_args.args[0], message(self.task))
        self.assertEqual(read_protocol(predictions)["first_decode"]["task_format"], FORMAT)
        self.assertEqual(read_jsonl(predictions)[0]["first"], ANSWER)
        verdicts = self.root / "judged.jsonl"
        marker = self.task["hidden"][0]["output"]
        with (
            patch("codeforge.judge.DockerJudge.preflight"),
            patch("codeforge.judge._run_case", return_value=("completed", marker.encode())),
        ):
            self.cmd("judge", "--input", predictions, "--tasks", self.tasks, "--out", verdicts)
        self.assertEqual(read_protocol(verdicts)["first_decode"]["task_format"], FORMAT)
        self.assertEqual(read_protocol(verdicts)["strategy"], "none")
        self.assertEqual(read_jsonl(verdicts)[0]["first"]["status"], "pass")
        self.assertNotIn("657", read_jsonl(verdicts)[0]["first"]["feedback"])
        with self.assertRaisesRegex(ValueError, "No observable"):
            self.cmd(
                "prepare-requests",
                "--tasks",
                self.tasks,
                "--first-verdicts",
                verdicts,
                "--out",
                self.root / "retries",
            )

    def test_mixed_formats_rejected_before_model_load(self):
        self.prepare()
        (record,) = read_jsonl(self.request)
        mixed = self.root / "mixed"
        plain = dict(record, id="other")
        del plain["python_entry"]
        dump(mixed, [record, plain], lines=True)
        with patch("codeforge.generation.load_generator") as model, self.assertRaises(ValueError):
            self.cmd(
                "predict", "--input", mixed, "--model", self.root, "--out", self.root / "results"
            )
        model.assert_not_called()
