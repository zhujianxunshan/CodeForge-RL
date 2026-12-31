"""DockerJudge contract tests. Default runs use no Docker daemon."""

import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from codeforge import judge
from codeforge.io import case_digest, digest

TASK = {
    "id": "double",
    "problem": "Read an integer and print twice its value.",
    "split": "train",
    "public": [{"input": "2\n", "output": "4\n"}],
    "hidden": [{"input": "5107\n", "output": "10214\n"}],
}


class VerdictTests(unittest.TestCase):
    @patch.object(judge, "_run_case", return_value=("completed", b"wrong"))
    def test_sealed_evaluation_never_offers_feedback_or_a_retry(self, run):
        from codeforge.io import validate_tasks
        from codeforge.pipeline import eligible

        client = judge.DockerJudge()
        for split in ("dev", "test"):
            task = dict(TASK, split=split, public=[])
            validate_tasks([task])
            for source in ("print(0)", "x" * (128 * 1024 + 1)):
                result = client(task, source)
                self.assertFalse(eligible(result))
                self.assertTrue(result["public_ok"])
                self.assertFalse(result["feedback"])
                self.assertNotEqual(result["status"], "pass")
            with self.assertRaises(ValueError):
                client(dict(task, hidden=[]), "print(0)")
            with self.assertRaises(ValueError):
                validate_tasks([dict(task, hidden=[])])
        self.assertEqual(run.call_count, 2)

    @patch.object(judge, "_run_case", return_value=("completed", b"Yes\n"))
    def test_optional_catalog_comparison_and_limits(self, run):
        client = judge.DockerJudge()
        case = {"input": "2\n", "output": "yEs\n"}
        task = dict(TASK, public=[case], hidden=[dict(case, input="3\n")])
        self.assertEqual(client(task, "demo")["status"], "wrong_answer")
        self.assertEqual(client(dict(task, casefold=True), "demo")["status"], "pass")
        self.assertEqual(run.call_args.kwargs["max_output"], 65536)
        large = dict(TASK, public=[{"input": "", "output": "x" * 300396}])
        with self.assertRaises(ValueError):
            client(large, "demo")
        client(dict(large, output_kib=512), "demo")
        self.assertEqual(run.call_args.kwargs["max_output"], 512 * 1024)
        self.assertEqual(case_digest(TASK), digest([TASK["public"], TASK["hidden"]]))
        self.assertEqual(case_digest(TASK), case_digest(dict(TASK, casefold=False, output_kib=64)))
        for options in (dict(casefold=True), dict(output_kib=512)):
            self.assertNotEqual(case_digest(TASK), case_digest(dict(TASK, **options)))
        for options in (
            dict(casefold=1),
            dict(output_kib=63),
            dict(output_kib=513),
            dict(output_kib=128.0),
            dict(output_kib=True),
        ):
            with self.assertRaises(ValueError):
                client(dict(TASK, **options), "demo")

    @patch.object(judge, "_run_case")
    def test_passes_both_groups(self, run):
        run.side_effect = [("completed", b" 4 "), ("completed", b"10214\r\n")]
        verdict = judge.DockerJudge()(TASK, "demo")
        self.assertEqual(verdict, {"status": "pass", "public_ok": True, "feedback": ""})
        self.assertEqual([c.args[-1] for c in run.call_args_list], [b"2\n", b"5107\n"])

    @patch.object(judge, "_run_case", return_value=("completed", b"6"))
    def test_public_failure_stops_early(self, run):
        verdict = judge.DockerJudge()(TASK, "demo")
        run.assert_called_once()
        self.assertFalse(verdict["public_ok"])
        self.assertEqual(verdict["status"], "wrong_answer")
        self.assertIn('Got: "6"', verdict["feedback"])
        self.assertNotIn("5107", verdict["feedback"])

    @patch.object(judge, "_run_case")
    def test_hidden_failures_provide_no_feedback(self, run):
        for outcome in ("completed", "timeout", "runtime_error", "output_limit"):
            run.side_effect = [("completed", b"4"), (outcome, b"secret")]
            verdict = judge.DockerJudge()(TASK, "demo")
            expected = "wrong_answer" if outcome == "completed" else outcome
            self.assertEqual(verdict, {"status": expected, "public_ok": True, "feedback": ""})

    @patch.object(judge, "_run_case", return_value=("completed", b"\xff" * 8192))
    def test_binary_excerpt_is_bounded(self, run):
        text = judge.DockerJudge()(TASK, "demo")["feedback"]
        self.assertIn("...", text)
        self.assertLess(len(text), 4096)

    def test_bad_options(self):
        for seconds in (0, -2, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                judge.DockerJudge(timeout=seconds)
        for image in ("", "--privileged", "bad image"):
            with self.assertRaises(ValueError):
                judge.DockerJudge(image=image)

    @patch.object(judge, "_run_case")
    def test_input_limits(self, run):
        client = judge.DockerJudge()
        self.assertEqual(client(TASK, "a" * (128 * 1024 + 1))["status"], "runtime_error")
        with self.assertRaises(ValueError):
            client(dict(TASK, public=[]), "demo")
        with self.assertRaises(ValueError):
            client(dict(TASK, public=[{"input": "a" * 1048577, "output": ""}]), "demo")
        run.assert_not_called()


class IsolationTests(unittest.TestCase):
    def test_container_flags(self):
        args = judge._create_args("python:3.12-alpine", "demo")
        for flag in (
            "--pull=never",
            "--read-only",
            "--user=65534:65534",
            "--network=none",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=32",
            "--memory=256m",
            "--cpus=1",
            "--log-driver=none",
        ):
            self.assertIn(flag, args)
        self.assertNotIn("--privileged", args)

    @patch.object(judge.subprocess, "run", side_effect=FileNotFoundError())
    def test_no_host_fallback(self, run):
        with self.assertRaisesRegex(RuntimeError, "Docker"):
            judge.DockerJudge()(TASK, "demo")
        self.assertEqual(run.call_args.args[0][:2], ["docker", "create"])

    @patch.object(judge, "_control")
    @patch.object(judge.subprocess, "Popen", side_effect=OSError())
    def test_container_removed_on_start_failure(self, popen, control):
        with self.assertRaises(RuntimeError):
            judge.DockerJudge()(TASK, "demo")
        create, cleanup = control.call_args_list
        name = create.args[create.args.index("--name") + 1]
        self.assertEqual(cleanup.args, ("rm", "--force", "--volumes", name))

    def exchange(self, stub, timeout=1.0):
        # Fixed test fixture speaks the transport protocol and discards all input.
        with subprocess.Popen(
            [sys.executable, "-I", "-u", "-c", stub],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        ) as proc:
            try:
                return judge._exchange(proc, b"fixture", timeout)
            finally:
                if proc.poll() is None:
                    proc.kill()

    @patch.object(judge.subprocess, "run", return_value=subprocess.CompletedProcess([], 1))
    def test_missing_image_fails_closed(self, run):
        with self.assertRaisesRegex(RuntimeError, "Docker create"):
            judge.DockerJudge()(TASK, "demo")
        run.assert_called_once()

    @patch.object(judge, "_control")
    def test_preflight_pins_an_immutable_id(self, control):
        client = judge.DockerJudge()
        control.return_value = b"sha256:" + b"a" * 64 + b"\n"
        client.preflight()
        self.assertEqual(client.image, "sha256:" + "a" * 64)
        control.return_value = b"unexpected output"
        with self.assertRaisesRegex(RuntimeError, "invalid image ID"):
            client.preflight()

    def test_transport(self):
        self.assertEqual(
            self.exchange('import sys\nprint("CF_READY")\nprint(len(sys.stdin.read()))'),
            ("completed", b"7\n"),
        )

    def test_transport_limits(self):
        self.assertEqual(
            self.exchange('import time\nprint("CF_READY")\ntime.sleep(5)', 0.05),
            ("timeout", b""),
        )
        self.assertEqual(
            self.exchange('print("CF_READY")\nprint("x" * 70000)'),
            ("output_limit", b""),
        )
        with self.assertRaisesRegex(RuntimeError, "did not start"):
            self.exchange('print("bad")')


@unittest.skipUnless(
    os.environ.get("CODEFORGE_DOCKER_TESTS") == "1",
    "Docker tests require a pre-pulled python:3.12-alpine image",
)
class DockerIntegrationTests(unittest.TestCase):
    def test_python_container(self):
        client = judge.DockerJudge()
        self.assertEqual(client(TASK, "print(2 * int(input()))")["status"], "pass")
        self.assertEqual(
            client(TASK, "print(4)"), {"status": "wrong_answer", "public_ok": True, "feedback": ""}
        )
        self.assertEqual(client(TASK, "raise ValueError()")["status"], "runtime_error")
        self.assertEqual(client(TASK, "print('x' * 100000)")["status"], "output_limit")
        large = dict(
            TASK,
            output_kib=512,
            casefold=True,
            public=[{"input": "", "output": "Y" * 300396}],
            hidden=[{"input": "1", "output": "y" * 300396}],
        )
        self.assertEqual(client(large, "print('y' * 300396)")["status"], "pass")
        short = judge.DockerJudge(timeout=0.35)
        self.assertEqual(short(TASK, "while True: pass")["status"], "timeout")
