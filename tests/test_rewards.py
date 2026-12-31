"""A local handoff is a protocol test. Only the Docker integration test runs submissions."""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from codeforge import rewards
from codeforge.cli import configure, dispatch
from codeforge.io import case_digest, digest, dump
from codeforge.pipeline import identity


def example(name):
    path = Path(__file__).resolve().parents[1] / "examples" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RewardExchangeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tasks = self.root / "tasks.jsonl"
        self.task = dict(
            id="a",
            split="train",
            problem="Read a number and double it.",
            public=[dict(input="2", output="4")],
            hidden=[dict(input="391", output="782")],
        )
        self.row = dict(
            id="a",
            split="train",
            kind="first",
            problem=self.task["problem"],
            cases_sha256=case_digest(self.task),
        )
        self.other = dict(self.task, id="b", split="test", problem="Print the triple.")
        dump(self.tasks, [self.task, self.other], lines=True)
        self.image = "sha256:" + "b" * 64
        self.args = SimpleNamespace(
            reward_dir=self.root / "bus",
            reward_wait=5,
            samples=3,
            image="python:3.12-alpine",
            timeout=3.0,
        )
        self.batch = [("a", ["print(2*int(input()))", "print(4)", ""])]
        self.client = rewards.Exchange(self.args, [self.row])
        self.original = rewards._publish

    def handler(self, request, out):
        p = configure()
        return dispatch(
            p.parse_args(
                [
                    "judge-rewards",
                    "--tasks",
                    str(self.tasks),
                    "--request",
                    str(request),
                    "--out",
                    str(out),
                ]
            )
        )

    def handoff(self, path, request):
        self.original(path, request)
        self.request = path
        self.reply = path.with_name(path.name.replace("request", "reply"))
        self.handler(path, self.reply)

    def test_score_does_not_return_programs_or_tests(self):
        with (
            patch("codeforge.rewards.DockerJudge") as judge,
            patch.object(rewards, "_publish", side_effect=self.handoff_for_request),
        ):
            judge.return_value.image = self.image
            judge.return_value.side_effect = [
                {"status": "pass"},
                {"status": "wrong_answer", "feedback": "private"},
            ]
            self.assertEqual(self.client.submit(self.batch), [[1, 0, 0]])
            self.assertEqual(judge.return_value.call_count, 2)
        req = json.loads(self.request.read_text())
        result = json.loads(self.reply.read_text())
        self.assertEqual(result["request_sha256"], digest(req))
        self.assertEqual(
            set(result), {"version", "request_sha256", "image_id", "workers", "rewards"}
        )
        self.assertEqual(set(req["groups"][0]), {"id", "task_sha256", "programs"})
        self.assertEqual(self.client.protocol, dict(image_id=self.image, workers=1))
        self.assertNotIn("private", str(result))
        with self.assertRaises(FileExistsError):
            self.handler(self.request, self.reply)

    def handoff_for_request(self, path, data):
        if "groups" in data:
            self.handoff(path, data)
        else:
            self.original(path, data)

    def test_reject_unmatched_tasks_before_any_judging(self):
        with patch("codeforge.rewards.DockerJudge") as judge:
            for key, field, value in (
                ("b", "id", "b"),
                ("a", "task_sha256", "e" * 64),
                ("a", "programs", ["print(1)"]),
                ("a", "hidden", "test"),
            ):

                def invalid(path, data, col=field, v=value, source=key):
                    row = data["groups"][0]
                    row["id"] = source
                    row[col] = v
                    self.handoff(path, data)

                with (
                    patch.object(rewards, "_publish", side_effect=invalid),
                    self.assertRaises(ValueError),
                ):
                    self.client.submit(self.batch)
                self.request.unlink()
            judge.assert_not_called()

    def test_wrong_receipts_do_not_update_the_batch_number(self):
        for bad in (
            dict(image_id="tag"),
            dict(rewards=[1, 2, 0]),
            dict(rewards=[1, 0, 1]),
            dict(rewards=[True, 0, 1]),
            dict(rewards=[0]),
            dict(request_sha256="0" * 64),
            dict(workers=0),
            dict(feedback="ignored"),
        ):

            def reply(path, data, alter=bad):
                record = dict(
                    version=data["version"],
                    request_sha256=digest(data),
                    image_id=self.image,
                    workers=2,
                    rewards=[1, 0, 0],
                )
                self.reply = path.with_name("000001.reply.json")
                self.original(self.reply, dict(record, **alter))

            with (
                self.subTest(bad=bad),
                patch.object(rewards, "_publish", side_effect=reply),
                self.assertRaises(ValueError),
            ):
                self.client.submit(self.batch)
            self.reply.unlink()
            self.assertEqual(self.client.history, [])

    def test_roundtrip_order_and_changed_execution_conditions(self):
        def reply(path, data):
            self.original(
                path.with_name(path.name.replace("request", "reply")),
                dict(
                    version=data["version"],
                    request_sha256=digest(data),
                    image_id=self.image,
                    workers=data["batch"],
                    rewards=[1, 0, 0, 0, 1, 0],
                ),
            )

        with patch.object(rewards, "_publish", side_effect=reply):
            self.assertEqual(self.client.submit(self.batch * 2), [[1, 0, 0], [0, 1, 0]])
            with self.assertRaisesRegex(ValueError, "concurrency"):
                self.client.submit(self.batch * 2)
            self.assertEqual(len(self.client.history), 1)

    def test_prompt_export_uses_the_first_public_error_and_no_expected_outputs(self):
        export = example("grpo_prompts")

        def scored(trial, public, split="train"):
            task = self.task if split == "train" else self.other
            return dict(
                identity(task, trial),
                first=dict(
                    code=f"print({trial})",
                    public_ok=public,
                    feedback="" if public else "public observation",
                    status="wrong_answer",
                ),
            )

        checks = [scored(5, False), scored(2, False), scored(0, True), scored(3, False, "test")]
        tasks = [self.other, self.task]
        rows = export.prepare(tasks, checks, prompts="both")
        self.assertEqual(
            rows,
            [
                self.row,
                dict(self.row, kind="repair", code="print(2)", feedback="public observation"),
            ],
        )
        self.assertEqual(export.prepare(tasks, None, prompts="first"), [self.row])
        self.assertEqual(export.prepare(tasks, checks, prompts="repair"), rows[1:])
        with self.assertRaisesRegex(ValueError, "No matching"):
            export.prepare(tasks, [checks[2]], prompts="repair")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            export.prepare(tasks, [dict(checks[0], cases_sha256="0" * 64)], prompts="both")

    def test_two_ordered_batches_and_mixed_run_rejection(self):
        module = example("judge_queue")

        def request(i):
            job = dict(
                id="a",
                task_sha256=rewards._identity("a", self.row["problem"], case_digest(self.task)),
                programs=["print(2*int(input()))", ""],
            )
            return dict(
                version=rewards.__version__,
                run="d" * 32,
                batch=i,
                samples=2,
                groups=[job],
                image=self.args.image,
                timeout=3,
            )

        options = SimpleNamespace(
            directory=self.args.reward_dir,
            batches=2,
            wait=0.02,
            tasks=self.tasks,
            image=self.args.image,
            timeout=3.0,
            workers=1,
        )
        for i in (1, 2):
            dump(options.directory / f"{i:06d}.request.json", request(i))
        with patch("codeforge.rewards.DockerJudge") as judge:
            judge.return_value.image = self.image
            judge.return_value.return_value = dict(status="pass")
            self.assertEqual(module.handle(options), 4)
            for i in (1, 2):
                out = options.directory / f"{i:06d}.reply.json"
                self.assertEqual(json.loads(out.read_text())["rewards"], [1, 0])
                out.unlink()
            other = options.directory / "000002.request.json"
            other.unlink()
            dump(other, dict(request(2), run="a" * 32))
            with self.assertRaisesRegex(ValueError, "single run"):
                module.handle(options)
            self.assertFalse((options.directory / "000002.reply.json").exists())

    def test_training_exchange_settings_are_mutually_exclusive(self):
        from codeforge.training import _read_training

        data = self.root / "train.jsonl"
        dump(data, [self.row], lines=True)
        path = self.root / "new"
        settings = dict(
            tasks=None,
            method="grpo",
            data=data,
            out=self.root / "out",
            reward_dir=path,
            reward_wait=100,
        )
        rows, checks = _read_training(SimpleNamespace(**settings))
        self.assertEqual(rows, [self.row])
        self.assertFalse(checks)
        for values in (
            dict(tasks=self.tasks),
            dict(method="sft"),
            dict(reward_wait=float("nan")),
            dict(reward_wait=0),
            dict(reward_dir=None),
            dict(reward_dir=settings["out"] / "nested"),
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                _read_training(SimpleNamespace(**dict(settings, **values)))
        settings["reward_dir"] = self.args.reward_dir
        with self.assertRaises(FileExistsError):
            _read_training(SimpleNamespace(**settings))
        data.unlink()
        dump(data, [dict(self.row, cases_sha256=None)], lines=True)
        with self.assertRaisesRegex(ValueError, "cases_sha256"):
            _read_training(SimpleNamespace(**dict(settings, reward_dir=path)))

    def test_timeout_does_not_create_a_reward(self):
        self.client.wait = 0.002
        with self.assertRaisesRegex(RuntimeError, "Timed out"):
            self.client.submit(self.batch)
        self.assertFalse((self.args.reward_dir / "000001.reply.json").exists())
        self.assertEqual(self.client.history, [])

    @unittest.skipUnless(
        os.environ.get("CODEFORGE_DOCKER_TESTS") == "1", "Requires the isolated Docker judge"
    )
    def test_real_docker_reply_includes_hidden_checks(self):
        with patch.object(rewards, "_publish", side_effect=self.handoff_for_request):
            self.assertEqual(self.client.submit(self.batch), [[1, 0, 0]])
