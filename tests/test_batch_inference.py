import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from codeforge.batch_inference import _batches
from codeforge.cli import configure, dispatch
from codeforge.generation import Generator
from codeforge.io import dump, read_jsonl
from codeforge.protocol import manifest, read_protocol, sidecar


class BatchCollection(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.input = self.root / "tasks.jsonl"
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text("{}")
        self.tasks = [
            dict(
                id=f"p{i}",
                problem=f"Print {i}.",
                split="test" if i == 4 else "train",
                public=[dict(input="public sentinel", output=str(i))],
                hidden=[dict(input="private sentinel", output=str(i))],
                solution="reference sentinel",
            )
            for i in range(5)
        ]
        dump(self.input, self.tasks, lines=True)
        self.prompts = self.root / "requests.jsonl"
        self.first = self.root / "first.jsonl"
        self.saved = self.root / "saved.jsonl"
        self.failed = self.root / "failures.jsonl"
        self.retry = self.root / "retry.jsonl"
        self.final = self.root / "final.jsonl"
        self.parser = configure()
        self.judge = Mock()
        self.judge.image = "sha256:" + "b" * 64
        self.encode = Mock(side_effect=lambda m: [ord(x) for x in m])
        self.batch = Mock(
            side_effect=lambda ids, seed, greedy: [f"print({i})" for i in range(len(ids))]
        )
        self.fake = Generator(self.encode, self.batch, "cpu", "torch.float32")
        for obj in (
            patch("codeforge.pipeline.DockerJudge", return_value=self.judge),
            patch("codeforge.generation.load_generator", return_value=self.fake),
            patch("codeforge.batch_inference.version", return_value="test"),
        ):
            obj.start()
            self.addCleanup(obj.stop)

    def cmd(self, *args):
        return dispatch(self.parser.parse_args(list(map(str, args))))

    def prepare(self):
        self.cmd(
            "prepare-requests", "--tasks", self.input, "--split", "train", "--out", self.prompts
        )

    def predict(self, *opts, src=None, target=None):
        return self.cmd(
            "predict",
            "--input",
            src or self.prompts,
            "--device",
            "cpu",
            "--model",
            self.model,
            "--out",
            target or self.first,
            *opts,
        )

    def score(self):
        def verdict(task, code):
            if task["id"] == "p0":
                return dict(status="wrong_answer", feedback="public mismatch", public_ok=False)
            return dict(
                status="wrong_answer" if task["id"] == "p1" else "pass", feedback="", public_ok=True
            )

        self.judge.side_effect = verdict
        self.cmd("judge", "--input", self.first, "--tasks", self.input, "--out", self.saved)

    def failures(self):
        self.cmd(
            "prepare-requests",
            "--tasks",
            self.input,
            "--first-verdicts",
            self.saved,
            "--out",
            self.failed,
        )

    def test_mixed_first_trials_public_retry_and_frozen_judge(self):
        self.prepare()
        data = read_jsonl(self.prompts)
        self.assertEqual(len(data), 4)
        self.assertEqual(set(data[0]), {"id", "split", "problem", "cases_sha256"})
        self.assertNotIn("sentinel", self.prompts.read_text())
        outcome = self.predict(
            "--batch-size", 3, "--samples", 2, "--temperature", 0.7, "--greedy-first"
        )
        self.assertEqual((outcome["trials"], outcome["batches"]), (8, 4))
        self.assertEqual(
            [c.kwargs["greedy"] for c in self.batch.call_args_list], [True, True, False, False]
        )
        self.assertEqual(self.encode.call_count, 4)
        self.assertTrue(all("sentinel" not in c.args[0] for c in self.encode.call_args_list))
        protocol = read_protocol(self.first)
        self.assertEqual(protocol["first_decode"]["batch"]["schedule"], "greedy-then-sample")
        self.score()
        self.failures()
        bad = read_jsonl(self.failed)
        self.assertEqual([(r["id"], r["trial"]) for r in bad], [("p0", 0), ("p0", 1)])
        self.assertNotIn("sentinel", self.failed.read_text())
        self.assertNotIn("status", self.failed.read_text())
        self.assertEqual(bad[1]["feedback"], "public mismatch")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.predict("--samples", 2, src=self.failed, target=self.retry)
        self.predict(src=self.failed, target=self.retry)
        self.assertIn(bad[1]["code"], self.encode.call_args.args[0])
        self.assertIn(bad[1]["feedback"], self.encode.call_args.args[0])
        self.judge.side_effect = None
        self.judge.return_value = dict(status="pass", public_ok=True, feedback="")
        self.cmd(
            "judge",
            "--tasks",
            self.input,
            "--first-verdicts",
            self.saved,
            "--input",
            self.retry,
            "--out",
            self.final,
        )
        self.assertEqual(self.judge.call_count, 10)
        self.assertEqual(read_protocol(self.final)["first_decode"], protocol["first_decode"])
        self.assertEqual(read_protocol(self.final)["strategy"], "repair")
        self.assertEqual(sum(r["repair"] is not None for r in read_jsonl(self.final)), 2)
        self.assertNotIn(str(self.root), sidecar(self.final).read_text())

    def test_rejects_shifted_feedback_even_with_identical_trial_ids(self):
        self.prepare()
        self.predict()
        self.score()
        self.failures()
        row = read_jsonl(self.failed)[0]
        changed = self.root / "changed.jsonl"
        dump(changed, [dict(row, feedback="changed error")], lines=True)
        self.predict(src=changed, target=self.retry)
        with self.assertRaisesRegex(ValueError, "frozen public feedback"):
            self.cmd(
                "judge",
                "--tasks",
                self.input,
                "--first-verdicts",
                self.saved,
                "--input",
                self.retry,
                "--out",
                self.final,
            )
        self.assertFalse(self.final.exists())

    def test_preparation_rejects_wrong_tasks_stale_logs_and_no_failures(self):
        self.prepare()
        self.predict()
        self.score()
        catalog = self.root / "changed.jsonl"
        dump(catalog, [dict(t, casefold=True) for t in self.tasks], lines=True)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.cmd(
                "prepare-requests",
                "--tasks",
                catalog,
                "--first-verdicts",
                self.saved,
                "--out",
                self.failed,
            )
        settings = read_protocol(self.saved)
        filtered = read_jsonl(self.saved)[1:]
        self.saved.unlink()
        dump(self.saved, filtered, lines=True)
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.failures()
        sidecar(self.saved).unlink()
        dump(sidecar(self.saved), manifest(self.saved, settings))
        with self.assertRaisesRegex(ValueError, "No observable failures"):
            self.failures()
        self.assertFalse(self.failed.exists())

    def test_invalid_inputs_never_generate(self):
        self.prepare()
        r = read_jsonl(self.prompts)[0]
        for i, rows in enumerate(
            (
                [r, r],
                [dict(r, hidden=[])],
                [dict(r, solution="extra")],
                [dict(r, cases_sha256="bad")],
                [dict(r, trial=0, code="x", feedback="")],
                [r, dict(r, id="different", problem="different", split="test")],
            )
        ):
            src = self.root / f"bad{i}.jsonl"
            dump(src, rows, lines=True)
            with self.assertRaises(ValueError):
                self.predict(src=src)
        for args in [
            ("--samples", 2),
            ("--greedy-first",),
            ("--batch-size", 0),
            ("--temperature", "nan"),
            ("--max-input-tokens", 3),
        ]:
            with self.assertRaises(ValueError):
                self.predict(*args)
        self.batch.assert_not_called()
        self.assertFalse(self.first.exists())
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_diagnostics_preserve_programs_and_protocol(self):
        self.prepare()
        flags = ["--profile", "fenced", "--batch-size", 2, "--max-new-tokens", 8]

        def emit(ids, seed, greedy, diagnostics=None):
            if diagnostics is not None:
                diagnostics.extend([[4, "fence"], [8, "limit"]])
            return ["print(3)", ""]

        self.batch.side_effect = emit
        baseline = self.predict(*flags)
        self.assertNotIn("diagnostics", baseline)
        out = self.root / "comparison.jsonl"
        observed = self.predict(*flags, "--diagnostics", target=out)
        self.assertEqual(observed["invalid"], 2)
        self.assertEqual(
            observed["diagnostics"],
            dict(
                output_tokens=24,
                invalid_tokens=16,
                stops={"fence": 2, "limit": 2},
                invalid_by_stop={"limit": 2},
            ),
        )
        self.assertEqual(out.read_bytes(), self.first.read_bytes())
        self.assertEqual(read_protocol(out), read_protocol(self.first))

    def test_diagnostics_resume_and_tamper_detection(self):
        self.prepare()
        flags = ["--batch-size", 2, "--max-new-tokens", 5]

        def emit(ids, seed, greedy, diagnostics):
            if self.batch.call_count == 2:
                raise RuntimeError("interrupted")
            diagnostics.extend([[3, "eos"], [5, "eos"]])
            return ["print(1)", "```python\nincomplete"]

        self.batch.side_effect = emit
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.predict(*flags, "--diagnostics")
        saved = Path(str(self.first) + ".partial") / "0.json"
        original = saved.read_text()
        with self.assertRaisesRegex(ValueError, "matching input"):
            self.predict(*flags, "--resume")
        for changed in ([[2, "eos"], [5, "eos"]], [[3, "eos"]], None):
            saved.write_text(json.dumps(dict(json.loads(original), stops=changed)))
            with self.assertRaises(ValueError):
                self.predict(*flags, "--resume", "--diagnostics")
        saved.write_text(original)
        self.assertNotIn("incomplete", original)
        result = self.predict(*flags, "--resume", "--diagnostics")
        self.assertEqual(result["reused_batches"], 1)
        self.assertEqual(
            result["diagnostics"],
            dict(output_tokens=16, invalid_tokens=10, stops={"eos": 4}, invalid_by_stop={"eos": 2}),
        )

    def test_diagnostics_reject_inconsistent_stops(self):
        from codeforge.completion_stats import check

        for value in (
            False,
            ["5", "limit"],
            [True, "eos"],
            [0, "eos"],
            [5, "other"],
            [1, "limit"],
            [6, "eos"],
            [1, "unknown"],
            [4, "fence"],
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                check([value], 1, "default", 5)
        check([[5, "eos"], [5, "fence"], [5, "limit"], [1, "other"]], 4, "qwen35-direct", 5)

    def test_termination_ignores_padding_and_explicit_stops_win_ties(self):
        from codeforge.completion_stats import termination

        self.assertEqual(termination([3, 7, 7, 7], 0, (7,), 4), [2, "eos"])
        self.assertEqual(termination([3, 4, 7, 7], 2, (7,), 4), [2, "fence"])
        self.assertEqual(termination([3, 4, 7], 3, (6, 7), 3), [3, "eos"])
        self.assertEqual(termination([3, 4, 5], 0, (6, 7), 3), [3, "limit"])
        self.assertEqual(termination([3], 0, (6, 7), 3), [1, "other"])

    def test_interruption_preserves_batching_seeds_and_rejects_damage(self):
        self.prepare()
        self.batch.side_effect = [["print(2)", ""], RuntimeError("interrupted")]
        flags = ["--batch-size", 2, "--seed", 7]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.predict(*flags)
        expected_call = self.batch.call_args
        self.assertFalse(self.first.exists())
        self.assertFalse(sidecar(self.first).exists())
        saved = Path(str(self.first) + ".partial") / "0.json"
        original = saved.read_text()
        saved.write_text(json.dumps(dict(json.loads(original), answers=["poison", ""])))
        with self.assertRaisesRegex(ValueError, "Corrupted prediction"):
            self.predict(*flags, "--resume")
        saved.write_text(original)
        for settings in [("--batch-size", 3, "--seed", 7), ("--seed", 8, "--batch-size", 2)]:
            with self.assertRaisesRegex(ValueError, "matching input"):
                self.predict(*settings, "--resume")
        self.batch.side_effect = None
        self.batch.return_value = ["print(5)", "```python\nbad"]
        result = self.predict(*flags, "--resume")
        self.assertEqual(self.batch.call_count, 3)
        self.assertEqual(self.batch.call_args, expected_call)
        self.assertEqual(result["invalid"], 2)
        self.assertEqual(
            [r["first"] for r in read_jsonl(self.first)], ["print(2)", "", "print(5)", ""]
        )
        self.assertFalse(saved.parent.exists())
        with self.assertRaises(FileExistsError):
            self.predict(*flags)

    @patch("codeforge.prediction_workers.os.cpu_count", return_value=4)
    def test_replica_count_changes_assignment_only(self, _cpu_count):
        from codeforge.prediction_workers import _generate, assign

        self.prepare()
        seen = []

        def serial(args, model, decode, work):
            groups = assign(work, args.devices, args.max_new_tokens)
            self.assertEqual(len(groups), min(args.devices, len(work)))
            seen.append(
                sorted(
                    (part, tokens, seed, greedy)
                    for group in groups
                    for _, part, tokens, seed, greedy in group
                )
            )
            for group in reversed(groups):
                for item in reversed(group):
                    _generate(model, item)

        self.batch.side_effect = lambda seq, seed, greedy: [
            f"print({seed + i})" for i in range(len(seq))
        ]
        flags = ["--batch-size", 2, "--temperature", 0.7, "--samples", 3, "--greedy-first"]
        other = self.root / "other.jsonl"
        with patch("codeforge.prediction_workers.generate", side_effect=serial):
            self.predict(*flags)
            self.predict(*flags, "--devices", 3, target=other)
            self.assertEqual(seen[0], seen[1])
            self.assertEqual(self.first.read_bytes(), other.read_bytes())
            meta = read_protocol(other)
            self.assertEqual(meta["first_decode"]["batch"].pop("devices"), 3)
            self.assertEqual(meta, read_protocol(self.first))
            self.score()
            self.failures()
            self.predict("--devices", 4, "--batch-size", 1, src=self.failed, target=self.retry)
            self.assertEqual(len(read_jsonl(self.retry)), 3)
            self.assertEqual(read_protocol(self.retry)["retry_decode"]["batch"]["devices"], 4)
        for invalid in (True, -1, 1, "2", 1.1):
            meta["first_decode"]["batch"]["devices"] = invalid
            with self.assertRaises(ValueError):
                manifest(other, meta)

    def test_invalid_parallel_requests_fail_before_loading(self):
        self.prepare()
        with patch("codeforge.prediction_workers.os.cpu_count", return_value=1):
            for value in ("0", "-1", "2"):
                with self.assertRaises(ValueError):
                    self.predict("--devices", value)
        nested = patch.dict("os.environ", WORLD_SIZE="2")
        with nested, self.assertRaisesRegex(ValueError, "torchrun"):
            self.predict("--devices", 2)
        self.encode.assert_not_called()
        self.assertFalse(self.first.exists())

    @patch("codeforge.prediction_workers.os.cpu_count", return_value=2)
    def test_parallel_checkpoint_does_not_relabel_the_device_count(self, _cpu_count):
        self.prepare()
        with (
            patch("codeforge.prediction_workers.generate", side_effect=RuntimeError("interrupted")),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            self.predict("--devices", 2)
        with self.assertRaisesRegex(ValueError, "matching input"):
            self.predict("--resume")
        self.assertFalse(self.first.exists())
        # One batch left. The parent can finish without loading an idle replica.
        with patch("codeforge.prediction_workers._replica") as other:
            self.assertEqual(self.predict("--devices", 2, "--resume")["trials"], 4)
            other.assert_not_called()
        self.assertEqual(self.batch.call_count, 1)

    def test_partition_retains_complete_batches(self):
        from codeforge.prediction_workers import assign

        work = [(i, [i], [[1] * size], 23 + i, False) for i, size in enumerate([10, 20, 60, 30])]
        groups = assign(work, 2, 10)
        self.assertEqual([[item[0] for item in g] for g in groups], [[2, 0], [3, 1]])
        self.assertEqual(assign([], 3, 10), [[]])
        self.assertEqual(assign(work, 1, 10), [work])

    def test_padded_token_limit_and_trial_order(self):
        jobs = [dict(id=str(i), trial=i % 2) for i in range(7)]
        lengths = [4, 7, 5, 4, 3, 5, 8]
        batches = list(_batches(jobs, [list(range(n)) for n in lengths], 4, 12))
        self.assertEqual(batches, [[4, 0], [2], [6], [3, 5], [1]])
