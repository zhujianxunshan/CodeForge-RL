import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from codeforge.cli import configure
from codeforge.io import case_digest, dump, load_tasks, read_jsonl
from codeforge.pipeline import collect, frozen_jobs, run_stage
from codeforge.prompts import extract
from codeforge.protocol import sidecar

TASK = {
    "id": "a",
    "problem": "Print two.",
    "split": "train",
    "public": [{"input": "", "output": "2"}],
    "hidden": [{"input": "never show", "output": "2"}],
}
GOOD = {"public_ok": True, "feedback": "", "status": "pass"}
BAD = {"public_ok": False, "feedback": "Expected 2", "status": "wrong_answer"}
HIDDEN = {"public_ok": True, "feedback": "", "status": "wrong_answer"}


class CollectionTests(unittest.TestCase):
    def test_full_retry_output_matches_sparse_retries(self):
        rows = [
            collect(TASK, dict(trial=i, first="print(1)"), Mock(return_value=v))
            for i, v in enumerate((BAD, HIDDEN, GOOD))
        ]
        full = [collect(TASK, row, generate=Mock(return_value="print(2)")) for row in rows]
        tasks = {"a": TASK}
        self.assertEqual(frozen_jobs(tasks, rows, full), frozen_jobs(tasks, rows, full[:1]))
        with self.assertRaises(ValueError):
            frozen_jobs(tasks, rows, [full[0], dict(full[1], first="other")])

    def test_frozen_mask_and_hash(self):
        first = collect(TASK, {"trial": 1, "first": "bad"}, Mock(return_value=BAD))
        hidden = collect(TASK, {"trial": 2, "first": "bad"}, Mock(return_value=HIDDEN))
        retry = {"id": "a", "trial": 1, "repair": "good"}
        tasks = {"a": TASK}
        for failures, retries in (
            ([first], []),
            ([first], [retry, retry]),
            ([hidden], [dict(retry, trial=2)]),
            ([first], [dict(retry, first="other")]),
            ([first], [dict(retry, repair=None)]),
            ([first], [retry, dict(retry, trial=99)]),
            ([dict(first, cases_sha256=case_digest(dict(TASK, casefold=True)))], [retry]),
        ):
            with self.assertRaises(ValueError):
                frozen_jobs(tasks, failures, retries)
        self.assertEqual(frozen_jobs(tasks, [first], [dict(retry, repair="")])[0]["repair"], "")

    def test_hidden_or_invalid_cannot_trigger_a_repair(self):
        for code, verdict in (("print(2)", GOOD), ("print(1)", HIDDEN), ("", BAD)):
            judge = Mock(return_value=verdict)
            generate = Mock()
            row = collect(TASK, {"trial": 0, "first": code}, judge, generate)
            self.assertIsNone(row["repair"])
            generate.assert_not_called()
            if not code:
                judge.assert_not_called()
                self.assertEqual(row["first"]["status"], "invalid")

    def test_one_repair_uses_only_public_feedback(self):
        generate = Mock(side_effect=["print(1)", "```python\nprint(2)\n```"])
        row = collect(TASK, {"trial": 7}, Mock(side_effect=[BAD, GOOD]), generate)
        first, repair = generate.call_args_list
        self.assertNotIn("never show", str(generate.call_args_list))
        self.assertNotIn("print(1)", first.args[0])
        self.assertIn("print(1)", repair.args[0])
        self.assertIn(BAD["feedback"], repair.args[0])
        self.assertNotEqual(first.args[1], repair.args[1])
        self.assertEqual(row["repair"]["status"], "pass")
        self.assertNotIn("hidden", row)

    def test_cannot_retry_hidden_only_failure(self):
        with self.assertRaisesRegex(ValueError, "public failure"):
            collect(TASK, {"first": "bad", "repair": "good", "trial": 0}, Mock(return_value=HIDDEN))

    def test_resample_uses_first_prompt_with_independent_seed(self):
        generate = Mock(side_effect=["print(1)", "print(2)"])
        row = collect(
            TASK, {"trial": 7}, Mock(side_effect=[BAD, GOOD]), generate, strategy="resample"
        )
        first, retry = generate.call_args_list
        self.assertEqual(first.args[0], retry.args[0])
        self.assertNotEqual(first.args[1], retry.args[1])
        self.assertEqual(row["retry_strategy"], "resample")
        replay = Mock(return_value="print(3)")
        raw = collect(TASK, row, generate=replay, strategy="repair")
        self.assertIn("print(1)", replay.call_args.args[0])
        self.assertEqual(replay.call_args.args[1], retry.args[1])
        self.assertEqual(raw["retry_strategy"], "repair")
        raw["retry_strategy"] = "resample"
        judged = collect(TASK, raw, judge=Mock(side_effect=[BAD, BAD]))
        self.assertEqual(judged["retry_strategy"], "resample")

    def test_rewrite_excludes_the_failed_submission(self):
        for profile in ("default", "coder-3b"):
            generate = Mock(side_effect=["print(32347)", "print(2)"])
            result = collect(
                TASK,
                {"trial": 0},
                Mock(side_effect=[BAD, GOOD]),
                generate,
                profile=profile,
                strategy="rewrite",
            )
            second = generate.call_args_list[-1].args[0]
            self.assertIn(TASK["problem"], second)
            self.assertIn(BAD["feedback"], second)
            self.assertNotIn("print(32347)", second)
            self.assertNotIn("never show", second)
            self.assertEqual(result["retry_strategy"], "rewrite")

    def test_extraction(self):
        self.assertEqual(extract("```py\nprint(2)\n```"), "print(2)")
        for body in (
            "\0",
            "",
            "```python\ncode",
            "```\nx\n```\n```\ny\n```",
            "explanation\n```\nx\n```",
            "x" * 131073,
        ):
            with self.subTest(body=body[:40]), self.assertRaises(ValueError):
                extract(body)


class StageTests(unittest.TestCase):
    @patch("codeforge.pipeline.DockerJudge")
    def test_freeze_judges_only_repairs(self, docker):
        path = self.root / "frozen.jsonl"
        rows = [
            collect(TASK, {"trial": i, "first": "source"}, Mock(return_value=v))
            for i, v in enumerate((BAD, GOOD, HIDDEN))
        ]
        dump(path, rows, lines=True)
        dump(self.src, [{"id": "a", "trial": 0, "repair": "correct"}], lines=True)
        docker.return_value.return_value = GOOD
        docker.return_value.image = "test-image"
        self.stage("judge", "--first-verdicts", str(path))
        out = read_jsonl(self.out)
        self.assertEqual([r["first"] for r in rows], [r["first"] for r in out])
        self.assertEqual(docker.return_value.call_count, 1)
        self.assertEqual(docker.return_value.call_args.args[1], "correct")
        self.assertEqual(out[0]["repair"]["status"], "pass")
        self.assertIsNone(out[2]["repair"])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.catalog = self.root / "tasks.jsonl"
        self.model = self.root / "model"
        self.model.mkdir()
        self.out = self.root / "output.jsonl"
        self.partial = self.root / "output.jsonl.partial"
        self.src = self.root / "input.jsonl"
        self.parser = configure()
        dump(self.catalog, [TASK, dict(TASK, id="b", problem="Print 2.", split="dev")], lines=True)

    def stage(self, command, *extra):
        args = [command, "--tasks", str(self.catalog), "--out", str(self.out)]
        if command != "judge":
            args += ["--model", str(self.model), "--device", "cpu"]
        if command in ("judge", "repair"):
            args += ["--input", str(self.src)]
        return run_stage(self.parser.parse_args([*args, *extra]))

    @patch("codeforge.generation.load_generator")
    def test_split_seeds_and_exclusive_output(self, load):
        load.return_value.return_value = "print(2)"
        self.stage("generate", "--split", "train", "--samples", "2")
        rows = read_jsonl(self.out)
        self.assertEqual([(r["id"], r["trial"]) for r in rows], [("a", 0), ("a", 1)])
        self.assertNotEqual(*[c.args[1] for c in load.return_value.call_args_list])
        self.assertFalse(self.partial.exists())
        with self.assertRaises(FileExistsError):
            self.stage("generate")
        self.assertEqual(load.call_count, 1)

    @patch("codeforge.generation.load_generator")
    def test_resume_only_reclaims_its_own_metadata_link(self, load):
        load.return_value.return_value = "print(2)"
        link = os.link

        def stop(source, target):
            if target == self.out:
                raise KeyboardInterrupt
            link(source, target)

        with (
            patch("codeforge.pipeline.os.link", side_effect=stop),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.stage("generate")
        meta = sidecar(self.out)
        self.assertTrue(meta.samefile(self.partial / "complete.meta.json"))
        with self.assertRaisesRegex(ValueError, "matching input"):
            self.stage("generate", "--resume", "--seed", "4")
        self.assertTrue(meta.exists())
        meta.unlink()
        meta.write_text("different run")
        with self.assertRaisesRegex(ValueError, "Unrecognized metadata"):
            self.stage("generate", "--resume")
        self.assertEqual(meta.read_text(), "different run")
        meta.unlink()
        link(self.partial / "complete.meta.json", meta)
        self.stage("generate", "--resume")
        self.assertEqual(load.return_value.call_count, 2)
        self.assertFalse(self.partial.exists())

    @patch("codeforge.generation.load_generator")
    def test_startup_error_does_not_reserve_the_output(self, load):
        load.side_effect = RuntimeError("missing training dependencies")
        with self.assertRaisesRegex(RuntimeError, "missing training"):
            self.stage("generate")
        self.assertFalse(self.partial.exists())
        self.assertFalse(self.out.exists())

    @patch("codeforge.generation.load_generator")
    def test_interruption_resume_and_seed_guard(self, load):
        load.return_value.side_effect = ["print(0)", RuntimeError("interrupted"), "print(1)"]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.stage("generate")
        self.assertFalse(self.out.exists())
        self.assertTrue((self.partial / "0.json").is_file())
        with self.assertRaisesRegex(ValueError, "matching input"):
            self.stage("generate", "--resume", "--seed", "5")
        self.stage("generate", "--resume")
        calls = load.return_value.call_args_list
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1], calls[2])
        self.assertEqual([r["first"] for r in read_jsonl(self.out)], ["print(0)", "print(1)"])
        self.assertFalse(self.partial.exists())

    @patch("codeforge.generation.load_generator")
    def test_resume_detects_tampering_and_new_weights(self, load):
        load.return_value.side_effect = ["print(0)", RuntimeError("stop")]
        with self.assertRaisesRegex(RuntimeError, "stop"):
            self.stage("generate")
        path = self.partial / "0.json"
        data = json.loads(path.read_text())
        data["row"]["first"] = "print('changed')"
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Corrupted checkpoint"):
            self.stage("generate", "--resume")
        (self.model / "model.safetensors").write_bytes(b"fixture")
        with self.assertRaisesRegex(ValueError, "matching input"):
            self.stage("generate", "--resume")

    @patch("codeforge.pipeline.DockerJudge")
    def test_worker_order_and_bad_candidates(self, judge):
        judge.return_value.image = "fake"
        judge.return_value.return_value = GOOD
        records = [{"id": "b", "trial": i, "first": f"print({i})"} for i in (3, 1, 2)]
        dump(self.src, records, lines=True)
        self.stage("judge", "--workers", "2")
        self.assertEqual([r["trial"] for r in read_jsonl(self.out)], [3, 1, 2])
        self.out.unlink()
        for extra in (
            {"id": "unknown"},
            {"split": "train"},
            {"repair": {}},
            {"cases_sha256": "0" * 64},
            {"trial": True},
        ):
            self.src.unlink()
            dump(self.src, [dict(records[0], **extra)], lines=True)
            with self.assertRaises(ValueError):
                self.stage("judge")
        self.assertEqual(judge.return_value.call_count, 3)

    @patch("codeforge.generation.load_generator")
    @patch("codeforge.pipeline.DockerJudge")
    def test_docker_failure_precedes_model_loading(self, judge, load):
        judge.return_value.preflight.side_effect = RuntimeError("no daemon")
        with self.assertRaisesRegex(RuntimeError, "no daemon"):
            self.stage("run")
        load.assert_not_called()
        self.assertFalse(self.partial.exists())

    @patch("codeforge.generation.load_generator")
    def test_repair_keeps_the_first_program_fixed(self, load):
        rows = [
            {
                "id": "a",
                "trial": 0,
                "first": dict(BAD, code="print(1)"),
                "repair": dict(GOOD, code="print(2)"),
            },
            {"id": "b", "trial": 0, "first": dict(HIDDEN, code="print(3)")},
        ]
        dump(self.src, rows, lines=True)
        with self.assertRaisesRegex(ValueError, "--replace-repairs"):
            self.stage("repair")
        load.return_value.return_value = "print(1+1)"
        self.stage("repair", "--replace-repairs")
        out = read_jsonl(self.out)
        self.assertEqual(out[0]["first"], "print(1)")
        self.assertEqual(out[0]["repair"], "print(1+1)")
        self.assertIsNone(out[1]["repair"])
        self.assertEqual(load.return_value.call_count, 1)

    def test_catalog_checks(self):
        for rows in (
            [TASK, TASK],
            [dict(TASK, hidden=[])],
            [dict(TASK, hidden=TASK["public"])],
            [dict(TASK, public=[*TASK["public"], {"input": "", "output": "0"}])],
            [TASK, dict(TASK, id="other", problem="Print  two. ", split="test")],
        ):
            self.catalog.unlink()
            dump(self.catalog, rows, lines=True)
            with self.assertRaises(ValueError):
                load_tasks(self.catalog)
