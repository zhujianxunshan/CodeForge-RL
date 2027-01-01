"""Imported training labels need to be checked without running candidates on the host."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codeforge.cli import configure, dispatch
from codeforge.io import case_digest, dump, read_jsonl

ITEM = dict(id="echo", problem="Echo the input", split="train")
TASK = dict(
    ITEM,
    public=[dict(input="a\n", output="a\n")],
    hidden=[dict(input="b\n", output="b\n")],
)
TARGET = "print(input())"
ERROR = "print(2)"
SFT = dict(
    ITEM,
    kind="repair",
    target=TARGET,
    code=ERROR,
    feedback="untrusted feedback",
    unrelated="private",
)
DPO = dict(ITEM, kind="first", target=TARGET, rejected=ERROR)
IMAGE = "sha256:" + "8" * 64


class VerifyTrainingData(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tasks = self.root / "tasks.jsonl"
        self.out = self.root / "checked"
        dump(self.tasks, [TASK], lines=True)

    def command(self, *flags, **pools):
        args = ["verify-data", "--tasks", str(self.tasks), "--image", IMAGE, "--out", str(self.out)]
        for method, rows in pools.items():
            path = self.root / (method + ".jsonl")
            if not path.exists():
                dump(path, rows, lines=True)
            args.extend(["--" + method, str(path)])
        return dispatch(configure().parse_args([*args, *flags]))

    @staticmethod
    def verdict(task, code):
        if code == TARGET:
            return dict(status="pass", public_ok=True, feedback="")
        if code == ERROR:
            return dict(status="wrong_answer", public_ok=False, feedback="new public evidence")
        if code == "print('a')":
            return dict(status="wrong_answer", public_ok=True, feedback="")
        return dict(status="timeout", public_ok=False, feedback="timeout")

    def test_dry_run_checks_catalog_and_avoids_docker(self):
        with patch("codeforge.judge.DockerJudge.preflight") as preflight:
            result = self.command("--dry-run", sft=[SFT], dpo=[DPO])
        preflight.assert_not_called()
        self.assertEqual(result["unique_programs"], 2)
        self.assertEqual(result["missing_case_hashes"], 2)
        self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.command("--dry-run")
        with self.assertRaisesRegex(ValueError, "workers"):
            self.command("--dry-run", "--workers", "0", sft=[SFT])

    @patch("codeforge.judge.DockerJudge.preflight")
    def test_dual_negative_verification_requires_both_failure_types(self, unused):
        rows = [
            dict(DPO, rejected_alt="while True: pass"),
            dict(DPO, rejected_alt="print('a')"),
        ]
        with self.assertRaisesRegex(ValueError, "requires a --dpo"):
            self.command("--dry-run", "--paired-negatives", sft=[SFT])
        with self.assertRaisesRegex(ValueError, "rejected_alt"):
            self.command("--dry-run", dpo=rows)
        with patch("codeforge.judge.DockerJudge.__call__", side_effect=self.verdict) as judge:
            report = self.command("--paired-negatives", dpo=rows)
            self.assertEqual(judge.call_count, 4)
            self.assertEqual(self.command("--paired-negatives", "--resume", dpo=rows), report)
            self.assertEqual(judge.call_count, 4)
        self.assertEqual(report["pools"]["dpo"]["reasons"], {"rejected_alt_wrong_answer": 1})
        verified = read_jsonl(self.out / "verified/dpo.jsonl")
        self.assertEqual(verified, [dict(rows[0], cases_sha256=case_digest(TASK))])

    def test_rejects_bad_splits_and_stale_test_digests(self):
        with self.assertRaisesRegex(ValueError, "test cases"):
            self.command("--dry-run", dpo=[dict(DPO, cases_sha256="7" * 64)])
        with self.assertRaisesRegex(ValueError, "split=train"):
            self.command("--dry-run", sft=[dict(SFT, split="dev")])

    @patch("codeforge.judge.DockerJudge.preflight")
    def test_rejudge_deduplicates_refreshes_and_excludes_unstable_examples(self, unused):
        sources = dict(
            sft=[SFT, dict(SFT, code="print('a')"), dict(SFT, target="print('a')")],
            dpo=[
                DPO,
                dict(DPO, rejected="print('a')"),
                dict(DPO, rejected="while True: pass"),
                dict(DPO, target=ERROR, rejected=TARGET),
            ],
            grpo=[dict(SFT, code="while True: pass")],
        )
        with patch("codeforge.judge.DockerJudge.__call__", side_effect=self.verdict) as judge:
            report = self.command(**sources)
            self.assertEqual(judge.call_count, 4)
            self.assertEqual(self.command("--resume", **sources), report)
            self.assertEqual(judge.call_count, 4)
        self.assertEqual(report["pools"]["sft"]["kept"], 1)
        self.assertEqual(report["pools"]["dpo"]["kept"], 2)
        self.assertEqual(report["pools"]["grpo"]["kept"], 0)
        self.assertEqual(report["pools"]["dpo"]["reasons"]["rejected_timeout"], 1)
        root = self.out / "verified"
        examples = read_jsonl(root / "sft.jsonl")
        self.assertEqual(examples[0]["feedback"], "new public evidence")
        self.assertEqual(examples[0]["cases_sha256"], case_digest(TASK))
        self.assertNotIn("unrelated", examples[0])
        self.assertNotIn("feedback", read_jsonl(root / "dpo.jsonl")[1])
        self.assertNotIn(TARGET, json.dumps(report))
        with self.assertRaisesRegex(ValueError, "Cannot resume"):
            self.command("--resume", "--timeout", "4", **sources)
        (root / "sft.jsonl").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "outputs have changed"):
            self.command("--resume", **sources)

    @patch("codeforge.judge.DockerJudge.preflight")
    def test_journal_resumes_interrupted_scoring(self, unused):
        with (
            patch(
                "codeforge.judge.DockerJudge.__call__",
                side_effect=[self.verdict(TASK, ERROR), RuntimeError("interrupted")],
            ),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            self.command(sft=[SFT])
        self.assertFalse((self.out / "verified").exists())
        with patch("codeforge.judge.DockerJudge.__call__", side_effect=self.verdict) as judge:
            summary = self.command("--resume", sft=[SFT])
        self.assertEqual(summary["pools"]["sft"]["kept"], 1)
        self.assertEqual(judge.call_count, 1)

    def test_first_answer_grpo_prompt_needs_no_candidate(self):
        sources = {"grpo": [dict(ITEM, kind="first", private="unrelated")]}
        with patch("codeforge.judge.DockerJudge.preflight") as preflight:
            result = self.command(**sources)
        preflight.assert_not_called()
        self.assertEqual(result["unique_programs"], 0)
        self.assertEqual(result["pools"]["grpo"]["kept"], 1)
        self.assertNotIn("private", read_jsonl(self.out / "verified/grpo.jsonl")[0])
