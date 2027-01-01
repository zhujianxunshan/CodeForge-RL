"""Only private, pinned wrong-answer judgments may replace an existing training negative."""

import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codeforge.cli import configure, dispatch
from codeforge.io import case_digest, digest, dump, read_jsonl
from codeforge.mutations import build

GOOD = 's = "0 < 1"\n# 1 or 0\nn = int(input())\nprint(n + 1 if n >= 0 else 2)'
BAD = "print(42)"


def task(uid):
    return dict(
        id=uid,
        split="train",
        problem=f"Demo {uid}",
        public=[dict(input="2", output="3")],
        hidden=[dict(input="12345678", output="12345679")],
    )


def pair(uid):
    rec = task(uid)
    return dict(
        id=uid,
        split="train",
        kind="first",
        problem=rec["problem"],
        cases_sha256=case_digest(rec),
        target=GOOD,
        rejected=BAD,
    )


def verdict(uid, code, status, trial=0):
    p = pair(uid)
    return dict(
        id=uid,
        problem=p["problem"],
        split="train",
        cases_sha256=p["cases_sha256"],
        trial=trial,
        first=dict(
            code=code,
            status=status,
            public_ok=status == "pass",
            feedback="" if status == "pass" else "secret-trace",
        ),
    )


class TestMutations(unittest.TestCase):
    def setUp(self):
        self.tasks = [task("a"), task("b")]
        self.pairs = [pair("a"), pair("b")]
        self.refs = [verdict(k, GOOD, "pass") for k in "ab"]
        self.bad = [verdict(k, BAD, "wrong_answer") for k in "ab"]
        self.streams = [self.refs, self.bad]
        self.requests, self.stats = build(self.tasks, self.pairs, self.streams)
        self.results = [
            verdict(r["id"], r["first"], "wrong_answer", r["trial"]) for r in self.requests
        ]

    def test_one_edit_and_repeatable_requests(self):
        self.assertEqual(self.stats["candidates"], 6)
        self.assertEqual(self.stats["candidates_sha256"], digest(self.requests))
        self.assertEqual(self.requests, build(self.tasks[::-1], self.pairs, self.streams[::-1])[0])
        for row in self.requests:
            text = row["first"]
            self.assertTrue(text.startswith('s = "0 < 1"\n# 1 or 0\n'))
            self.assertNotEqual(ast.dump(ast.parse(text)), ast.dump(ast.parse(GOOD)))
            self.assertEqual(set(row), {"id", "trial", "first", "cases_sha256"})
            self.assertNotIn("12345678", json.dumps(row))

    def test_first_wrong_and_fallback_preserve_order(self):
        states = ["pass", "wrong_answer", "wrong_answer", "timeout", "runtime_error", "pass"]
        responses = [
            verdict(r["id"], r["first"], v, r["trial"]) for r, v in zip(self.requests, states)
        ]
        rows, meta = build(self.tasks, self.pairs, self.streams, judged=responses[::-1])
        self.assertEqual(rows[0], dict(self.pairs[0], rejected=self.requests[1]["first"]))
        self.assertEqual(rows[1], self.pairs[1])
        self.assertEqual(meta["changed"], 1)
        self.assertEqual(meta["rows_sha256"], digest(rows))
        self.assertEqual(meta["outcomes"]["pass"], 2)
        self.assertFalse(meta["execution_verified"])
        self.assertNotIn("secret-trace", json.dumps(rows))

    def test_missing_repeated_extra_or_modified_verdict_rejected(self):
        src = self.results
        for wrong in [
            src[:-1],
            src + src[:1],
            src + [dict(src[0], trial=100)],
            [dict(src[0], first=dict(src[0]["first"], code=BAD))] + src[1:],
            [dict(src[0], cases_sha256="bad")] + src[1:],
        ]:
            with self.assertRaises(ValueError):
                build(self.tasks, self.pairs, self.streams, judged=wrong)
        with self.assertRaises(ValueError):
            build(self.tasks, self.pairs, self.streams, judged=src, limit=1)

    def test_requires_exact_consistent_evidence(self):
        for streams in [
            [self.bad],
            [self.refs],
            [self.bad, [verdict(k, GOOD + "\n", "pass") for k in "ab"]],
            [*self.streams, [verdict("a", GOOD + "\n", "wrong_answer")]],
            [*self.streams, [verdict("a", BAD, "pass")]],
            [*self.streams, [dict(self.refs[0], split="test")]],
        ]:
            with self.assertRaises(ValueError):
                build(self.tasks, self.pairs, streams)

    def test_forbids_unrelated_or_unsafe_input_shapes(self):
        for values in (
            dict(kind="repair"),
            dict(split="dev"),
            dict(rejected=GOOD),
            dict(problem="Other"),
            dict(cases_sha256=None),
            dict(target=None),
            dict(extra=True),
        ):
            with self.assertRaises(ValueError):
                build(self.tasks, [dict(self.pairs[0], **values)], self.streams)
        for pairs in ([], self.pairs * 2):
            with self.assertRaises(ValueError):
                build(self.tasks, pairs, self.streams)
        for limit in [True, 9, 0, 1.5]:
            with self.assertRaises(ValueError):
                build(self.tasks, self.pairs, self.streams, limit=limit)

    def test_unusable_and_previously_seen_edits_do_not_count(self):
        for source in ["print('1 + 0')", "print(1)"]:
            extra = [verdict("a", source, "pass")]
            streams = [extra, self.bad, [verdict("a", "print( 0 )", "pass")]]
            with self.assertRaisesRegex(ValueError, "No eligible"):
                build(self.tasks, [dict(self.pairs[0], target=source)], streams)

    def test_preserves_non_ascii_fstrings_and_formatting(self):
        source = '标签 = "α"\nprint(f"{2+1}", 0)\n'
        data, _ = build(
            self.tasks, [dict(pair("a"), target=source)], [[verdict("a", source, "pass")], self.bad]
        )
        self.assertEqual([r["first"] for r in data], [source.replace(", 0)", ", 1)")])

    def test_cli_no_execution_and_no_overwrite(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("subprocess.Popen", side_effect=AssertionError),
        ):
            root = Path(folder)
            args = ["mutate-pairs"]
            for name, data in [
                ("tasks", self.tasks),
                ("pairs", self.pairs),
                ("evidence", self.refs),
                ("evidence", self.bad),
            ]:
                file = root / f"{len(args)}.jsonl"
                dump(file, data, lines=True)
                args += ["--" + name, str(file)]
            for phase, rows in [("candidates", self.requests), ("pairs", self.pairs)]:
                if phase == "pairs":
                    dump(root / "judged", self.results, lines=True)
                    args += ["--judged", str(root / "judged")]
                dest = root / phase
                cfg = configure().parse_args(args + ["--out", str(dest)])
                stats = dispatch(cfg)
                self.assertEqual(stats["stage"], phase)
                self.assertEqual(len(read_jsonl(dest)), len(rows))
                self.assertEqual(dest.stat().st_mode & 0o777, 0o600)
                with self.assertRaises(FileExistsError):
                    dispatch(cfg)
