import io
import json
import os
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from codeforge.cli import main
from codeforge.io import dump
from codeforge.overlap import _comparison, _grams, _matches, _Task


def task(name, split, text, n=0):
    return {
        "id": name,
        "split": split,
        "problem": text,
        "public": [{"input": f"input-{n}", "output": "exemplar"}],
        "hidden": [{"input": f"private-{n}", "output": "secret"}],
    }


class OverlapTest(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.root = Path(home.name)
        self.out = self.root / "private" / "summary.json"

    def files(self, *parts):
        fields = []
        for n, rows in enumerate(parts):
            path = self.root / f"part{n}.jsonl"
            dump(path, rows, lines=True)
            fields.extend(("--tasks", str(path)))
        return fields

    def invoke(self, args, *options, expected=0, out=None):
        out = out or self.out
        with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
            code = main(["audit-overlap", *args, "--out", str(out), *options])
        self.assertEqual(code, expected, stderr.getvalue())
        return stdout.getvalue() + stderr.getvalue()

    def test_unicode_cross_split_collisions_and_private_output(self):
        a = task("training-identity", "train", "ＦＯＯ   统计\n字符 Straße", 1)
        b = task("dev-identity", "dev", "foo 统计 字符 STRASSE", 2)
        c = task("training-identity", "test", "Other question", 2)
        c["public"], c["hidden"] = c["hidden"], c["public"]
        args = self.files([c, a], [b])
        output = self.invoke(args)
        raw = self.out.read_text()
        for private in ("training-identity", "dev-identity", "secret", "private-", "字符", "Other"):
            self.assertNotIn(private, raw + output)
        if os.name == "posix":
            self.assertEqual(self.out.stat().st_mode & 0o777, 0o600)
        results = json.loads(raw)
        self.assertEqual(results["tasks"], {"train": 1, "dev": 1, "test": 1})
        self.assertEqual(results["pairs_flagged"], 3)
        pairs = results["comparisons"]
        self.assertEqual(pairs["train_dev"]["reasons"]["same_text"], 1)
        self.assertEqual(pairs["train_dev"]["reasons"]["similar_text"], 1)
        self.assertEqual(pairs["train_test"]["reasons"]["same_id"], 1)
        self.assertEqual(pairs["dev_test"]["reasons"]["same_cases"], 1)
        self.assertNotIn("examples", pairs["train_dev"])

    def test_diagnostic_gate_and_bounded_examples(self):
        training = [task(f"task-{i}", "train", "秘密", 2) for i in range(4)]
        evaluation = task("eval", "test", "秘密", 2)
        args = self.files(training, [evaluation])
        output = self.invoke(args, "--fail-on-match", "--examples", "1", expected=1)
        self.assertIn("Flagged 4", output)
        self.assertNotIn("task-", output)
        original = self.out.read_bytes()
        self.assertNotIn("秘密".encode(), original)
        item = json.loads(original)["comparisons"]["train_test"]
        self.assertEqual((item["left_flagged"], item["right_flagged"]), (4, 1))
        self.assertEqual(item["pairs_flagged"], 4)
        self.assertEqual(len(item["examples"]), 1)
        self.assertEqual(item["examples"][0]["right"], "eval")
        self.assertIn(item["examples"][0]["left"], {r["id"] for r in training})
        self.invoke(args, expected=1)
        self.assertEqual(original, self.out.read_bytes())
        other = self.root / "other.json"
        self.invoke(args[2:] + args[:2], "--examples", "1", out=other)
        self.assertEqual(other.read_bytes(), original)

    def test_exact_cutoff_and_test_pairs_do_not_depend_on_judge_options(self):
        a = task("a", "train", "abcdefgh", 1)
        b = task("b", "test", "abcdefghi", 2)
        b["public"] = []
        args = self.files([a, b])
        self.invoke(args, "--min-percent", "80")
        report = json.loads(self.out.read_bytes())
        self.assertEqual(report["pairs_flagged"], 1)
        self.assertEqual(report["comparisons"]["train_test"]["reasons"]["same_text"], 0)
        other = self.root / "other.json"
        self.invoke(args, "--min-percent", "81", "--fail-on-match", out=other)
        self.assertEqual(json.loads(other.read_bytes())["pairs_flagged"], 0)
        c = dict(a, id="c", split="dev", casefold=True, output_kib=80, problem="unrelated")
        third = self.root / "other2.json"
        self.invoke(self.files_other(a, c), out=third)
        counts = json.loads(third.read_bytes())["comparisons"]["train_dev"]["reasons"]
        self.assertEqual(counts["same_cases"], 1)
        self.assertEqual(counts["similar_text"], 0)

    def files_other(self, *rows):
        path = self.root / "additional.jsonl"
        dump(path, rows, lines=True)
        return ["--tasks", str(path)]

    def test_invalid_records_never_create_partial_report(self):
        a = task("id-not-for-output", "train", "statement")
        b = task("b", "dev", "question")
        files = self.files([a], [b], [], [dict(b, id="id-not-for-output", hidden=[])])
        for flags in (
            files[:2],
            files[:4] + files[:2],
            files[:6],
            files,
            files[:2] + files[6:],
            files[:4] + ["--examples", "-1"],
            files[:4] + ["--examples", "1001"],
            files[:4] + ["--min-percent", "0"],
            files[:4] + ["--min-percent", "101"],
        ):
            with self.subTest(flags=flags):
                self.assertNotIn("id-not-for-output", self.invoke(flags, expected=1))
                self.assertFalse(self.out.exists())

    def test_prefix_candidates_match_exhaustive_intersections(self):
        rng = random.Random(93)
        texts = ["A", "B", "中", "aaaaaaaa", "aaaaaaaaaaaaaaaaa"]
        for _ in range(16):
            base = "".join(rng.choices("01234中文é！", k=rng.randrange(6, 74)))
            texts += [base, base[:-1], base + "abcd", base[:8] + "9" + base[9:]]

        def catalog(indices):
            return [_Task(str(i), texts[i], str(i % 19)) for i in indices]

        a = catalog(range(0, len(texts), 2))
        b = catalog(range(1, len(texts)))
        for threshold in (1, 35, 50, 64, 79, 80, 90, 99, 100):
            exact = {
                (x.name, y.name)
                for x in a
                for y in b
                if x.name == y.name
                or x.suite == y.suite
                or 100 * len(_grams(x.text) & _grams(y.text))
                >= threshold * len(_grams(x.text) | _grams(y.text))
            }
            matches = list(_matches(a, b, threshold))
            self.assertEqual({(x, y) for x, y, *_ in matches}, exact)
            self.assertEqual(len(exact), len(matches))
            self.assertEqual(_comparison(b, a, threshold, 0)["pairs_flagged"], len(exact))

    def test_unordered_matches_once_with_exact_scores_and_full_reason_sets(self):
        rng = random.Random(312)
        base = "A catalogue with overlapping statements. "
        docs = [
            _Task(str(i), (base + str(i % 7)) * rng.randint(1, 3), str(i % 17)) for i in range(25)
        ] + [_Task("different", "短", "3"), _Task("unequal", base * 60, "18")]
        for threshold in (1, 41, 60, 80, 90, 99, 100):
            actual = list(_matches(docs, docs, threshold, unordered=True))
            expected = {}
            for i, left in enumerate(docs):
                for right in docs[i + 1 :]:
                    a, b = _grams(left.text), _grams(right.text)
                    common, total = len(a & b), len(a | b)
                    reasons = []
                    if left.suite == right.suite:
                        reasons.append("same_cases")
                    if left.text == right.text:
                        reasons.append("same_text")
                    if 100 * common >= threshold * total:
                        reasons.append("similar_text")
                    if reasons:
                        expected[left.name, right.name] = (common / total, reasons)
            self.assertEqual(len(expected), len(actual))
            self.assertEqual(expected, {(a, b): (s, r) for a, b, s, r in actual})
        with self.assertRaisesRegex(ValueError, "single catalog"):
            list(_matches(docs, list(docs), 60, unordered=True))
