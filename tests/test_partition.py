"""Exercise source-group reservations and the training-only boundary."""

import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from codeforge import partition
from codeforge.cli import main
from codeforge.io import case_digest, digest, dump, load_tasks, read_jsonl
from codeforge.protocol import file_hash


def item(number):
    text = [
        "Read a triangle and report its largest interior angle.",
        "Convert a number of days to hours.",
        "How many characters are present?",
        "Print the leftmost item of the last row.",
        "Count the vowels in a word.",
        "Reverse the order of the input lines.",
        "Collect the two smallest values.",
        "Repeat a single digit three times.",
    ][number]
    return {
        "id": f"task-{number}",
        "split": "train",
        "problem": text,
        "public": [{"input": str(number), "output": str(number + 1)}],
        "hidden": [{"input": str(number + 30), "output": str(number + 31)}],
    }


def together():
    tasks = [item(i) for i in range(8)]
    # A and B share a source. B and C share normalized text. C and D share tests.
    tasks[2]["problem"] = "   " + tasks[1]["problem"].upper() + "\n"
    tasks[3]["public"], tasks[3]["hidden"] = tasks[2]["hidden"], tasks[2]["public"]
    groups = {row["id"]: f"source-{max(1, i)}" for i, row in enumerate(tasks)}
    return tasks, groups


class GroupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tasks, self.groups = together()
        self.catalog = self.root / "all.jsonl"
        self.mapping = self.root / "map.json"
        self.out = self.root / "out"

    def launch(self, options, ok=True):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = main(
                ["split-tasks", "--tasks", str(self.catalog), "--out", str(self.out), *options]
            )
        if ok:
            self.assertEqual(result, 0, stderr.getvalue())
            return json.loads(stdout.getvalue())
        self.assertEqual(result, 1, stdout.getvalue())
        return stderr.getvalue()

    def test_sources_and_transitive_duplicates_cannot_cross_splits(self):
        dump(self.catalog, self.tasks, lines=True)
        dump(self.mapping, {k: {"group": v, "source": "venue"} for k, v in self.groups.items()})
        args = ["--groups", str(self.mapping), "--test-groups", "2", "--dev-groups", "1"]
        result = self.launch(args)
        self.assertEqual(result["initial_groups"], 7)
        self.assertEqual(result["components"], 5)
        self.assertEqual(result["largest_component"], 4)
        self.assertEqual(result["groups"], {"test": 2, "dev": 1, "train": 2})
        self.assertEqual(result["cross_group_matches"]["same_cases"], 1)
        self.assertEqual(result["cross_group_matches"]["same_text"], 1)
        output = {t["id"]: t for name in result["files"] for t in load_tasks(self.out / name)}
        self.assertEqual(len(output), len(self.tasks))
        self.assertEqual(len({output[t["id"]]["split"] for t in self.tasks[:4]}), 1)
        for t in self.tasks:
            saved = output[t["id"]]
            self.assertEqual(case_digest(t), case_digest(saved))
            self.assertEqual(dict(saved, split="train"), t)
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o700)
        self.assertEqual(result, json.loads((self.out / "summary.json").read_text()))
        for name, h in result["files"].items():
            self.assertEqual(file_hash(self.out / name), h)
        for secret in ("task-0", "source-1", self.tasks[1]["problem"]):
            self.assertNotIn(secret, json.dumps(result))
        self.assertIn("fresh", self.launch(args, False))
        self.assertEqual(file_hash(self.catalog), result["catalog_sha256"])

    def test_reference_binding_reorders_labels_and_preserves_private_text(self):
        catalog = [item(i) for i in range(6)]
        dump(self.catalog, catalog, lines=True)
        refs = [
            dict(
                id=t["id"],
                trial=0,
                cases_sha256=case_digest(t),
                first="unverified candidate " + t["id"],
            )
            for t in catalog
        ]
        source = self.root / "references.jsonl"
        flags = [
            "--by-task",
            "--dev-groups",
            "1",
            "--test-groups",
            "2",
            "--references",
            str(source),
        ]
        for wrong in (
            refs[1:],
            refs + [refs[0]],
            [{**refs[0], "cases_sha256": refs[1]["cases_sha256"]}, *refs[1:]],
            [{**refs[0], "trial": False}, *refs[1:]],
            [{**refs[0], "first": {"status": "pass"}}, *refs[1:]],
            [{**refs[0], "extra": "unwanted"}, *refs[1:]],
            [{**refs[0], "id": ["wrong"]}, *refs[1:]],
        ):
            dump(source, wrong, lines=True)
            self.assertNotIn("unverified candidate", self.launch(flags, False))
            self.assertFalse(self.out.exists())
            source.unlink()
        dump(source, reversed(refs), lines=True)
        summary = self.launch(flags)
        self.assertEqual(summary["references_sha256"], file_hash(source))
        self.assertNotIn("unverified candidate", json.dumps(summary))
        for split in ("train", "dev", "test"):
            rows = load_tasks(self.out / f"{split}.jsonl")
            labels = read_jsonl(self.out / f"{split}-references.jsonl")
            self.assertEqual([t["id"] for t in rows], [r["id"] for r in labels])
            self.assertTrue(all(row in refs for row in labels))
        self.assertEqual(len(summary["files"]), 6)

    def test_order_independence(self):
        records, info = partition.partition(
            self.tasks, self.groups, test=2, dev=2, seed="x", threshold=80
        )
        expected = {t["id"]: t["split"] for v in records.values() for t in v}
        self.assertEqual(info["membership_sha256"], digest(expected))
        for seed in range(20):
            shuffled = self.tasks[:]
            random.Random(seed).shuffle(shuffled)
            others, summary = partition.partition(
                shuffled, self.groups, test=2, dev=2, seed="x", threshold=80
            )
            self.assertEqual(info, summary)
            self.assertEqual(expected, {t["id"]: t["split"] for v in others.values() for t in v})

    def test_by_task_explicit_fallback_and_seed(self):
        rows = [item(i) for i in range(8)]
        dump(self.catalog, rows, lines=True)
        result = self.launch(["--by-task", "--test-groups", "2", "--seed", "held"])
        self.assertEqual(result["tasks"], {"train": 6, "test": 2})
        self.assertIsNone(result["group_map_sha256"])
        expected = sorted((t["id"] for t in rows), key=lambda name: digest(["held", name]))
        self.assertEqual(set(expected[:2]), {t["id"] for t in load_tasks(self.out / "test.jsonl")})
        self.assertFalse((self.out / "dev.jsonl").exists())

    def test_near_match_threshold(self):
        t = [item(i) for i in range(3)]
        t[1]["problem"] = t[0]["problem"] + "!"
        names = {r["id"]: r["id"] for r in t}
        for level, count in ((95, 2), (100, 3)):
            _, info = partition.partition(t, names, test=0, dev=1, seed="s", threshold=level)
            self.assertEqual(info["components"], count)

    def test_missing_extra_duplicate_or_mistyped_group_fields_fail(self):
        dump(self.catalog, self.tasks, lines=True)
        for bad in (
            {"task-1": "a"},
            dict(self.groups, extra="a"),
            {**self.groups, "task-2": {"group": None}},
            {**self.groups, "task-2": " space "},
            [],
        ):
            self.mapping.write_text(json.dumps(bad))
            self.launch(["--test-groups", "1", "--groups", str(self.mapping)], False)
            self.assertFalse(self.out.exists())
        self.mapping.write_text('{"key":"foo","key":"bar"}')
        self.assertIn(
            "Repeated", self.launch(["--groups", str(self.mapping), "--dev-groups", "1"], False)
        )

    def test_dev_test_reassignment_and_unusable_counts_fail_before_writing(self):
        dump(self.catalog, self.tasks, lines=True)
        for args in (
            [],
            ["--dev-groups", "-1"],
            ["--test-groups", "99"],
            ["--test-groups", "1", "--min-percent", "0"],
        ):
            self.launch(["--by-task", *args], False)
            self.assertFalse(self.out.exists())
        self.catalog.unlink()
        dump(self.catalog, [dict(item(0), split="dev"), item(1)], lines=True)
        self.assertIn("unused train", self.launch(["--by-task", "--dev-groups", "1"], False))
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
