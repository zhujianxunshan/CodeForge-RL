import json
import tempfile
import unittest
from pathlib import Path

from codeforge.catalog import import_contests
from codeforge.io import dump, load_tasks

EXAMPLE = {
    "name": "original-double",
    "description": "Read an integer and print twice its value.",
    "public_tests": {"input": ["1\n"], "output": ["2\n"]},
    "private_tests": {"input": ["1\n", "3\n"], "output": ["2", "6\n"]},
    "generated_tests": [{"input": "0\n", "output": "0\n"}],
    "solutions": {"solution": ["do not copy"]},
    "incorrect_solutions": {"solution": ["do not copy"]},
}


class CatalogTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "tasks.jsonl"

    def source(self, *rows, name="input"):
        path = self.root / f"{name}.jsonl"
        dump(path, rows, lines=True)
        return path

    def test_conversion_excludes_submissions_and_repeated_tests(self):
        sources = {"train": self.source(EXAMPLE)}
        summary = import_contests(sources, self.out)
        self.assertEqual(summary["tasks"], {"train": 1})
        (task,) = load_tasks(self.out)
        self.assertEqual(task["hidden"], [{"input": "3\n", "output": "6\n"}])
        self.assertNotIn("do not copy", json.dumps(task))
        with self.assertRaises(FileExistsError):
            import_contests(sources, self.out)

    def test_generated_tests_are_opt_in(self):
        sources = {"dev": self.source(dict(EXAMPLE, private_tests=[]))}
        with self.assertRaisesRegex(ValueError, "no_distinct_hidden"):
            import_contests(sources, self.out)
        self.assertFalse(self.out.exists())
        import_contests(sources, self.out, include_generated=True)
        (task,) = load_tasks(self.out)
        self.assertEqual(task["split"], "dev")
        self.assertEqual(task["hidden"], EXAMPLE["generated_tests"])

    def test_skip_counters_and_usable_limit(self):
        rows = [
            dict(EXAMPLE, public_tests=[]),
            dict(EXAMPLE, private_tests=[{"input": "1\n", "output": "8"}]),
            dict(EXAMPLE, private_tests=[{"input": "3", "output": "x" * 65537}]),
            EXAMPLE,
            EXAMPLE,
        ]
        summary = import_contests({"train": self.source(*rows)}, self.out, limit=1)
        self.assertEqual(
            summary["skipped"],
            {"no_public_cases": 1, "conflicting_outputs": 1, "oversized_case": 1},
        )
        self.assertEqual(len(load_tasks(self.out)), 1)

    def test_leakage_and_malformed_sources_do_not_publish_partial_files(self):
        base = self.source(EXAMPLE)
        for i, bad in enumerate(
            [
                EXAMPLE,
                dict(EXAMPLE, name="changed"),
                dict(EXAMPLE, public_tests={"input": [""], "output": []}),
            ]
        ):
            sources = {"train": base, "test": self.source(bad, name=str(i))}
            with self.assertRaises(ValueError):
                import_contests(sources, self.out)
            self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError, "--limit"):
            import_contests({"train": base}, self.out, limit=0)
        with self.assertRaisesRegex(ValueError, "--train"):
            import_contests({}, self.out)
