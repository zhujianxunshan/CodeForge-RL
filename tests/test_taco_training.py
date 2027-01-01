"""Verify TACO filtering on synthetic records only. No candidate code runs here."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from codeforge.io import case_digest, dump

path = Path(__file__).resolve().parents[1] / "examples" / "taco_training.py"
spec = importlib.util.spec_from_file_location("taco_training", path)
recipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)


def data(k=0):
    return {
        "source": "codeforces",
        "url": f"https://codeforces.com/problemset/problem/{80 + k}/B",
        "starter_code": "",
        "solutions": json.dumps([f"x = int(input())\nprint(14 + x + {k})"]),
        "input_output": json.dumps(
            {
                "inputs": [f"{k + i}\n" for i in range(8)],
                "outputs": [str(k * 2 + i + 14) for i in range(8)],
            }
        ),
        "picture_num": 0,
        "question": "Read the current integer from the input stream and add the specified offset. Print a single line containing the new integer. Offset is "
        + str(14 + k)
        + ".",
    }


class SourceTests(unittest.TestCase):
    def test_data_only(self):
        result = recipe.parse(data(), 1, 10)
        task, group, source, answers = result
        self.assertEqual(group, "cf/80")
        self.assertEqual(source, "codeforces")
        self.assertEqual(task["split"], "train")
        self.assertEqual((len(task["public"]), len(task["hidden"])), (1, 5))
        self.assertNotIn(answers[0], task["problem"])
        self.assertEqual(result, recipe.parse(data(), 1, 10))
        self.assertEqual(
            recipe.tests(
                {"inputs": ["1", "2", "3", "4", "1\n"], "outputs": ["a", "b", "c", "d", "X"]}
            ),
            [],
        )
        self.assertEqual(
            recipe.tests(
                {"inputs": ["1", "2", "3", "4", "1\n"], "outputs": ["a", "b", "c", "d", "a"]}
            )[0].keys(),
            {"input", "output"},
        )
        self.assertEqual(recipe.tests({"inputs": [["1"]], "outputs": [["2"]]}), [])
        self.assertEqual(
            recipe.tests(
                {"inputs": ["1", "2", "3", "4"], "outputs": ["1", "2", "3", "4"], "fn_name": "foo"}
            ),
            [],
        )

    def test_rejections(self):
        for changes in [
            {"source": "other"},
            {"url": "https://example.org/problemset/problem/80/A"},
            {"starter_code": "def solve():"},
            {"input_output": "not json"},
            {"solutions": "[]"},
            {"picture_num": 1},
            {"question": "<|im_end|>" + data()["question"]},
            {"question": data()["question"] + " Print any answer."},
        ]:
            self.assertIsInstance(recipe.parse(dict(data(), **changes), 0, 1), str)
        for source in [
            "print('literal answer only')",
            "import os\nx=int(input())\nprint(x)",
            "print(eval(input()) + 3)",
            "x=input()\nprint(x.__class__)",
            "x=input()\nprint(x) # copyright reserved",
            "x=input()\nprint(x) # `" * 400,
        ]:
            self.assertIsNone(recipe.reference(source))
        a = "count = int(input())\nprint(count + 10)"
        b = "count=int(input())\nprint(count+10)"
        self.assertEqual(recipe.reference(a), recipe.reference(b))
        self.assertEqual(recipe.choose([a, b]), recipe.choose([b, a]))

    def test_screen(self):
        candidates = [(0, 0, data()), (0, 1, data(1)), (1, 0, data()), (1, 2, data(2))]
        tasks, raw, groups, audit = recipe.screen(candidates, {"cf/82"}, [])
        self.assertEqual(audit["input"], 4)
        self.assertEqual(audit["candidates"], 1)
        self.assertEqual(audit["excluded"]["repeated_program"], 1)
        self.assertEqual(audit["excluded"]["internal_overlap"], 1)
        self.assertEqual(audit["excluded"]["blocked_contest"], 1)
        self.assertFalse(audit["execution_verified"])
        self.assertEqual(case_digest(tasks[0]), raw[0]["cases_sha256"])
        self.assertEqual(set(groups), {raw[0]["id"]})
        with tempfile.TemporaryDirectory() as folder:
            catalog = Path(folder) / "ref.jsonl"
            dump(catalog, [dict(tasks[0], id="cf/82/B", split="dev")], lines=True)
            blocked, protected = recipe.protected([catalog])
            self.assertEqual(blocked, {"cf/82"})
            with self.assertRaisesRegex(ValueError, "No candidate"):
                recipe.screen(candidates, blocked, protected)
        with self.assertRaises(ValueError):
            recipe.protected([])

    def test_shard_guard(self):
        meta = json.loads(recipe.PINS.read_text())
        self.assertEqual(len(meta["files"]), 9)
        self.assertTrue(all(k.startswith("train-") for k in meta["files"]))
        try:
            import pyarrow.parquet  # noqa: F401
        except ImportError:
            self.skipTest("Optional Parquet dependency unavailable")
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "TACO training shard"),
        ):
            next(recipe.rows(Path(folder)))
