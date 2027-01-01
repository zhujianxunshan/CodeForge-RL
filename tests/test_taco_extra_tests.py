"""No model outputs or dataset code are executed."""

import importlib.util
import json
import unittest
from pathlib import Path

from codeforge.io import digest


def example(name):
    path = Path(__file__).resolve().parents[1] / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


recipe = example("taco_extra_tests")
training = example("taco_training")


def row():
    return {
        "source": "codeforces",
        "url": "https://codeforces.com/problemset/problem/600/B",
        "starter_code": "",
        "input_output": json.dumps(
            {
                "inputs": [f"{i:06d}\n" for i in range(32)],
                "outputs": [str(i + 1) for i in range(32)],
            }
        ),
        "picture_num": 0,
        "solutions": json.dumps(["print(1 + int(input()))"]),
        "question": "Read an integer and return its successor in ordinary decimal notation. "
        "Leading zeroes may occur in the input. Print only the answer.",
    }


class ReserveTests(unittest.TestCase):
    def setUp(self):
        self.row = row()
        self.stream = [(2, 5, self.row)]
        self.task = dict(training.parse(self.row, 2, 5)[0], split="test")

    def test_limit_and_determinism(self):
        output, stats = recipe.extend(self.stream, [self.task], set(), training.parse)
        self.assertEqual(
            (output, stats), recipe.extend(self.stream, [self.task], set(), training.parse)
        )
        self.assertEqual(len(output), 1)
        self.assertEqual(output[0]["public"], [])
        self.assertEqual(len(output[0]["hidden"]), 12)
        self.assertEqual(stats["histogram"], {"12": 1})
        self.assertFalse(stats["execution_verified"])
        initial = self.task["public"] + self.task["hidden"]
        self.assertEqual(len(initial), 6)
        self.assertTrue(all(case not in initial for case in output[0]["hidden"]))

    def test_whitespace_conflicts_statement_and_prior_inputs(self):
        old = self.task["hidden"][0]["input"].strip()
        pairs = {
            "inputs": [
                "12 34",
                "12\n34",
                " 12 34 ",
                "an integer",
                "12345 678909",
                old,
                "Q42\n",
                " Q42",
            ],
            "outputs": ["one", "two", "one", "x", "y", "x", "abc\n", "abc "],
        }
        blocked = {digest("12345 678909")}
        self.assertEqual(
            recipe.reserve(self.task, pairs, blocked), [{"input": "Q42\n", "output": "abc\n"}]
        )
        self.assertEqual(
            recipe.protect([dict(self.task, hidden=[{"input": "12345   678909"}])]), blocked
        )
        with self.assertRaises(ValueError):
            recipe.reserve(self.task, dict(pairs, outputs=[]), blocked)

    def test_changed_split_catalog_and_missing_row(self):
        for task in [dict(self.task, split="train"), dict(self.task, problem="Another problem")]:
            with self.assertRaises(ValueError):
                recipe.extend(self.stream, [task], set(), training.parse)
        with self.assertRaisesRegex(ValueError, "no matching row"):
            recipe.extend([], [self.task], set(), training.parse)

    def test_unchanged_multiline_cases_and_size_limits(self):
        inputs = ["a\nbb\n", "x" * 4096, "b", "z\x00z", " \n"]
        cases = {"inputs": inputs, "outputs": ["1\n", "1", "k" * 2048, "1", "1"]}
        self.assertEqual(
            recipe.reserve(self.task, cases, set()), [{"input": "a\nbb\n", "output": "1\n"}]
        )

    def test_empty_reserve(self):
        task = dict(
            self.task,
            problem=self.task["problem"] + " ".join(json.loads(self.row["input_output"])["inputs"]),
        )
        with self.assertRaisesRegex(ValueError, "No new inputs"):
            recipe.extend(self.stream, [task], set(), lambda *a: (task,))


if __name__ == "__main__":
    unittest.main()
