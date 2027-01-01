"""The allocation rule changes SFT rows only. All comparisons keep identical preference rows."""

import copy
import importlib.util
import unittest
from pathlib import Path

from codeforge.io import digest

example = Path(__file__).resolve().parents[1] / "examples" / "replay_coverage.py"
spec = importlib.util.spec_from_file_location("replay_coverage", example)
recipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)


def label(name):
    return dict(
        id=name, problem=f"Return {name}.", kind="first", target=f"print({name!r})", split="train"
    )


class Allocation(unittest.TestCase):
    def setUp(self):
        self.pairs = [dict(label(i), rejected="print(-1)") for i in "aaabbcd"]
        self.candidates = [label(i) for i in "efgh"]

    def test_identical_new_tasks_and_one_per_old_task(self):
        frozen = copy.deepcopy(self.pairs)
        cols, desc = recipe.align(self.pairs, self.candidates)
        self.assertEqual(self.pairs, frozen)
        self.assertEqual(desc["inserted"], 3)
        self.assertEqual(desc["outputs"]["coverage"]["tasks"], 7)
        self.assertEqual(desc["outputs"]["coverage"]["omitted"], 0)
        self.assertEqual(desc["outputs"]["coverage"]["max_rows_per_task"], 1)
        self.assertEqual(cols["same"], [label(i) for i in "aaabbcd"])
        for name in ("random", "coverage"):
            additions = [r for r in cols[name] if r["id"] in "efgh"]
            self.assertEqual(len(additions), 3)
            self.assertEqual(digest(additions), desc["inserted_sha256"])
            self.assertEqual(sum(a != b for a, b in zip(cols["same"], cols[name])), 3)
        self.assertEqual(recipe.align(self.pairs, self.candidates[::-1]), (cols, desc))
        self.assertNotEqual(recipe.align(self.pairs, self.candidates, 0), (cols, desc))

    def test_short_pool_is_never_upweighted(self):
        cols, desc = recipe.align(self.pairs, self.candidates[:1])
        self.assertEqual(desc["inserted"], 1)
        self.assertEqual({r["id"] for r in cols["coverage"]}, set("abcde"))
        self.assertEqual(sum(r["id"] == "e" for r in cols["coverage"]), 1)

    def test_no_silent_cross_split_or_identity_conflicts(self):
        for candidates in (
            [],
            [label("b")],
            [label("f"), label("f")],
            [dict(label("f"), split="test")],
            [dict(label("f"), problem="Return b.")],
            [dict(label("f"), kind="repair")],
            [dict(label("f"), rejected="other")],
            [dict(label("f"), target=" ")],
        ):
            with self.subTest(records=candidates), self.assertRaises(ValueError):
                recipe.align(self.pairs, candidates)
        with self.assertRaisesRegex(ValueError, "No repeated"):
            recipe.align(self.pairs[:1], self.candidates)
        with self.assertRaisesRegex(ValueError, "distinct answers"):
            recipe.align([dict(self.pairs[0], rejected=label("a")["target"])], self.candidates)
