"""Only evaluate the built-in reference algorithms here. No model or generated code."""

import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from codeforge.io import digest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
with patch.object(sys, "path", [str(EXAMPLES), *sys.path]), patch.dict(sys.modules):
    from paired_specs import crosscheck, solutions
    from paired_specs.catalog import TOPICS, generate, sample, statement


class PairedSpecifications(unittest.TestCase):
    def test_frozen_tasks_match_formats_and_answers(self):
        full = generate()
        self.assertEqual(
            digest(full), "0cbdde9db5a72af1ce05447507860a786a1a48e2ee7af7edd62e6c5f68b365ae"
        )
        self.assertEqual(len(full), 64)
        lookup = {t["id"]: t for t in full}
        self.assertEqual(len(TOPICS), 4)
        for topic, names in TOPICS.items():
            self.assertEqual(len(names), 8)
            for name in names:
                first, second = [lookup[f"spec/{topic}/{name}/{i}"] for i in (0, 1)]
                self.assertNotEqual(first["problem"], second["problem"])
                self.assertEqual(first["public"], second["public"])
                self.assertEqual(
                    [c["input"] for c in first["hidden"]], [c["input"] for c in second["hidden"]]
                )
                self.assertEqual(sum(x != y for x, y in zip(first["hidden"], second["hidden"])), 8)
                for version, task in enumerate((first, second)):
                    self.assertEqual(
                        task["problem"], statement(topic, name, version, task["public"])
                    )
                    self.assertEqual(len(task["public"]), 2)
                    self.assertEqual(len(task["hidden"]), 16)
                    for case in task["public"] + task["hidden"]:
                        lines = case["input"].splitlines()
                        if topic in ("sequence", "parameter"):
                            n, *k = map(int, lines[0].split())
                            numbers = tuple(map(int, lines[1].split()))
                            self.assertEqual(n, len(numbers))
                            self.assertEqual(len(k), int(topic == "parameter"))
                            self.assertTrue(all(0 <= x <= 9 for x in numbers))
                            self.assertTrue(all(1 <= x <= 9 for x in k))
                            args = (numbers, *k)
                        elif topic == "grid":
                            n, m = map(int, lines[0].split())
                            self.assertTrue(3 <= n <= 6 and 3 <= m <= 6)
                            self.assertEqual(n, len(lines) - 1)
                            self.assertTrue(
                                all(len(x) == m and set(x) <= set(".#") for x in lines[1:])
                            )
                            args = (lines[1:],)
                        else:
                            self.assertEqual(len(lines), 1)
                            self.assertTrue(
                                set(lines[0]) <= set("()" if name == "brackets" else "abc")
                            )
                            n = len(lines[0])
                            args = (lines[0],)
                        self.assertTrue(3 <= n <= 12)
                        for checker in (solutions, crosscheck):
                            self.assertEqual(
                                case["output"],
                                str(getattr(checker, topic)(name, *args)[version]) + "\n",
                            )

    def test_additional_inputs(self):
        for topic, names in TOPICS.items():
            for name in names:
                rng = random.Random("stress-v1/" + name)
                for _ in range(30):
                    args, _ = sample(topic, name, rng)
                    self.assertEqual(
                        getattr(solutions, topic)(name, *args),
                        getattr(crosscheck, topic)(name, *args),
                        msg=name,
                    )

    def test_boundary_conditions(self):
        self.assertEqual(solutions.sequence("picking", [9, 0, 9]), (18, 9))
        self.assertEqual(solutions.sequence("runner", [2, 2, 2]), (2, -1))
        self.assertEqual(solutions.parameter("jumps", [9, 5, 6], 1), (11, 6))
        self.assertEqual(solutions.parameter("windows", [0, 0, 1], 1), (3, 6))
        self.assertEqual(solutions.string("brackets", "())(()"), (2, 4))
        self.assertEqual(solutions.string("deletion", "abbacca"), (3, 0))
        self.assertEqual(solutions.grid("fence", ["###", "#.#", "###"]), (16, 12))
        self.assertEqual(solutions.grid("routes", ["...", "...", "..."]), (0, 6))
        self.assertEqual(solutions.grid("routes", ["#..", "...", "..."]), (6, 6))
