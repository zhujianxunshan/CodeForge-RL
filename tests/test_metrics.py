import copy
import json
import unittest

from codeforge.metrics import markdown, report


def result(status, code="print(0)", hidden=False):
    public_ok = hidden or status == "pass"
    return {
        "status": status,
        "code": code,
        "public_ok": public_ok,
        "feedback": "" if public_ok else "public feedback",
    }


def trial(problem, number, first, retry=None, split="dev"):
    return {
        "id": problem,
        "problem": "Task " + problem,
        "split": split,
        "trial": number,
        "first": first,
        "repair": retry,
    }


PASS = result("pass", "print(1)")
FAIL = result("wrong_answer")
HIDDEN = result("wrong_answer", hidden=True)


class MetricsTests(unittest.TestCase):
    def test_coverage_and_macro_weights(self):
        rows = [
            trial("a", 0, FAIL, PASS),
            trial("b", 0, FAIL, FAIL),
            trial("b", 1, FAIL, FAIL),
            trial("b", 2, PASS),
            trial("c", 0, HIDDEN),
            trial("c", 1, result("timeout")),
            trial("z", 0, PASS, split="test"),
        ]
        data = report(rows)
        self.assertEqual(list(data["splits"]), ["dev", "test"])
        m = data["splits"]["dev"]["current"]
        self.assertEqual(m["attempts"], 6)
        self.assertEqual(m["first_rate"], 1 / 6)
        self.assertEqual(m["coverage"], 1 / 3)
        self.assertEqual(m["first_timeout_rate"], 1 / 6)
        self.assertEqual(m["visible_failures"], 4)
        self.assertEqual(m["hidden_only_failures"], 1)
        self.assertEqual(m["repairs_attempted"], 3)
        self.assertEqual(m["repair_rate"], 1 / 3)
        self.assertEqual(m["repair_task_macro"], 0.5)
        self.assertEqual(m["copy_rate"], 2 / 3)
        self.assertEqual(m["final_rate"], 2 / 6)
        empty = data["splits"]["test"]["current"]
        self.assertIsNone(empty["repair_rate"])
        self.assertIsNone(empty["repair_task_macro"])
        self.assertIn("—", markdown(data))
        self.assertNotIn("public feedback", json.dumps(data))

    def test_fixed_failure_comparison(self):
        baseline = [trial("a", 0, FAIL, FAIL), trial("a", 1, PASS)]
        revised = [trial("a", 1, PASS), trial("a", 0, FAIL, PASS)]
        data = report(revised, baseline)
        delta = data["splits"]["dev"]["comparison"]
        self.assertTrue(delta["fixed_repairs"])
        self.assertEqual(delta["delta_pp"]["repair_task_macro"], 100)
        self.assertEqual(delta["delta_pp"]["first_rate"], 0)
        self.assertEqual(delta["delta_pp"]["final_rate"], 50)
        self.assertIn("+100.00 pp", markdown(data))

    def test_copy_transitions_on_fixed_repairs(self):
        from codeforge.web_report import evaluation_page

        same_pass = result("pass", "  print(0)\n")
        other = result("wrong_answer", "print(3)")
        old = [trial("a", i, FAIL, x) for i, x in enumerate((FAIL, FAIL, FAIL, PASS, other))]
        new = [trial("a", i, FAIL, x) for i, x in enumerate((PASS, other, same_pass, FAIL, FAIL))]
        data = report(list(reversed(new)), old)
        grid = data["splits"]["dev"]["comparison"]["transitions"]["repairs"]
        self.assertEqual(sum(sum(group.values()) for group in grid.values()), 5)
        self.assertEqual(
            grid["copy_failed"],
            dict(copy_failed=0, copy_passed=1, different_failed=1, different_passed=1),
        )
        self.assertEqual(grid["different_failed"]["copy_failed"], 1)
        self.assertEqual(grid["different_passed"]["copy_failed"], 1)
        for page in (markdown(data), evaluation_page(data, {})):
            self.assertIn("Check execution stability", page)
            self.assertNotIn("print(3)", page)
        self.assertNotIn("print(3)", json.dumps(data))

    def test_copy_transitions_require_same_firsts_and_repair_strategy(self):
        row = trial("a", 0, FAIL, FAIL)
        for other in (
            trial("a", 0, FAIL),
            dict(row, retry_strategy="resample"),
            trial("a", 0, result("wrong_answer", "print(3)"), PASS),
        ):
            result_data = report([row], [other])["splits"]["dev"]
            self.assertNotIn("repairs", result_data["comparison"]["transitions"])

    def test_different_firsts_flag_regressions(self):
        old = [trial("a", 0, PASS), trial("b", 0, FAIL, FAIL), trial("c", 0, PASS)]
        now = [trial("a", 0, FAIL, PASS), trial("b", 0, PASS), trial("c", 0, result("timeout"))]
        data = report(now, old)
        comp = data["splits"]["dev"]["comparison"]
        self.assertEqual(comp["lost"], ["a", "c"])
        self.assertEqual(comp["newly_solved"], ["b"])
        self.assertIn("first_rate", comp["regressions"])
        self.assertIn("first_timeout_rate", comp["regressions"])
        self.assertNotIn("final_rate", comp["regressions"])
        self.assertFalse(comp["fixed_repairs"])
        self.assertNotIn("repair_task_macro", comp["delta_pp"])
        self.assertIn("regressions", markdown(data))

    def test_feedback_and_retry_mask_must_match(self):
        rows = [trial("a", 0, FAIL, PASS), trial("b", 0, FAIL, FAIL)]
        for change in ("text", "mask"):
            other = copy.deepcopy(rows)
            if change == "text":
                other[0]["first"]["feedback"] = "different"
            else:
                other[0]["repair"] = None
            self.assertFalse(report(rows, other)["splits"]["dev"]["comparison"]["fixed_repairs"])

    def test_mismatches_are_errors(self):
        row = dict(trial("a", 0, PASS), cases_sha256="a" * 64)
        for update in (
            {"trial": 2},
            {"id": "b"},
            {"problem": "changed"},
            {"split": "test"},
            {"cases_sha256": "b" * 64},
            {"cases_sha256": None},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                report([row], [dict(row, **update)])
        with self.assertRaises(ValueError):
            report([row, row])
        with self.assertRaises(ValueError):
            report([])

    def test_resampling_is_distinct_from_repair(self):
        before = [trial("a", 0, FAIL, FAIL), trial("b", 0, FAIL, FAIL)]
        after = [dict(r, retry_strategy="resample", repair=PASS) for r in before]
        data = report(after, before, bootstrap=100)
        split = data["splits"]["dev"]
        self.assertEqual(split["current"]["retry_rate"], 1.0)
        self.assertEqual(split["current"]["repairs_attempted"], 0)
        self.assertIsNone(split["current"]["repair_rate"])
        comp = split["comparison"]
        self.assertTrue(comp["fixed_inputs"])
        self.assertFalse(comp["fixed_repairs"])
        self.assertEqual(comp["delta_pp"]["retry_task_macro"], 100.0)
        self.assertNotIn("repair_task_macro", comp["delta_pp"])
        self.assertEqual(comp["bootstrap"]["ci95_pp"]["retry_task_macro"], [100.0, 100.0])
        self.assertIn("resample", markdown(data))

    def test_bootstrap_pairs_by_whole_task(self):
        old = [trial("a", i, FAIL) for i in range(4)] + [trial("b", 0, PASS)]
        new = [trial("a", i, PASS) for i in range(4)] + [trial("b", 0, FAIL)]
        data = report(new, old, bootstrap=200, seed=13)
        self.assertEqual(data, report(new[::-1], old[::-1], bootstrap=200, seed=13))
        comparison = data["splits"]["dev"]["comparison"]
        self.assertAlmostEqual(comparison["delta_pp"]["first_rate"], 60)
        self.assertEqual(comparison["bootstrap"]["tasks"], 2)
        self.assertEqual(comparison["bootstrap"]["ci95_pp"]["first_rate"], [-100, 100])
        self.assertIn("95%", markdown(data))
        self.assertNotIn("bootstrap", report(new, old)["splits"]["dev"]["comparison"])

    def test_bootstrap_needs_pairs_and_distinct_tasks(self):
        rows = [trial("a", 0, FAIL, PASS), trial("a", 1, FAIL, PASS)]
        with self.assertRaisesRegex(ValueError, "--baseline"):
            report(rows, bootstrap=200)
        for draws in (True, -1, 99, 10001):
            with self.assertRaisesRegex(ValueError, "--bootstrap"):
                report(rows, rows, bootstrap=draws)
        comparison = report(rows, rows, bootstrap=100)["splits"]["dev"]["comparison"]
        self.assertEqual(comparison["bootstrap"]["ci95_pp"], {})
