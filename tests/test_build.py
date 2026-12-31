import json
import unittest

from codeforge.build import build


def attempt(code, status="pass", public=None):
    if public is None:
        public = status == "pass"
    return {
        "code": code,
        "status": status,
        "public_ok": public,
        "feedback": "" if public else "Wrong answer on the public example",
    }


def trial(number, first, repair=None, task="a", split="train"):
    return {
        "id": task,
        "problem": f"Problem {task}",
        "split": split,
        "trial": number,
        "first": first,
        "repair": repair,
    }


class BuildTests(unittest.TestCase):
    def test_mixed_samples_and_cap(self):
        rows = [
            trial(0, attempt("print(2)")),
            trial(1, attempt("print(4)", "wrong_answer"), attempt("print(2)")),
            trial(2, attempt("print(1+1)")),
            trial(3, attempt("print(3+1)", "wrong_answer"), attempt("print(2)")),
        ]
        out = build(rows)
        self.assertEqual([s["kind"] for s in out["sft"]], ["first", "repair"] * 2)
        self.assertEqual([s["trial"] for s in out["grpo"]], [1, 3])
        self.assertEqual([(d["trial"], d["rejected_trial"]) for d in out["dpo"]], [(0, 1), (2, 3)])
        self.assertEqual(out, build(reversed(rows)))
        self.assertEqual(
            {k: len(v) for k, v in build(rows, per_task=1).items()},
            {"sft": 1, "dpo": 1, "grpo": 1, "review": 0},
        )

    def test_nontraining_trials_and_extra_fields_never_emitted(self):
        rows = [trial(0, attempt("print(0)"), task=s, split=s) for s in ("dev", "test", "train")]
        rows[2]["hidden"] = ["private value"]
        rows[2]["first"]["secret"] = "private value"
        out = build(rows)
        self.assertEqual(
            out["sft"],
            [
                {
                    "id": "train",
                    "problem": "Problem train",
                    "split": "train",
                    "trial": 0,
                    "target": "print(0)",
                    "kind": "first",
                }
            ],
        )
        self.assertNotIn("private value", json.dumps(out))
        self.assertFalse(out["review"])

    def test_ambiguous_identity_or_split_is_an_error(self):
        row = trial(0, attempt("print(1)"))
        for other in (
            row,
            dict(row, split="test"),
            dict(row, problem="Changed"),
            dict(row, split="dev", id="q", problem="  Problem  a\n"),
            dict(row, split="oops"),
        ):
            with self.subTest(other=other), self.assertRaises(ValueError):
                build([row, other])

    def test_hidden_negative_prioritized_but_feedback_excluded(self):
        neg = attempt("print(0)", "wrong_answer", public=True)
        neg["hidden_details"] = "do not leak this"
        out = build(
            [
                trial(0, attempt("print(1)")),
                trial(1, attempt("print(3)", "wrong_answer")),
                trial(2, neg),
            ]
        )
        self.assertEqual(out["dpo"][0]["rejected"], "print(0)")
        self.assertEqual([s["code"] for s in out["grpo"]], ["print(3)"])
        self.assertEqual(len(out["sft"]), 1)
        self.assertNotIn("do not leak this", json.dumps(out))

    def test_hidden_feedback_and_unobservable_retries_rejected(self):
        neg = attempt("print(0)", "wrong_answer", public=True)
        with self.assertRaises(ValueError):
            build([trial(0, dict(neg, feedback="hidden output"))])
        with self.assertRaises(ValueError):
            build([trial(0, neg, attempt("print(4)"))])

    def test_skip_oversized_or_excessive_token_sources(self):
        for code in ("print(1) #" + "x" * 131072, "print(1)\n" * 1500):
            out = build([trial(0, attempt(code))])
            self.assertFalse(out["sft"])
            self.assertTrue(out["review"])

    def test_ast_dedup_conflict_and_repeated_failure(self):
        out = build(
            [
                trial(0, attempt("print(1)")),
                trial(1, attempt("print( 1 ) # same program")),
                trial(2, attempt("print(2)", "wrong_answer")),
                trial(3, attempt("print(2)\n", "wrong_answer"), attempt("print(1)")),
                trial(4, attempt("print(3)")),
                trial(5, attempt("print(3)", "wrong_answer")),
            ]
        )
        self.assertEqual([s["trial"] for s in out["sft"]], [0, 3])
        self.assertEqual([s["trial"] for s in out["grpo"]], [2])
        self.assertEqual(len(out["dpo"]), 1)
        self.assertNotIn("print(3)", json.dumps(out))

    def test_unsolved_tasks_and_invalid_programs(self):
        rows = [
            trial(0, attempt("if", "runtime_error")),
            trial(1, attempt("", "invalid")),
            trial(2, attempt("while True: pass", "timeout")),
            trial(3, attempt("print(0)", "output_limit")),
            trial(4, attempt("print(2)", "runtime_error")),
            trial(0, attempt("print(3)"), task="b"),
            trial(0, attempt("print(4)", "wrong_answer"), task="c", split="test"),
        ]
        out = build(rows)
        self.assertFalse(out["dpo"])
        self.assertEqual([s["trial"] for s in out["grpo"]], [2, 3, 4])
        self.assertEqual([r["id"] for r in out["review"]], ["a"])
        self.assertEqual(out["review"][0]["first_statuses"]["runtime_error"], 2)
        self.assertEqual(out["review"][0]["reason"], "no_verified_solution")

    def test_repair_only_success_does_not_create_first_preference(self):
        out = build([trial(0, attempt("print(2)", "wrong_answer"), attempt("print(1)"))])
        self.assertFalse(out["dpo"])
        self.assertFalse(out["review"])
        self.assertEqual([s["kind"] for s in out["sft"]], ["repair"])

    def test_independent_retry_is_never_used_as_repair_supervision(self):
        row = trial(0, attempt("print(2)", "wrong_answer"), attempt("print(1)"))
        out = build([dict(row, retry_strategy="resample")])
        self.assertEqual([len(out[k]) for k in ("sft", "dpo", "grpo", "review")], [0, 0, 1, 1])
        with self.assertRaisesRegex(ValueError, "strategy"):
            build([dict(row, retry_strategy="unknown")])

    def test_token_ratio_and_non_answer_failures(self):
        rows = [
            trial(0, attempt("print(2)")),
            trial(1, attempt("print(2+1)", "wrong_answer")),
            trial(2, attempt("print(3)", "runtime_error")),
        ]
        self.assertFalse(build(rows)["dpo"])
        (pair,) = build(rows, max_ratio=1.5)["dpo"]
        self.assertEqual((pair["target_tokens"], pair["rejected_tokens"]), (4, 6))
        self.assertEqual(pair["rejected_trial"], 1)

    def test_invalid_limits(self):
        for ratio in (True, 0.99, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                build([], max_ratio=ratio)
        for cap in (True, 0, 1.5):
            with self.assertRaises(ValueError):
                build([], per_task=cap)
