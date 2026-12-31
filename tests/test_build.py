import json
import tempfile
import unittest
from pathlib import Path

from codeforge.build import build, describe_pools, write_pools
from codeforge.pairs import contextual_pairs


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
    def test_observed_negatives_match_counterfactual_copies(self):
        a = attempt("print(0)", "wrong_answer")
        retry = attempt("print(1+2)", "wrong_answer", public=True)
        rows = [trial(7, a, retry), trial(2, attempt("print(4)"))]
        copied = build(rows, dpo_context="copy", max_ratio=2)["dpo"][0]
        actual = build(rows[::-1], dpo_context="observed", max_ratio=2)["dpo"][0]
        for pair in (copied, actual):
            self.assertEqual(pair["code"], a["code"])
            self.assertEqual(pair["feedback"], a["feedback"])
            self.assertEqual(pair["kind"], "repair")
            self.assertEqual(pair["target"], "print(4)")
            self.assertEqual(pair["rejected_trial"], 7)
        self.assertEqual(copied["rejected"], a["code"])
        self.assertEqual(actual["rejected"], retry["code"])
        self.assertEqual(actual["rejected_turn"], "repair")
        self.assertGreater(actual["rejected_tokens"], copied["rejected_tokens"])
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "data"
            write_pools(rows, out, dpo_context="observed", max_ratio=2)
            audit = json.loads((out / "audit.json").read_text())
            self.assertEqual(audit["hidden_only_negatives"], 1)
        for setting in ("copy", "observed"):
            self.assertEqual(
                build(rows, dpo_context=setting, max_ratio=1)["dpo"][0]["kind"], "first"
            )

    def test_retries_exclude_unmatched_strategies_and_conflicting_outcomes(self):
        original = attempt("print(0)", "wrong_answer")
        changed = attempt("print(2)", "wrong_answer")
        positive = trial(1, attempt("print(1)"))
        for retry in [
            None,
            attempt("print(0) # unchanged", "wrong_answer"),
            attempt("print(2)"),
            attempt("print(2)", "runtime_error"),
        ]:
            rows = [positive, trial(0, original, retry)]
            for context in ("copy", "observed"):
                self.assertEqual(build(rows, dpo_context=context)["dpo"], build(rows)["dpo"])
        for trials in (
            [dict(trial(0, original, changed), retry_strategy="resample")],
            [trial(0, original, changed), trial(3, attempt("print(2)"))],
            [trial(0, original, changed), trial(3, attempt("print(2)", "timeout"))],
            [
                trial(0, original, changed),
                trial(3, attempt("print(0)", "wrong_answer", public=True)),
            ],
        ):
            rows = [positive, *trials]
            self.assertEqual(build(rows, dpo_context="observed")["dpo"], build(rows)["dpo"])

    def test_repair_preferences_retain_pairs_and_only_show_public_failures(self):
        rows = [trial(i, attempt(f"print({i})")) for i in range(4)] + [
            trial(i, attempt(f"print({i})", "wrong_answer", public=i == 7)) for i in range(4, 8)
        ]
        plain = build(rows)
        public = build(rows, dpo_context="public")
        mixed = build(reversed(rows), dpo_context="mixed")
        for name in ("grpo", "sft", "review"):
            self.assertEqual(plain[name], mixed[name])
            self.assertEqual(plain[name], public[name])
        self.assertEqual(len(plain["dpo"]), 4)
        for result, count in ((mixed, 1), (public, 3)):
            self.assertEqual(sum(p["kind"] == "repair" for p in result["dpo"]), count)
            for before, pair in zip(plain["dpo"], result["dpo"]):
                for k, v in before.items():
                    if k != "kind":
                        self.assertEqual(pair[k], v)
                first = rows[before["rejected_trial"]]["first"]
                if first["public_ok"]:
                    self.assertEqual(pair, before)
                if pair["kind"] == "repair":
                    self.assertFalse(first["public_ok"])
                    self.assertEqual(pair["code"], pair["rejected"])
                    self.assertEqual(pair["feedback"], first["feedback"])
        with self.assertRaisesRegex(ValueError, "dpo_context"):
            build(rows, dpo_context="all")

    def test_mixed_preference_assignment_is_task_balanced(self):
        rows = [
            trial(i, attempt(f"print({i})", "pass" if i < n else "wrong_answer"), task=task)
            for task, n in [("a", 1), ("b", 3), ("c", 5)]
            for i in range(2 * n)
        ]
        pairs = build(rows)["dpo"]
        mixed = contextual_pairs(pairs, rows, "mixed")
        self.assertEqual(sum(r["kind"] == "repair" for r in mixed), 4)
        self.assertEqual(contextual_pairs(pairs[::-1], rows[::-1], "mixed"), mixed[::-1])
        for task in ("a", "b", "c"):
            group = [r for r in mixed if r["id"] == task]
            self.assertLessEqual(abs(sum(1 if r["kind"] == "first" else -1 for r in group)), 1)

    def test_rejected_program_and_evidence_must_match(self):
        first = trial(0, attempt("print(9)", "wrong_answer"))
        second = trial(1, attempt("print(9)", "wrong_answer", public=True))
        pair = build([first, trial(2, attempt("print(3)"))])["dpo"]
        self.assertEqual(contextual_pairs(pair, [first, second], "public"), pair)
        with self.assertRaisesRegex(ValueError, "Missing first verdict"):
            contextual_pairs(pair, [trial(5, attempt("print(4)"))], "public")
        with self.assertRaisesRegex(ValueError, "first-answer training"):
            contextual_pairs([dict(pair[0], split="dev")], [first], "public")
        with self.assertRaisesRegex(ValueError, "identity"):
            contextual_pairs(pair, [dict(first, problem="A different prompt")], "public")
        with self.assertRaisesRegex(ValueError, "public failures"):
            bad = dict(second, first=dict(second["first"], feedback="private"))
            contextual_pairs(pair, [bad], "public")

    def test_first_and_repair_pools_are_filtered_before_the_cap(self):
        rows = [
            trial(0, attempt("print(2)")),
            trial(1, attempt("print(3)", "wrong_answer"), attempt("print(2)")),
            trial(2, attempt("print(1+1)")),
            trial(3, attempt("print(8)", "wrong_answer"), attempt("print(1+1)")),
        ]
        default = build(rows, per_task=2)
        for source, trials in (("mixed", [0, 1]), ("first", [0, 2]), ("repair", [1, 3])):
            pools = build(reversed(rows), per_task=2, sft_source=source)
            self.assertEqual([r["trial"] for r in pools["sft"]], trials)
            for k in ("dpo", "grpo", "review"):
                self.assertEqual(pools[k], default[k])
        with self.assertRaisesRegex(ValueError, "sft_source"):
            build(rows, sft_source="random")

    def test_saved_audit_separates_input_counts_from_selected_examples(self):
        rows = [
            trial(0, attempt("print(2)")),
            trial(1, attempt("print(3)", "wrong_answer"), attempt("print(2)")),
            trial(2, attempt("print(5)", "wrong_answer", public=True)),
            trial(3, attempt("print(4)", "wrong_answer"), attempt("print(2)")),
            trial(0, attempt("print(4)"), task="excluded-name", split="test"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "training"
            counts = write_pools(rows, path, per_task=1, sft_source="repair")
            raw = (path / "audit.json").read_text()
            audit = json.loads(raw)
            self.assertEqual(counts, audit["rows"])
            self.assertEqual(audit["sft"]["first"], 0)
            self.assertEqual(audit["sft"]["repair"], 1)
            self.assertEqual(audit["sft"]["both_tasks"], 0)
            self.assertEqual(audit["hidden_only_negatives"], 1)
            self.assertEqual(audit["input"]["train_trials"], 4)
            self.assertEqual(audit["input"]["excluded_trials"], 1)
            self.assertEqual(audit["input"]["passing_repairs"], 2)
            self.assertEqual(audit["input"]["missing_case_hashes"], 4)
            self.assertIn("repairs only", " ".join(describe_pools(audit)))
            for token in ("print(", "excluded-name", "Problem a", "Wrong answer"):
                self.assertNotIn(token, raw)
            with self.assertRaises(FileExistsError):
                write_pools(rows, path)
            empty = path / "no-eligible-sft"
            self.assertEqual(write_pools(rows[:1], empty, sft_source="repair")["sft"], 0)
            self.assertEqual((empty / "sft.jsonl").read_bytes(), b"")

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
