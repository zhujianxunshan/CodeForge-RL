"""Rebuild synthetic rows and check that study inputs preserve labels and test identity."""

import importlib.util
import json
import unittest
from pathlib import Path

from codeforge.io import case_digest, load_tasks, validate_tasks

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipes" / "codeforge-coder-3b"


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


external = module(RECIPE / "external_catalog.py")
transfer = module(RECIPE / "transfer_catalog.py")
verified = module(ROOT / "examples" / "verified_preferences.py")
CASES = [{"input": str(i), "output": str(2 * i)} for i in range(5)]


class SourceChecks(unittest.TestCase):
    def test_task_selects_only_the_named_cases(self):
        raw = dict(
            id="991/X",
            title="Training fixture",
            description="Double the input",
            input_format="One value",
            output_format="Its double",
            examples=CASES[:1],
            official_tests=CASES[1:],
            editorial="private",
            solutions=["ignored"],
        )
        row = external.task(raw, [0], [3, 1], 1)
        validate_tasks([row])
        self.assertEqual(row["hidden"], [CASES[4], CASES[2]])
        self.assertEqual(row["split"], "test")
        self.assertNotIn("private", json.dumps(row))
        for choices in ([], [-1], [1, 1], [4], [True]):
            with self.assertRaises(ValueError):
                external.task(raw, [0], choices, 0)

    def test_additional_tests_reference_only_new_indices(self):
        path = external.MANIFEST
        primary = json.loads(path.read_text(encoding="utf8"))
        extra = json.loads(path.with_name("extra-selection.json").read_text(encoding="utf8"))
        picks = external.additional_indices(primary, extra)
        self.assertEqual(len(picks), 96)
        self.assertEqual(sum(map(len, picks.values())), 1698)
        pos, cases = extra["selection"][0]
        old = primary["selection"][pos][3][0]
        for broken in (
            [[pos, [old]]],
            [[pos, cases], [pos, cases]],
            [[True, cases]],
            [[-1, cases]],
            [[pos, [None]]],
            [[pos, cases * 25]],
            [],
        ):
            with self.subTest(change=broken[:1]), self.assertRaises(ValueError):
                external.additional_indices(primary, dict(extra, selection=broken))
        with self.assertRaises(ValueError):
            external.additional_indices(primary, dict(extra, original="0" * 64))

    def test_sources_stay_sealed(self):
        payload = json.dumps({"inputs": ["a", "b"], "outputs": ["B", "C"]})
        for source in transfer.SOURCES:
            row = transfer.task(source, 4, 6, 0, 64, [1], "\r\n  Solve it. ", payload)
            validate_tasks([row])
            self.assertEqual(row["id"], f"{source}/6/4")
            self.assertEqual(row["problem"], "Solve it.")
            self.assertEqual(row["public"], [])
            self.assertEqual(row["hidden"], [{"input": "b", "output": "C"}])
            for indices in ([], [-1], [2], [0, 0], [False]):
                with self.assertRaises(ValueError):
                    transfer.task(source, 4, 6, 0, 64, indices, "x", payload)

    def test_manifest_sizes_and_source_order(self):
        primary = json.loads(external.MANIFEST.read_text(encoding="utf8"))
        entries = primary["selection"]
        self.assertEqual(len(primary["shards"]), 11)
        self.assertEqual(len(entries), 416)
        self.assertEqual(len({(r[0], r[1]) for r in entries}), 416)
        self.assertEqual(sum(len(r[2]) for r in entries), 951)
        self.assertEqual(sum(len(r[3]) for r in entries), 6464)
        self.assertTrue(all(4 <= len(r[3]) <= 32 for r in entries))
        secondary = json.loads(transfer.MANIFEST.read_text(encoding="utf8"))
        for source, expected in (("apps", (22, 20, 500)), ("taco", (43, 43, 7453))):
            group = [r for r in secondary["selection"] if r[0] == source]
            self.assertEqual(
                (len(group), len({r[2] for r in group}), sum(len(r[-1]) for r in group)),
                expected,
            )


class VerifiedPools(unittest.TestCase):
    def setUp(self):
        fixtures = ROOT / "src" / "codeforge" / "fixtures"
        self.task = load_tasks(fixtures / "tasks.jsonl")[0]
        base = {k: self.task[k] for k in ("id", "split", "problem")}
        self.catalog = {base["id"]: self.task}
        good = "print(int(input())*2)"
        bad = ["print(1)", "print(2)"]
        self.pools = {
            "sft": [
                dict(base, kind="repair", code=code, feedback="old", target=good) for code in bad
            ],
            "dpo": [dict(base, kind="first", rejected=code, target=good) for code in bad],
        }
        self.rows = [
            dict(
                base,
                trial=i,
                cases_sha256=case_digest(self.task),
                first=dict(
                    code=code,
                    status="pass" if i == 0 else "wrong_answer",
                    public_ok=i == 0,
                    feedback="visible failure" if i else "",
                ),
            )
            for i, code in enumerate([good, *bad])
        ]

    def run_case(self, rows, allowed=None):
        return verified.prepare(self.pools, self.catalog, rows, allowed, 2, 2)

    def test_repeated_programs_share_their_verdict(self):
        pools, counts = self.run_case(self.rows, [self.task])
        self.assertEqual(counts["repair_prompts"], {"first": 0, "mixed": 1, "public": 2})
        self.assertEqual([r["feedback"] for r in pools["sft"]], ["visible failure"] * 2)
        self.assertEqual(self.run_case(self.rows[::-1]), (pools, counts))
        self.assertEqual(
            [r["rejected"] for r in pools["first"]], [r["code"] for r in pools["public"]]
        )

    def test_missing_changed_and_conflicting_evidence_is_rejected(self):
        for rows in (
            self.rows[:2],
            self.rows + [self.rows[1]],
            [dict(self.rows[0], cases_sha256="a" * 64)] + self.rows[1:],
        ):
            with self.assertRaises(ValueError):
                self.run_case(rows)
        with self.assertRaises(ValueError):
            self.run_case(self.rows, [dict(self.task, public=CASES[2:3])])
        with self.assertRaises(ValueError):
            self.run_case(self.rows, [])

    def test_complete_batches_with_exclusions(self):
        items = [dict(id=x, split="train") for x in "aaaaabcd"]
        rows, counts = verified.complete_batches(items, 2, {"a", "b", "c"})
        self.assertEqual(len(rows), 2)
        self.assertEqual(counts["excluded"], 1)
        self.assertEqual(counts["duplicates"], 4)
        self.assertEqual(counts["tail"], 1)
        self.assertEqual((rows, counts), verified.complete_batches(items[::-1], 2, {"a", "b", "c"}))


expand = module(ROOT / "examples" / "expand_preferences.py")


class ExpandedPools(unittest.TestCase):
    def setUp(self):
        self.tasks = []
        self.audit = []
        self.history = []
        self.base = []
        self.student = []
        self.teacher = []
        self.retries = []
        for n in range(5):
            task = dict(
                id=f"t{n}", split="train", problem=f"Q{n}", public=CASES[:1], hidden=CASES[1:]
            )
            self.tasks.append(task)
            prompt = {k: task[k] for k in ("id", "split", "problem")}
            prompt["cases_sha256"] = case_digest(task)

            def row(i, code, passed, prompt=prompt):
                return dict(
                    prompt,
                    trial=i,
                    first=dict(
                        code=code,
                        status="pass" if passed else "wrong_answer",
                        public_ok=passed,
                        feedback="" if passed else "public error",
                    ),
                )

            if n < 2:
                self.history.append(
                    dict(prompt, kind="first", target="OK", rejected="BAD", private="hidden")
                )
                self.audit.extend([row(0, "OK", True), row(1, "BAD", False)])
                self.retries.append(
                    dict(row(0, "BAD", False), repair=row(0, "CHANGED", False)["first"])
                )
            self.base.append(row(0, "BAD", False))
            if n < 3:
                self.base.append(row(2, "later", True))
                self.base.append(row(1, "OK", True))
            if n < 4:
                self.student.append(row(0, "adapter", True))
            self.teacher.append(row(0, "teacher", True))

    def data(self, **opts):
        args = dict(
            audit=self.audit,
            base=self.base,
            student=self.student,
            teacher=self.teacher,
            retries=self.retries,
            fits=lambda r: True,
            batch=2,
        )
        args.update(opts)
        return expand.expand(self.tasks, self.history, **args)

    def test_real_negative_and_copy_have_same_chosen_and_prompt(self):
        rows, counts = self.data()
        self.assertEqual(counts["historical_contexts"], {"used": 2})
        self.assertEqual(
            counts["fresh"]["outcomes"], {"historical_duplicate": 2, "tail": 1, "used": 2}
        )
        self.assertEqual(counts["total"], 4)
        a, b = rows["copy"], rows["observed"]
        self.assertEqual(a[:2], [dict(x, rejected="BAD") for x in b[:2]])
        self.assertEqual([x["rejected"] for x in b[:2]], ["CHANGED"] * 2)
        self.assertEqual(a[2:], b[2:])
        self.assertEqual(rows["replay"][2:], b[2:])
        self.assertFalse(any("private" in r for items in rows.values() for r in items))
        self.assertEqual(
            self.data(base=self.base[::-1], retries=self.retries[::-1]), (rows, counts)
        )

    def test_priority_is_frozen_before_deduplication(self):
        rows, counts = self.data(batch=1)
        self.assertEqual(
            {r["id"]: r["target"] for r in rows["replay"][2:]},
            {"t2": "OK", "t3": "adapter", "t4": "teacher"},
        )
        self.assertEqual(
            counts["fresh"]["positive_source"], {"base": 1, "student": 1, "teacher": 1}
        )
        rows, counts = self.data(batch=1, student=[], teacher=[])
        self.assertEqual(counts["fresh"]["outcomes"]["missing_solution"], 2)
        self.assertEqual(len(rows["observed"]), 3)

    def test_disagreement_and_budget_fall_back_to_first(self):
        conflicting = dict(self.teacher[0], first=dict(self.teacher[0]["first"], code="CHANGED"))
        rows, counts = self.data(teacher=[conflicting, *self.teacher[1:]])
        self.assertEqual(list(rows), ["replay"])
        self.assertEqual(counts["historical_contexts"], {"inconsistent": 1, "used": 1})
        rows, counts = self.data(fits=lambda r: r["rejected"] != "CHANGED")
        self.assertEqual(counts["historical_contexts"], {"token_filter": 2})
        self.assertEqual(list(rows), ["replay"])
        rows, counts = self.data(retries=[])
        self.assertEqual(counts["historical_contexts"], {"missing_retry": 2})
        self.assertEqual(list(rows), ["replay"])

    def test_no_history_relabel_or_unsafe_retry(self):
        for args in (
            dict(batch=3),
            dict(audit=self.audit[1:]),
            dict(audit=self.audit + self.audit),
            dict(teacher=[dict(self.teacher[0], split="test")]),
            dict(base=[dict(self.base[0], cases_sha256="0" * 64)]),
            dict(retries=[*self.retries, dict(self.retries[0], trial=2)]),
        ):
            with self.assertRaises(ValueError):
                self.data(**args)
        rows, counts = self.data(retries=[dict(x, repair=x["first"]) for x in self.retries])
        self.assertEqual(counts["historical_contexts"], {"unchanged": 2})
        self.assertEqual(list(rows), ["replay"])

    def test_fixing_a_bad_retry_does_not_create_a_negative(self):
        rows, counts = self.data(
            retries=[
                dict(x, repair=dict(code="OK", status="pass", public_ok=True, feedback=""))
                for x in self.retries
            ]
        )
        self.assertEqual(counts["historical_contexts"], {"retry_pass": 2})
        self.assertEqual(list(rows), ["replay"])
