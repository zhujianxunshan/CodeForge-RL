import json
import random
import tempfile
import unittest
from pathlib import Path

from codeforge.cli import configure, dispatch
from codeforge.io import dump
from codeforge.protocol import first_fingerprint, manifest, sidecar
from codeforge.seed_compare import compare


def verdict(status, text=None):
    hidden = status == "hidden"
    return {
        "status": "wrong_answer" if hidden else status,
        "code": text or ("source-" + status),
        "public_ok": hidden or status == "pass",
        "feedback": "" if hidden or status == "pass" else "private feedback",
    }


def tasks(pattern, attempts=1):
    def row(i, trial, marker):
        first = {"p": "pass", "h": "hidden", "t": "timeout"}.get(marker, "wrong_answer")
        retry = {"f": "wrong_answer", "t": "timeout", "r": "pass"}.get(marker)
        return dict(
            id="private-id-" + str(i),
            trial=trial,
            split="dev",
            problem="private task " + str(i),
            first=verdict(first),
            repair=verdict(retry) if retry else None,
            cases_sha256="c" * 64,
        )

    return [row(i, j, m) for i, m in enumerate(pattern) for j in range(attempts)]


def decode(model):
    return dict(
        temperature=0.0,
        seed=17,
        max_new_tokens=64,
        lora=None if model is None else {"config": "c" * 64, "weights": model * 64},
        version="1",
        profile="default",
    )


class SeedComparison(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.groups = self.root / "groups.json"
        self.out = self.root / "report"
        self.argv = ["compare-seeds", "--bootstrap", "200", "--out", str(self.out)]
        self.i = 0

    def file(self, rows, model, *, fixed=False, first_only=False, change=None):
        self.i += 1
        path = self.root / f"private-{self.i}.jsonl"
        dump(path, rows, lines=True)
        judge = dict(image="test", workers=3, timeout=3.0, version="1")
        meta = dict(
            first_decode=decode(None if fixed else model),
            first_judge=judge,
            retry_decode=None if first_only else decode(model),
            retry_judge=None if first_only else judge,
            strategy="none" if first_only else "repair",
            conditioned_on=first_fingerprint(rows) if fixed else None,
        )
        if change:
            change(meta)
        dump(sidecar(path), manifest(path, meta))
        return str(path)

    def parse(self, *opts):
        return configure().parse_args([*self.argv, *opts])

    def pair(self, seed, ids, first, second, *, fixed=False):
        self.argv += [
            "--fixed" if fixed else "--pair",
            str(seed),
            self.file(tasks(first), ids[0], fixed=fixed),
            self.file(tasks(second), ids[1], fixed=fixed),
        ]

    def mapping(self, names):
        dump(self.groups, {"private-id-" + str(i): v for i, v in enumerate(names)})
        self.argv.extend(["--groups", str(self.groups)])

    def test_cluster_draws_are_paired_and_keep_seeds_together(self):
        self.pair(29, "cd", "pfht", "rrhp")
        self.pair(17, "ab", "prhp", "pfhh")
        self.pair(17, "ab", "pffh", "prfh", fixed=True)
        self.pair(29, "cd", "prrh", "pfrh", fixed=True)
        self.mapping(["one", "one", "two", "two"])
        result = dispatch(self.parse())
        raw = (self.out / "report.json").read_text()
        report = json.loads(raw)
        self.assertEqual(Path(result["report"]), self.out / "report.md")
        self.assertNotIn("private", raw + (self.out / "report.md").read_text())
        self.assertNotIn("source-", raw)
        self.assertEqual(report["distinct_policies"], {"baseline": 2, "current": 2})
        self.assertEqual([r["training_seed"] for r in report["runs"]], [17, 29])
        pooled = report["pooled"]
        self.assertEqual((pooled["attempts"], pooled["fixed_errors"]), (8, 4))
        self.assertEqual((pooled["baseline"]["final"], pooled["current"]["final"]), (4, 4))
        self.assertEqual((pooled["gained"]["final"], pooled["lost"]["final"]), (2, 2))
        self.assertEqual((pooled["gained"]["fixed"], pooled["lost"]["fixed"]), (1, 1))
        self.assertEqual(pooled["delta_pp"]["first_timeouts"], -12.5)
        boot = report["bootstrap"]
        self.assertEqual((boot["groups"], boot["groups_with_fixed_errors"]), (2, 2))
        self.assertEqual(boot["ci95_pp"]["final"], [0.0, 0.0])
        self.assertEqual(boot["ci95_pp"]["first"], [-25.0, 0.0])
        self.assertEqual(boot["ci95_pp"]["first_timeouts"], [-25.0, 0.0])
        self.assertEqual(boot["usable_draws"]["fixed"], 200)
        with self.assertRaises(FileExistsError):
            dispatch(self.parse())

    def test_one_contributing_group_and_missing_draws(self):
        self.pair(17, "ab", "ppp", "ppp")
        self.pair(17, "ab", "pff", "prf", fixed=True)
        self.mapping(["a", "b", "b"])
        report = compare(self.parse())
        boot = report["bootstrap"]
        self.assertEqual(report["pooled"]["delta_pp"]["fixed"], 50.0)
        self.assertEqual(boot["groups_with_fixed_errors"], 1)
        self.assertNotIn("fixed", boot["ci95_pp"])
        rng = random.Random(17)
        n = sum("b" in rng.choices("ab", k=2) for _ in range(200))
        self.assertEqual(boot["usable_draws"]["fixed"], n)

    def transfer(self, left, right, before, after, solver="a", fixed=True):
        self.argv.extend(
            [
                "--retry-transfer",
                "--pair",
                "17",
                self.file(tasks(left), "a"),
                self.file(
                    tasks(right), "b", change=lambda m: m.update(first_decode=decode(solver))
                ),
            ]
        )
        if fixed:
            self.pair(17, "ab", before, after, fixed=True)

    def test_retry_transfer_uses_different_denominators_within_draw(self):
        self.transfer("pfrf", "prfr", "frph", "rrph")
        self.mapping(["a", "b", "c", "d"])
        dispatch(self.parse())
        result = json.loads((self.out / "report.json").read_text())
        pooled, boot = result["pooled"], result["bootstrap"]
        self.assertEqual((pooled["solver_errors"], pooled["fixed_errors"]), (3, 2))
        self.assertEqual(
            (pooled["gained"]["solver_repair"], pooled["lost"]["solver_repair"]), (2, 1)
        )
        self.assertEqual(pooled["delta_pp"]["first"], 0.0)
        self.assertEqual(pooled["delta_pp"]["final"], 25.0)
        self.assertEqual(pooled["delta_pp"]["fixed"], 50.0)
        self.assertAlmostEqual(pooled["delta_pp"]["solver_repair"], 100 / 3)
        self.assertAlmostEqual(pooled["repair_gain_gap_pp"], 100 / 3 - 50)
        self.assertEqual(pooled["baseline"]["solver_copies"], 2)
        self.assertEqual(boot["groups_with_solver_errors"], 3)
        rng = random.Random(17)
        gaps = []
        for _ in range(200):
            a, b, c, d = map(rng.choices("abcd", k=4).count, "abcd")
            if a + b and b + c + d:
                gaps.append(100 * (b - c + d) / (b + c + d) - 100 * a / (a + b))
        self.assertEqual(boot["usable_draws"]["repair_gain_gap"], len(gaps))
        gaps.sort()
        for q, observed in zip((0.025, 0.975), boot["ci95_pp"]["repair_gain_gap"]):
            pos = (len(gaps) - 1) * q
            i = int(pos)
            self.assertAlmostEqual(observed, gaps[i] + (gaps[i + 1] - gaps[i]) * (pos - i))
        body = (self.out / "report.md").read_text()
        self.assertIn("3 solver errors", body)
        self.assertIn("2 fixed errors", body)
        self.assertNotIn("private", body)

    def test_retry_transfer_needs_matched_solver_and_replays(self):
        for args, reason in [
            (("ff", "fr", "pf", "pr", "b"), "identical solver"),
            (("ff", "pr", "pf", "pr"), "identical solver"),
            (("pp", "pp", "pf", "pr"), "observable solver"),
            (("ff", "fr", "pf", "pr", "a", False), "--fixed"),
        ]:
            self.argv = self.argv[:5]
            self.transfer(*args)
            with self.assertRaisesRegex(ValueError, reason):
                compare(self.parse())

    def test_retry_transfer_omits_gap_interval_for_single_solver_group(self):
        self.transfer("pfp", "prp", "rff", "rfr")
        self.mapping(["a", "b", "c"])
        boot = compare(self.parse())["bootstrap"]
        self.assertEqual(boot["groups_with_solver_errors"], 1)
        self.assertNotIn("repair_gain_gap", boot["ci95_pp"])
        self.assertLess(boot["usable_draws"]["repair_gain_gap"], 200)
        self.assertIn("fixed", boot["ci95_pp"])

    def test_first_only_repeated_trials_shared_reference(self):
        control = self.file(tasks("hp", 2), None, first_only=True)
        current = self.file(list(reversed(tasks("pp", 2))), "b", first_only=True)
        second = self.file(tasks("hp", 2), "c", first_only=True)
        report = compare(
            self.parse("--pair", "7", control, current, "--pair", "19", control, second)
        )
        self.assertEqual(report["trials_per_task"], 2)
        self.assertEqual(report["distinct_policies"], {"baseline": 1, "current": 2})
        self.assertEqual(report["bootstrap"]["unit"], "task")
        self.assertEqual(report["pooled"]["delta_pp"]["first"], 25.0)
        self.assertNotIn("fixed", report["pooled"]["delta_pp"])

    def test_unbalanced_or_incomplete_trials(self):
        for rows in (tasks("hh", 2)[:-1], tasks("pp", 2)[1::2]):
            left = self.file(rows, "a")
            with self.assertRaisesRegex(ValueError, "consecutive"):
                compare(self.parse("--pair", "17", left, left))

    def test_missing_or_duplicate_groups(self):
        self.pair(17, "ab", "ph", "pp")
        for text in (
            "{}",
            "[]",
            '{"private-id-0":"x","private-id-1":1}',
            '{"private-id-0":"x","private-id-1":" ","private-id-1":"y"}',
        ):
            self.groups.write_text(text)
            with self.assertRaises(ValueError):
                dispatch(self.parse("--groups", str(self.groups)))
            self.assertFalse(self.out.exists())

    def test_duplicate_and_unpaired_seeds(self):
        self.pair(17, "ab", "pr", "pp")
        for other in ("17", "017", "-3", str(2**63), "42"):
            with self.assertRaises(ValueError):
                compare(self.parse("--pair", other, *self.argv[-2:]))
        with self.assertRaisesRegex(ValueError, "match all fixed"):
            compare(self.parse("--fixed", "29", *self.argv[-2:]))
        with self.assertRaisesRegex(ValueError, "bootstrap"):
            compare(self.parse("--bootstrap", "1"))

    def test_different_fixed_feedback_or_policy(self):
        self.pair(17, "ab", "pr", "pp")
        self.pair(29, "cd", "pr", "pp")
        self.pair(17, "ab", "pf", "pr", fixed=True)
        for error in ("feedback", "adapter", "solver"):
            rows = tasks("pr")
            if error == "feedback":
                rows[1]["first"]["feedback"] = "mutated"
            first = self.file(tasks("pf"), "c", fixed=True)
            second = self.file(rows, "b" if error == "adapter" else "d", fixed=error != "solver")
            with self.assertRaisesRegex(ValueError, "same frozen|LoRA"):
                compare(self.parse("--fixed", "29", first, second))

    def test_refuse_incomplete_or_unverified_replays(self):
        self.pair(17, "ab", "pp", "pp")
        self.pair(17, "ab", "pp", "pp", fixed=True)
        with self.assertRaisesRegex(ValueError, "eligible"):
            compare(self.parse())
        sidecar(self.argv[-1]).unlink()
        with self.assertRaisesRegex(ValueError, "metadata"):
            compare(self.parse())

    def test_check_retry_settings_even_if_there_are_no_public_failures(self):
        left = self.file(tasks("ph"), "a")
        right = self.file(tasks("ph"), "b", change=lambda m: m["retry_decode"].update(seed=9))
        with self.assertRaisesRegex(ValueError, "Retry settings"):
            compare(self.parse("--pair", "3", left, right))

    def test_strict_across_seeds_and_fingerprints(self):
        self.pair(17, "ab", "pr", "hh")
        left = self.file(tasks("pr"), "c", change=lambda m: m.update(conditioned_on="f" * 64))
        right = self.file(tasks("pr"), "d")
        with self.assertRaisesRegex(ValueError, "first judgments"):
            compare(self.parse("--pair", "29", left, right))
        rows = tasks("pr")
        rows[0]["cases_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "test cases"):
            compare(self.parse("--pair", "29", self.file(rows, "c"), right))
        with self.assertRaisesRegex(ValueError, "retried only"):
            compare(self.parse("--pair", "29", self.file(tasks("px"), "c"), right))
