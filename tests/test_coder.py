"""Offline regression tests for the 3B profile and recipe boundaries."""

import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from codeforge import coder
from codeforge.cli import configure
from codeforge.experiment import _history
from codeforge.io import case_digest, digest, dump, read_jsonl
from codeforge.pipeline import collect, frozen_jobs
from codeforge.protocol import first_fingerprint, manifest, read_protocol, sidecar, stage_protocol
from codeforge.training import defaults


def recipe(name):
    folder = Path(__file__).resolve().parents[1] / "recipes" / "codeforge-coder-3b"
    spec = importlib.util.spec_from_file_location("recipe_" + name, folder / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


replay = recipe("replay")
compare = recipe("compare")
with patch.dict("sys.modules", compare=compare):
    summarize = recipe("summarize")
    matrix = recipe("matrix")
with patch.dict("sys.modules", compare=compare, matrix=matrix):
    contexts = recipe("contexts")
    heldout = recipe("heldout")
with patch.dict("sys.modules", heldout=heldout):
    paired_solves = recipe("paired_solves")
    verify_study = recipe("verify_study")
predict = recipe("predict")
retry_study = recipe("retry_study")
prepare = recipe("prepare")
curate = recipe("curate")
review = recipe("review")


TASK = {
    "id": "cf/111/A",
    "problem": "Print the answer.",
    "split": "test",
    "public": [{"input": "3", "output": "4"}],
    "hidden": [{"input": "secret", "output": "private"}],
}
BASE = {"id": "a", "problem": "Print two.", "split": "train", "verified": True}
REPAIR = dict(
    BASE, code="print(3)", feedback="expected 2", target="print(2)", origin="student-self"
)
PASS = {"code": "print(4)", "status": "pass", "feedback": "", "public_ok": True}
BAD = {"code": "print(3)", "status": "wrong_answer", "feedback": "expected 4", "public_ok": False}
HIDDEN = dict(BAD, feedback="", public_ok=True)
INVALID = dict(BAD, code="", feedback="", status="invalid")


def attempt(t, n, first, repair=None):
    return dict(
        {k: t[k] for k in ("id", "split", "problem")},
        trial=n,
        first=first,
        repair=repair,
        cases_sha256=case_digest(t),
    )


class Tok:
    def apply_chat_template(self, chat, *, tokenize, add_generation_prompt):
        return "user " + chat[0]["content"] + " assistant "

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i not in coder.END_IDS)

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


class MatchedPromptTests(unittest.TestCase):
    @staticmethod
    def sample():
        cells, blocks = [], [[], []]
        for arm in ("problem", "balanced", "repair"):
            for seed in (17, 29):
                model = arm + str(seed)
                cells.extend([f"base/{model}", f"{model}/{model}"])
                for n, block in enumerate(blocks, 1):
                    eligible = int(n == 1)
                    fixed = eligible * int(arm == "problem" and seed == 29)
                    first = int(arm == "problem" and (seed == 17) == (n == 2))
                    block.append([n, n - eligible, eligible, 0, 0, 0, fixed, 0, 0])
                    block.append([n, first, n - first, 0, 0, 0, 0, 0, 0])
        return dict(version=1, split="dev", fields=matrix.FIELDS, cells=cells, contests=blocks)

    def test_transition_counts_require_both_margins_and_seed_totals(self):
        study = contexts.summarize(self.sample(), 100)
        study["runs"]["repair29"]["fixed_copies"] = 1

        def grid(*entries):
            rows = {s: dict.fromkeys(contexts.STATES, 0) for s in contexts.STATES}
            for a, b in entries:
                rows[a][b] += 1
            return rows

        tables = {}
        for a, b in [("repair", "problem"), ("repair", "balanced"), ("problem", "balanced")]:
            labels = {
                "repair": "copy_failed",
                "problem": "different_passed",
                "balanced": "different_failed",
            }
            first = ("different_failed", "different_failed")
            second = (labels[a], labels[b])
            tables[a + "-to-" + b] = dict(
                by_seed={"17": grid(first), "29": grid(second)}, pooled=grid(first, second)
            )
        changes = contexts.repair_changes(study, tables)
        self.assertEqual(
            changes["repair-to-problem"],
            dict(failed_copies=1, changed=1, changed_and_passed=1, gained=1, lost=0),
        )
        self.assertEqual(changes["problem-to-balanced"]["lost"], 1)
        self.assertIn("All losses", contexts.display(dict(study, repairs=changes)))
        for k in ("17", "29", "pooled"):
            damaged = copy.deepcopy(tables)
            part = damaged["repair-to-problem"]
            if k == "pooled":
                part["pooled"]["different_failed"]["different_failed"] = True
            else:
                part["by_seed"][k] = grid(("copy_failed", "different_failed"))
            with self.assertRaises(ValueError):
                contexts.repair_changes(study, damaged)
        tables["repair-to-problem"]["pooled"]["copy_failed"]["different_passed"] = 0
        with self.assertRaisesRegex(ValueError, "per-seed sum"):
            contexts.repair_changes(study, tables)

    def test_preference_arm_names_do_not_change_pairing(self):
        data = self.sample()
        for old, new in zip(contexts.ARMS, contexts.PREFERENCES):
            data["cells"] = [name.replace(old, new) for name in data["cells"]]
        result = contexts.summarize(data, 100, arms=contexts.PREFERENCES)
        expected = contexts.summarize(self.sample(), 100)
        self.assertEqual(result["contrasts"]["rpo-dpo"], expected["contrasts"]["problem-repair"])
        with self.assertRaises(ValueError):
            contexts.summarize(data)
        with self.assertRaises(ValueError):
            contexts.summarize(data, arms=("dpo", "rpo", "rpo"))

    def test_each_contest_retains_every_arm_and_training_seed(self):
        data = self.sample()
        study = contexts.summarize(data, 100)
        self.assertEqual(study, contexts.summarize(data, 100))
        self.assertEqual(study["training_seeds"], [17, 29])
        self.assertEqual(len(study["runs"]), 6)
        self.assertEqual(study["runs"]["problem29"]["fixed"], 1)
        self.assertAlmostEqual(study["mean_percent"]["problem"]["first"], 100 / 3)
        pair = study["contrasts"]["problem-repair"]
        self.assertEqual(pair["ci95_pp"]["first"], [25, 50])
        self.assertEqual(pair["delta_pp"]["fixed"], 50)
        self.assertLess(pair["usable_draws"]["fixed"], 100)
        self.assertNotIn("fixed", pair["ci95_pp"])
        self.assertIn("problem29", contexts.display(study))

    def test_missing_seed_in_one_arm_or_test_set_is_rejected(self):
        data = self.sample()
        with self.assertRaisesRegex(ValueError, "development"):
            contexts.summarize(dict(data, split="test"), 100)
        for key in ("base/repair17", "repair17/repair17"):
            i = data["cells"].index(key)
            data["cells"].pop(i)
            for contest in data["contests"]:
                contest.pop(i)
            with self.assertRaisesRegex(ValueError, "three arms"):
                contexts.summarize(data, 100)


class DevelopmentChoiceTests(unittest.TestCase):
    def setUp(self):
        self.grids = {}
        for code, (_, arms) in heldout.STUDIES.items():
            names = [a + str(seed) for a in arms for seed in heldout.SEEDS]
            labels = [s + "/" + m for m in names for s in (m, "base")]
            blocks = [[[n, 1, n - 1, 0, 1, 0, 1, 0, 0] for _ in labels] for n in (4, 6)]
            self.grids[code] = dict(
                cells=labels, contests=blocks, fields=matrix.FIELDS, version=1, split="dev"
            )

    def test_stable_ties_and_all_seeds(self):
        before = heldout.select_development(self.grids)
        self.assertEqual(before["demo"], "p3solver17")
        self.assertEqual(before["families"]["p2"], before["families"]["p1"])
        self.assertEqual(before["rank"]["p3"], [-12, -6, 6])
        self.grids["p4"]["contests"][0][8][6] += 1
        after = heldout.select_development(self.grids)
        self.assertEqual(after["families"]["p4"], ["p4copy17", "p4copy29", "p4copy43"])
        self.assertEqual(after["demo"], "p4copy29")
        self.assertEqual(after["main"], "p4")

    def test_precedence_of_first_then_timeouts_then_arm_order(self):
        # Keep final solves tied. One more first solve takes priority over timeouts.
        row = self.grids["p3"]["contests"][0][12]
        row[1], row[2], row[6] = 2, 2, 0
        self.grids["p3"]["contests"][0][6][4] = 0
        self.assertEqual(heldout.select_development(self.grids)["demo"], "p3anchor17")
        row[1], row[2], row[6] = 1, 3, 1
        self.assertEqual(heldout.select_development(self.grids)["demo"], "p3mixed17")

    def test_anonymous_order_and_single_expansion_arm(self):
        grid = self.grids["p4"]
        grid["cells"] = grid["cells"][:6]
        grid["contests"] = [row[:6] for row in grid["contests"]]
        plan = heldout.select_development(self.grids)
        self.grids["p2"]["contests"].reverse()
        self.assertEqual(heldout.select_development(self.grids), plan)
        self.assertEqual(plan["families"]["p4"][0], "p4replay17")

    def test_wrong_split_missing_arm_or_modified_common_control(self):
        for variant in ("test", "missing", "changed", "base"):
            data = copy.deepcopy(self.grids)
            if variant == "test":
                data["p1"]["split"] = "test"
            if variant == "missing":
                data["p3"]["cells"].pop()
                for row in data["p3"]["contests"]:
                    row.pop()
            if variant == "changed":
                data["p2"]["contests"][0][0][6] = 0
            if variant == "base":
                for row in data["p4"]["contests"][0][1::2]:
                    row[4] = 0
            with self.assertRaises(ValueError):
                heldout.select_development(data)


class ArchivedStudies(unittest.TestCase):
    def setUp(self):
        self.root = Path(verify_study.__file__).resolve().parent
        self.index = json.loads((self.root / "protocols/study-snapshots.json").read_text())

    def test_index_covers_all_fits_once_and_checks_parent_and_input_identity(self):
        self.assertEqual(
            verify_study.validate_index(self.index),
            dict(fits=34, updates=4218, successful_seconds=23564),
        )
        for field, value in (
            ("parent", self.index["runs"]["rpo17"]["parent"]),
            ("weights", self.index["runs"]["p3solver17"]["weights"]),
            ("input_sha256", "1" * 64),
            ("steps", 114),
            ("snapshot", "p1"),
            ("seconds", True),
        ):
            altered = copy.deepcopy(self.index)
            altered["runs"]["p3solver29"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_study.validate_index(altered)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify_study.verify_archive(self.index, self.root / "protocols/study-snapshots.json")

    def test_selected_weights_must_match_the_same_study_and_seed(self):
        groups = {
            p: [q + str(s) for s in (17, 29, 43)]
            for p, q in zip(("p1", "p2", "p3", "p4"), ("rpo", "dpo", "p3anchor", "p4copy"))
        }
        runs = self.index["runs"]
        models = {k: {"weights": v["weights"]} for k, v in runs.items()}
        chosen = dict(families=groups, main="p4", demo="p4copy17", models=models)
        self.assertEqual(verify_study.verify_selection(runs, chosen), 12)
        models["rpo17"] = models["rpo43"]
        with self.assertRaisesRegex(ValueError, "weights"):
            verify_study.verify_selection(runs, chosen)

    def test_history_requires_consistent_counts_and_finite_values(self):
        stage = dict(method="dpo", seed=17, batch=2, lr=4e-5)
        cfg = dict(output="results/dpo17-train", profile="coder-3b", stages=[stage])
        meta = dict(weights="a" * 64, parent="b" * 64, rows=2, steps=1)
        event = dict(steps=1, batch=1, epoch=1, lr=4e-5, loss=0.7)
        log = dict(
            options=dict(stage, profile="coder-3b"),
            method="dpo",
            adapter_sha256=meta["weights"],
            parent_adapter_sha256=meta["parent"],
            rows=2,
            kinds={"first": 2},
            steps=1,
            history=[event],
        )
        verify_study.check_record("dpo17", meta, cfg, log)
        for change in (dict(steps=2), dict(loss=float("nan")), dict(lr=1)):
            with self.assertRaisesRegex(ValueError, "history"):
                verify_study.check_record(
                    "dpo17", meta, cfg, dict(log, history=[dict(event, **change)])
                )


class HeldoutTests(unittest.TestCase):
    def setUp(self):
        names = {"p1": "dpo", "p2": "dpo", "p3": "p3mixed", "p4": "p4replay"}
        families = {k: [m + str(s) for s in (17, 29, 43)] for k, m in names.items()}
        self.plan = dict(main="p4", demo="p4replay17", families=families)
        self.models = sorted(
            {"base", "grpo", "released", *(item for values in families.values() for item in values)}
        )
        cells = sorted({s + "/" + m for m in self.models for s in (m, "base")} | {"grpo/released"})
        self.data = dict(version=1, fields=matrix.FIELDS, cells=cells, split="test", contests=[])
        for size in (4, 8):
            grid = []
            for name in cells:
                solver, repairer = name.split("/")
                first = 1 + int(solver.startswith("p4") and solver.endswith("17"))
                recovered = int(repairer.startswith("p4") or repairer == "released")
                grid.append([size, first, 2, 0, 0, 0, recovered, 0, 0])
            self.data["contests"].append(grid)

    def test_primary_solve_changes_reconcile_each_seed_and_frozen_pool(self):
        pairs = {}
        for seed, n in [("17", 4), ("29", 2), ("43", 2)]:
            pairs[seed] = dict(
                own=[[1, 0, 1], [0, 0, 0], [n - 1, 2, 9 - n]], fixed=[[2, 2], [0, 0]]
            )
        result = paired_solves.summarize(self.data, self.plan, pairs)
        self.assertEqual(result["combined"]["final"], dict(kept=3, gained=11, lost=3, neither=19))
        self.assertEqual(result["combined"]["first"]["gained"], 5)
        self.assertEqual(result["combined"]["fixed"]["gained"], 6)
        for variant in ("transpose", "missing", "negative", "boolean", "fixed", "shift"):
            invalid = copy.deepcopy(pairs)
            q = invalid["17"]
            if variant == "transpose":
                q["own"] = [list(row) for row in zip(*q["own"])]
            if variant == "missing":
                del invalid["43"]
            if variant == "negative":
                q["own"][0][0] = -1
            if variant == "boolean":
                q["own"][0][0] = True
            if variant == "fixed":
                q["fixed"][0] = [1, 3]
            if variant == "shift":
                invalid["17"], invalid["29"] = invalid["29"], invalid["17"]
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                paired_solves.summarize(self.data, self.plan, invalid)

    def test_pairing_tracks_recovered_first_losses_and_changed_attempts(self):
        row = dict(id="a", trial=0, problem="test", split="test", cases_sha256="a" * 64, first=BAD)
        initial = dict(row, first=dict(BAD, status="pass", public_ok=True, feedback=""))
        failed = dict(row, id="b", repair=BAD)
        fixed = dict(failed, repair=initial["first"])
        before = [initial, failed]
        after = [fixed, initial]
        self.assertEqual(paired_solves.pair(before, after), [[1, 0, 0], [0, 0, 0], [0, 1, 0]])
        self.assertEqual(paired_solves.pair(before, after, fixed=True), [[0, 1], [0, 0]])
        repaired = dict(row, repair=initial["first"])
        self.assertEqual(paired_solves.pair([initial], [repaired])[0][1], 1)
        for new in ([fixed], [initial, initial], [initial, dict(fixed, cases_sha256="b" * 64)]):
            with self.assertRaises(ValueError):
                paired_solves.pair(before, new)
        with self.assertRaises(ValueError):
            paired_solves.pair([initial, initial], after)
        for update in (dict(first=HIDDEN), dict(repair=None)):
            with self.assertRaises(ValueError):
                paired_solves.pair(before, [dict(fixed, **update), initial], fixed=True)

    def test_seed_means_are_task_weighted_and_switch_uses_its_own_solver(self):
        result = heldout.summarize(self.data, self.plan, 100)
        self.assertEqual(result, heldout.summarize(self.data, self.plan, 100))
        self.assertEqual(result["primary"], "p4-p1")
        self.assertEqual(result["fixed_eligible"], 4)
        rates = result["mean_percent"]
        self.assertEqual(rates["p1"], rates["p2"])
        self.assertAlmostEqual(rates["p4"]["first"], 100 * 8 / 36)
        self.assertAlmostEqual(rates["p4"]["final"], 100 * 14 / 36)
        self.assertAlmostEqual(rates["switch"]["final"], 100 * 4 / 12)
        self.assertAlmostEqual(rates["p4"]["fixed"], 50)
        self.assertTrue(result["primary_positive_interval"])
        self.assertTrue(result["both_skill_point_estimates"])
        diff = result["contrasts"]["p4-p1"]
        self.assertAlmostEqual(diff["delta_pp"]["final"], 100 * 8 / 36)
        self.assertEqual(diff["ci95_pp"]["fixed"], [50, 50])
        self.assertIn("p4-p1 (primary)", heldout.display(result))
        # Changing just the preselected study changes the contrast, never the score table.
        other = heldout.summarize(self.data, dict(self.plan, main="p3", demo="p3mixed29"), 100)
        self.assertEqual(other["mean_percent"], rates)
        self.assertFalse(other["primary_positive_interval"])
        self.assertFalse(other["both_skill_point_estimates"])

    def test_study_excludes_incomplete_seeds_or_missing_switch(self):
        wrong = copy.deepcopy(self.plan)
        wrong["families"]["p4"][-1] = wrong["families"]["p4"][0]
        for plan in (wrong, dict(self.plan, demo="p3mixed17"), dict(self.plan, main="p1")):
            with self.assertRaises(ValueError):
                heldout.summarize(self.data, plan, 100)
        for data in (dict(self.data, split="dev"), dict(self.data, cells=self.data["cells"][:-1])):
            with self.assertRaises(ValueError):
                heldout.summarize(data, self.plan, 100)
        grid = copy.deepcopy(self.data)
        col = grid["cells"].index("grpo/released")
        grid["cells"].pop(col)
        for block in grid["contests"]:
            block.pop(col)
        with self.assertRaisesRegex(ValueError, "complete test grid"):
            heldout.summarize(grid, self.plan, 100)

    def test_fixed_rate_is_undefined_when_no_base_answer_can_be_retried(self):
        for block in self.data["contests"]:
            for i, key in enumerate(self.data["cells"]):
                if key.startswith("base/"):
                    block[i][2] = block[i][6] = 0
        result = heldout.summarize(self.data, self.plan, 100)
        self.assertNotIn("fixed", result["mean_percent"]["p4"])
        self.assertFalse(result["both_skill_point_estimates"])

    def test_transfer_is_kept_by_source_and_cluster(self):
        a = [[1, int(m.endswith("17")), 0] for m in self.models]
        b = [[3, 0, 1] for m in self.models]
        counts = dict(
            version=1,
            fields=["tasks", "passes", "timeouts"],
            models=self.models,
            blocks=dict(apps=[a, b], taco=[b]),
        )
        summary = heldout.transfer(counts, self.plan, 100)
        self.assertEqual(summary["apps"]["tasks"], 4)
        self.assertEqual(summary["taco"]["tasks"], 3)
        self.assertIsNone(summary["taco"]["first"]["base"]["ci95_percent"])
        self.assertAlmostEqual(summary["apps"]["first"]["p1"]["mean_percent"], 100 / 12)
        self.assertEqual(summary["apps"]["runs"]["dpo17"], dict(passes=1, timeouts=1))
        for invalid in (dict(counts, models=self.models[1:]), dict(counts, blocks={"apps": [a]})):
            with self.assertRaises(ValueError):
                heldout.transfer(invalid, self.plan, 100)
        a[1][2] = 2
        with self.assertRaisesRegex(ValueError, "transfer count"):
            heldout.transfer(counts, self.plan, 100)


class PromptTests(unittest.TestCase):
    def test_format_and_budget(self):
        self.assertTrue(coder.template(Tok(), dict(TASK, kind="first")).endswith(coder.OPENING))
        self.assertIn("Failed submission", coder.message(REPAIR))
        self.assertNotIn("print(3)", coder.message(dict(REPAIR, kind="rewrite")))
        for text, reason in (
            ("print(4)", "length"),
            ("print(4)\n```", "fence"),
            ("```", "invalid"),
        ):
            value, stop = coder.decode(Tok(), list(map(ord, text)))
            self.assertEqual(stop, reason)
            self.assertEqual(value, "print(4)" if reason == "fence" else "")
        self.assertEqual(coder.decode(Tok(), [65, coder.END_IDS[0], 66]), ("A", "eos"))
        with self.assertRaises(ValueError):
            coder.message({"kind": "other"})

    def test_generation_profile_uses_research_templates(self):
        calls = []

        def gen(message, seed):
            calls.append(message)
            return "print(4)"

        collect(TASK, {"trial": 0}, generate=gen, profile="coder-3b")
        collect(TASK, attempt(TASK, 0, BAD), generate=gen, profile="coder-3b")
        self.assertEqual(calls[0], coder.message(dict(TASK, kind="first")))
        self.assertEqual(calls[1], coder.message(dict(TASK, **BAD)))
        self.assertNotIn("secret", str(calls))

    def test_defaults(self):
        for method, batch, seed, lr in (
            ("sft", 32, 17, 1e-4),
            ("grpo", 6, 17, 5e-6),
            ("dpo", 16, 43, 4e-5),
        ):
            args = configure().parse_args(
                [
                    "train",
                    "--profile",
                    "coder-3b",
                    "--method",
                    method,
                    "--model",
                    "base",
                    "--data",
                    "data",
                    "--out",
                    "out",
                ]
            )
            defaults(args)
            self.assertEqual(
                (args.batch, args.seed, args.lr, args.max_length), (batch, seed, lr, 3650)
            )


class RecipeTests(unittest.TestCase):
    def test_development_counts_match_the_frozen_retry_pool(self):
        folder = Path(compare.__file__).parent / "results/dev"

        def load(name):
            return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))

        data = load("dev-matrix")
        counts = matrix.totals(data)
        self.assertEqual((len(counts), len(data["contests"])), (17, 144))
        self.assertTrue(all(c["tasks"] == 176 for c in counts.values()))
        self.assertEqual(
            [counts[f"grpo/{r}"]["final"] for r in ("base", "grpo", "dpo")], [24, 25, 35]
        )
        change = matrix.contrast(data, "grpo/dpo", "grpo/grpo", 100)
        self.assertAlmostEqual(change["delta_pp"]["final"], 1000 / 176)
        self.assertAlmostEqual(change["delta_pp"]["repair"], 1000 / 146)
        own = counts["dpo/dpo"]
        study = retry_study.summarize(load("retry-counts"), 100)
        self.assertEqual(
            (study["tasks"], study["first"], study["eligible"]),
            (own["tasks"], own["first"], own["eligible"]),
        )
        arm = study["results"]["repair-greedy"]
        for source, field in (
            ("passes", "repaired"),
            ("copies", "copies"),
            ("timeouts", "retry_timeouts"),
            ("final", "final"),
        ):
            self.assertEqual(arm[source], own[field])
        checks = load("timeout-check")
        stability = load("stability")
        self.assertEqual(
            stability["groups"]["pass"], dict(unique=195, repeat={"pass": 192, "timeout": 3})
        )
        self.assertEqual(set(stability["policies"]), set(counts) | set(study["results"]))
        for name, check in stability["policies"].items():
            original = counts.get(name) or study["results"][name]
            self.assertEqual(
                sum(check["first_pass"].values()) + sum(check["repair_pass"].values()),
                original["final"],
            )
            self.assertEqual(
                check["confirmed_final_passes"],
                check["first_pass"].get("pass", 0) + check["repair_pass"].get("pass", 0),
            )
        self.assertEqual(
            [stability["policies"][k]["confirmed_final_passes"] for k in ("grpo/dpo", "grpo/grpo")],
            [34, 24],
        )
        self.assertEqual([checks["original_workers"], checks["rerun_workers"]], [3, 1])
        self.assertEqual(set(checks["outcomes"]), {k.split("/")[0] for k in counts})
        for solver, groups in checks["outcomes"].items():
            for phase in ("public", "hidden"):
                self.assertEqual(
                    sum(groups[phase].values()), counts[solver + "/" + solver][phase + "_timeouts"]
                )
        for name, steps in (
            ("pilot-sft", 8),
            ("pilot-dpo", 8),
            ("self-sft", 62),
            ("self-dpo", 128),
        ):
            trace = _history(folder / (name + ".json"))
            self.assertEqual(trace, load(name))
            self.assertEqual(trace["steps"], steps)

    def test_counts_commands_use_only_the_standard_library(self):
        folder = Path(compare.__file__).parent
        for script, name in (("matrix", "dev-matrix"), ("retry_study", "retry-counts")):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-S",
                    str(folder / (script + ".py")),
                    "--counts",
                    str(folder / "results/dev" / (name + ".json")),
                    "--json",
                ],
                cwd=folder.parent,
                env={k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}},
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(proc.stdout)
            if script == "matrix":
                self.assertEqual(data["self-dpo/self-dpo"]["final"], 31)
            else:
                self.assertEqual(data["results"]["rewrite-sample"]["passes"], 8)
                self.assertTrue(
                    all(
                        a["retry_ci95_pp"][0] <= 0 <= a["retry_ci95_pp"][1]
                        for a in data["contrasts"].values()
                    )
                )

    def test_solver_repairer_matrix_freezes_first_attempts(self):
        judge = dict(image="python", timeout=3, workers=3, version="test")
        settings = dict(
            profile="default", temperature=0, max_new_tokens=64, seed=17, version="test"
        )
        info = dict(
            first_decode=settings,
            first_judge=judge,
            retry_decode=settings,
            retry_judge=judge,
            strategy="repair",
            conditioned_on=None,
        )
        cases = [dict(TASK, id=f"cf/{i}/A", problem=f"Print {i}.") for i in (1, 2, 3)]
        base = [attempt(t, 0, BAD, BAD) for t in cases]
        other = [attempt(t, 0, BAD, PASS) for t in cases]
        hidden_timeout = dict(HIDDEN, status="timeout")
        new = [
            attempt(cases[0], 0, PASS),
            attempt(cases[1], 0, hidden_timeout),
            attempt(cases[2], 0, BAD, PASS),
        ]
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            files = {}
            for i, (key, rows) in enumerate(zip(("s/s", "s/r", "r/r"), (base, other, new))):
                file = folder / f"{i}.jsonl"
                dump(file, rows, lines=True)
                dump(
                    sidecar(file),
                    manifest(file, dict(info, conditioned_on=first_fingerprint(rows))),
                )
                files[key] = file
            data = matrix.export(files, "test")
            self.assertEqual(data, matrix.export(dict(reversed(list(files.items()))), "test"))
            for item in ("cf/", "print(", "expected 4", "Print 1.", "private"):
                self.assertNotIn(item, json.dumps(data))
            out = matrix.totals(data)
            self.assertEqual(out["s/r"]["repaired"], 3)
            self.assertEqual(out["r/r"]["hidden_timeouts"], 1)
            self.assertEqual(out["r/r"]["final"], 2)
            self.assertEqual(out["s/s"]["copies"], 3)
            self.assertIn("| s | r |", matrix.display(data))
            paired = matrix.contrast(data, "s/r", "s/s", 100)
            self.assertEqual(paired["ci95_pp"]["repair"], [100.0, 100.0])
            own = matrix.contrast(data, "r/r", "s/s", 100)
            self.assertNotIn("repair", own["delta_pp"])
            self.assertAlmostEqual(own["delta_pp"]["first_timeouts"], 100 / 3)
            with self.assertRaisesRegex(ValueError, "First programs"):
                matrix.export({"s/s": files["s/s"], "s/r": files["r/r"]}, "test")
            with self.assertRaisesRegex(ValueError, "Codeforces trial"):
                matrix.export(files, "dev")
            mismatch = dict(
                info,
                first_decode=dict(settings, lora=None),
                retry_decode=dict(settings, lora={"weights": "b" * 64, "config": "c" * 64}),
            )
            inconsistent = folder / "mislabeled.jsonl"
            dump(inconsistent, base, lines=True)
            dump(sidecar(inconsistent), manifest(inconsistent, mismatch))
            with self.assertRaisesRegex(ValueError, "same label"):
                matrix.export({"s/s": inconsistent}, "test")
            for column, change in [(0, 4), (1, True), (4, 8), (5, 1), (6, 4), (7, -1), (8, 1)]:
                bad = copy.deepcopy(data)
                bad["contests"][0][data["cells"].index("s/r")][column] = change
                with self.assertRaises(ValueError):
                    matrix.totals(bad)

    def test_six_policies_require_one_model_and_frozen_judgments(self):
        def write_pair(path, rows, protocol):
            dump(path, rows, lines=True)
            dump(sidecar(path), manifest(path, protocol))

        judge = dict(image="python", timeout=3, workers=3, version="test")
        other = dict(TASK, id="cf/222/B", problem="Second problem")
        base = [attempt(TASK, 0, BAD), attempt(other, 0, HIDDEN)]
        feedback = replay.failures([TASK, other], base, 1)
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", replay=replay):
            folder = Path(tmp)
            first = folder / "first.jsonl"
            original = folder / "first"
            original.mkdir()
            problems = replay.problems([other, TASK])
            dump(folder / "problems.jsonl", problems, lines=True)
            first_settings = dict(
                codeforge_version="0.3.0",
                stage="first",
                trials=1,
                seed=17,
                effective_seed=17,
                budget=64,
                batch=2,
                token_budget=1200,
                device="cpu",
                dtype="torch.float32",
                dependencies=dict(torch="2.7", transformers="4.55", peft="0.18"),
                base_files_sha256="e" * 64,
                config_sha256="9" * 64,
                schedule="greedy",
                temperature=0,
                input_sha256=digest(problems),
                adapter_sha256="d" * 64,
                adapter_config_sha256="b" * 64,
            )
            dump(original / "run.json", first_settings)
            first_part = original / "00.jsonl"
            dump(
                first_part,
                [
                    dict(id=r["id"], trial=0, first=r["first"]["code"], tokens_out=5, stop="fence")
                    for r in base
                ],
                lines=True,
            )
            first_part.with_suffix(".sha256").write_text(predict.file_hash(first_part))
            first_info = dict(replay.decoding_protocol(first_settings, problems), first_judge=judge)
            write_pair(first, base, first_info)
            for arm in retry_study.ARMS:
                policy, mode = arm.split("-")
                settings = dict(
                    first_settings,
                    stage="repair",
                    seed=8,
                    effective_seed=8,
                    schedule=mode,
                    temperature=0.75 if mode == "sample" else 0,
                    strategy=policy,
                    plan_sha256="a" * 64,
                    input_sha256=digest(feedback),
                )
                out = folder / arm
                out.mkdir()
                dump(out / "run.json", settings)
                target = PASS if policy == "rewrite" else BAD
                part = out / "00.jsonl"
                dump(
                    part,
                    [
                        dict(
                            id=TASK["id"],
                            trial=0,
                            repair=target["code"],
                            tokens_out=7,
                            stop="fence",
                        )
                    ],
                    lines=True,
                )
                part.with_suffix(".sha256").write_text(predict.file_hash(part))
                protocol = dict(
                    replay.decoding_protocol(settings, feedback),
                    first_decode=first_info["first_decode"],
                    first_judge=judge,
                    retry_judge=judge,
                    conditioned_on=first_fingerprint(base),
                )
                write_pair(
                    folder / (arm + ".jsonl"),
                    [dict(base[0], repair=target, retry_strategy=policy), base[1]],
                    protocol,
                )
            counts = retry_study.export(first, folder, folder)
            self.assertNotIn("cf/", json.dumps(counts))
            self.assertNotIn("print(", json.dumps(counts))
            result = retry_study.summarize(counts, 100)
            self.assertEqual(result["eligible"], 1)
            self.assertEqual(result["results"]["rewrite-greedy"]["passes"], 1)
            self.assertIsNone(
                result["contrasts"]["rewrite-greedy vs repair-greedy"]["retry_ci95_pp"]
            )
            self.assertIn("Problem only", retry_study.display(result))
            for changes in (
                dict(adapter_sha256="7" * 64),
                dict(adapter_config_sha256="0" * 64),
                dict(dependencies=dict(first_settings["dependencies"], peft="0.17")),
            ):
                (original / "run.json").write_text(json.dumps(dict(first_settings, **changes)))
                with self.assertRaisesRegex(ValueError, "Models"):
                    retry_study.export(first, folder, folder)
            (original / "run.json").write_text(json.dumps(first_settings))
            source = first_part.read_text()
            first_part.write_text(source.replace("print(3)", "print(8)"))
            first_part.with_suffix(".sha256").write_text(predict.file_hash(first_part))
            with self.assertRaisesRegex(ValueError, "Scored first"):
                retry_study.export(first, folder, folder)
            first_part.write_text(source)
            first_part.with_suffix(".sha256").write_text(predict.file_hash(first_part))
            (folder / arm / "run.json").write_text(
                json.dumps(dict(settings, adapter_sha256="a" * 64))
            )
            with self.assertRaisesRegex(ValueError, "Models"):
                retry_study.export(first, folder, folder)

    def test_retry_aggregate_pairs_contests_and_validates_counts(self):
        groups = [[2, 1, 1, *([[0, 1, 0, 4], [1, 0, 0, 6], [0, 0, 1, 3]] * 2)] for _ in range(3)]
        counts = dict(
            version=1,
            split="dev",
            budget=64,
            temperature=0.75,
            columns=retry_study.COLUMNS,
            arms=retry_study.ARMS,
            contests=groups,
        )
        results = retry_study.summarize(counts, 100)
        item = results["contrasts"]["rewrite-greedy vs repair-greedy"]
        self.assertEqual(item["extra_passes"], 3)
        self.assertEqual(item["retry_ci95_pp"], [100, 100])
        self.assertEqual(item["final_delta_pp"], 50)
        for invalid in (
            [2, 1, 1, [3, 0, 0, 1], *groups[0][4:]],
            [2, 1, 2, *groups[0][3:]],
            [0, 0, 0],
        ):
            with self.subTest(row=invalid), self.assertRaises(ValueError):
                retry_study.summarize(dict(counts, contests=[invalid]), 100)

    def test_controlled_retries_match_batches_and_hide_excluded_fields(self):
        rows = [
            dict(
                id=str(i),
                trial=0,
                problem="problem " + ("x" * i),
                code="print(8765)" + " " * i,
                feedback="Expected 94",
                split="dev",
                hidden="never send",
            )
            for i in range(6)
        ]
        hashes = set()
        plans = []
        for strategy in ("repair", "rewrite", "resample"):
            args = SimpleNamespace(
                strategy=strategy, trials=1, seed=95171, batch=2, token_budget=2048
            )
            trials, fingerprint = predict.retry_batches(Tok(), rows, args)
            self.assertEqual(len(trials[0]), 3)
            hashes.add(fingerprint)
            plans.append([(seed, [r["id"] for r in group]) for seed, group in trials[0]])
            for _, group in trials[0]:
                for item in group:
                    self.assertNotIn("never send", str(item))
                    self.assertNotIn("feedback", item)
                    self.assertNotIn("code", item)
                    self.assertEqual("print(8765)" in item["text"], strategy == "repair")
                    self.assertEqual("Expected 94" in item["text"], strategy != "resample")
        self.assertEqual(len(hashes), 1)
        self.assertEqual(plans[0], plans[1])
        self.assertEqual(plans[1], plans[2])
        self.assertEqual(len({s for s, _ in plans[0]}), 3)
        args.batch = 1
        self.assertNotIn(predict.retry_batches(Tok(), rows, args)[1], hashes)

    def test_teacher_requests_are_train_only_and_contain_no_cases(self):
        q = dict(id="problem", problem="Print the sum.", split="train")
        predict.check_teacher_requests([q], False, False)
        for rows, adapter, repair in [
            ([q], True, False),
            ([q], False, True),
            ([dict(q, split="dev")], False, False),
            ([dict(q, hidden=[])], False, False),
            ([], False, False),
        ]:
            with self.assertRaisesRegex(ValueError, "teacher"):
                predict.check_teacher_requests(rows, adapter, repair)
        tok = SimpleNamespace(eos_token_id=coder.END_IDS[0], pad_token_id=coder.END_IDS[1])
        net = SimpleNamespace(
            config=SimpleNamespace(model_type="qwen2", num_hidden_layers=28, hidden_size=3584)
        )
        predict.check_teacher_model(tok, net)
        with self.assertRaises(ValueError):
            coder.check_model(tok, net)
        net.config.hidden_size = 2048
        with self.assertRaises(ValueError):
            predict.check_teacher_model(tok, net)

    def test_7b_reference_is_greedy_and_separate_from_teacher_and_adapter_runs(self):
        q = dict(id="one", split="test", problem="Print the sum.")
        fix = dict(q, trial=0, code="print(1)", feedback="Wrong output")
        for label, rows, stage, seed in [
            ("first_decode", [q], "first", 17),
            ("retry_decode", [fix], "repair", 95171),
        ]:
            raw = dict(
                codeforge_version="0.3.0",
                reference="coder-7b-reference",
                stage=stage,
                trials=1,
                seed=17,
                effective_seed=seed,
                budget=768,
                batch=48,
                token_budget=60000,
                device="cuda",
                dtype="torch.bfloat16",
                dependencies=dict(torch="2.7", transformers="4.55"),
                base_files_sha256="e" * 64,
                adapter_config_sha256=None,
                adapter_sha256=None,
                schedule="greedy",
                temperature=0.0,
                input_sha256=digest(rows),
            )
            with patch.dict("sys.modules", predict=predict):
                protocol = replay.decoding_protocol(raw, rows)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "raw.jsonl"
                    dump(path, rows, lines=True)
                    dump(sidecar(path), manifest(path, protocol))
                    self.assertEqual(read_protocol(path), protocol)
                    altered = copy.deepcopy(protocol)
                    altered[label]["temperature"] = 0.5
                    with self.assertRaisesRegex(ValueError, "decoding settings"):
                        manifest(path, altered)
                result = protocol[label]
                self.assertEqual(result["profile"], "coder-7b-reference")
                self.assertIsNone(result["lora"])
                for change in (
                    dict(adapter_sha256="c" * 64),
                    dict(teacher="coder-7b-teacher"),
                    dict(reference="coder-3b"),
                    dict(input_sha256="b" * 64),
                    dict(trials=2),
                ):
                    with self.subTest(change=change), self.assertRaises(ValueError):
                        replay.decoding_protocol(dict(raw, **change), rows)
        for invalid in (
            [],
            [dict(q, hidden=[])],
            [dict(q, split="train")],
            [q, q],
            [q, dict(q, id="two", split="dev")],
            [dict(q, problem="")],
            [dict(fix, trial=1)],
            [dict(fix, feedback="")],
        ):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "reference"):
                predict.check_reference_requests(
                    invalid, repair=bool(invalid and "trial" in invalid[0]), trials=1
                )

    def test_controlled_prediction_metadata_and_replay(self):
        feedback = replay.failures([TASK], [attempt(TASK, 0, BAD)], 1)
        cfg = dict(
            codeforge_version="0.3.0",
            stage="repair",
            trials=1,
            seed=8,
            effective_seed=8,
            budget=64,
            batch=2,
            token_budget=1200,
            device="cpu",
            dtype="torch.float32",
            dependencies=dict(torch="2.7", transformers="4.55"),
            base_files_sha256="e" * 64,
            schedule="sample",
            temperature=0.75,
            strategy="rewrite",
            plan_sha256="a" * 64,
            input_sha256=digest(feedback),
        )
        p = replay.decoding_protocol(cfg, feedback)
        self.assertEqual(p["strategy"], "rewrite")
        self.assertEqual(p["retry_decode"]["batch"]["plan_sha256"], "a" * 64)
        for change in (
            dict(effective_seed=17),
            dict(strategy="unknown"),
            dict(temperature=-10),
            dict(temperature=0),
            dict(plan_sha256="bad"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "controlled"):
                replay.decoding_protocol(dict(cfg, **change), feedback)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dump(folder / "run.json", cfg)
            part = folder / "00.jsonl"
            dump(
                part,
                [dict(id=TASK["id"], trial=0, repair=PASS["code"], tokens_out=6, stop="fence")],
                lines=True,
            )
            part.with_suffix(".sha256").write_text(predict.file_hash(part))
            rows = replay.combine(folder, feedback, "repair")
            self.assertEqual(rows[0]["retry_strategy"], "rewrite")

    def test_batched_schedule_and_feedback_binding(self):
        self.assertIsNone(replay.decoding_protocol({"stage": "first"}, []))
        settings = dict(
            codeforge_version="0.3.0",
            stage="first",
            trials=1,
            seed=77,
            effective_seed=77,
            budget=64,
            batch=4,
            token_budget=768,
            device="cpu",
            dtype="torch.float32",
            dependencies=dict(torch="2.7", transformers="4.55"),
            base_files_sha256="e" * 64,
            schedule="greedy",
            temperature=0,
        )
        first = [attempt(TASK, 0, BAD)]
        initial = replay.decoding_protocol(settings, replay.problems([TASK]))
        self.assertEqual(initial["first_decode"]["seed"], 77)
        self.assertIsNone(initial["retry_decode"])
        self.assertNotIn("lora", initial["first_decode"])
        bare = dict(settings, adapter_config_sha256=None, adapter_sha256=None)
        self.assertIsNone(replay.decoding_protocol(bare, [])["first_decode"]["lora"])
        trained = dict(settings, adapter_config_sha256="a" * 64, adapter_sha256="b" * 64)
        self.assertEqual(
            replay.decoding_protocol(trained, [])["first_decode"]["lora"],
            dict(config="a" * 64, weights="b" * 64),
        )
        for incomplete in (
            dict(settings, adapter_sha256=None),
            dict(bare, adapter_sha256="b" * 64),
            dict(trained, adapter_config_sha256=""),
        ):
            with self.assertRaisesRegex(ValueError, "adapter fingerprints"):
                replay.decoding_protocol(incomplete, [])
        for change in (
            dict(trials=2),
            dict(temperature=0.75),
            dict(effective_seed=0),
            dict(dependencies={}),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "batched"):
                replay.decoding_protocol(dict(settings, **change), [])
        multi = replay.decoding_protocol(
            dict(settings, trials=9, temperature=0.75, schedule="greedy-then-sample"), []
        )
        self.assertEqual(multi["first_decode"]["batch"]["trials"], 9)
        feedback = replay.failures([TASK], first, 1)
        retry = replay.decoding_protocol(
            dict(settings, stage="repair", effective_seed=95171), feedback
        )
        self.assertEqual(retry["retry_decode"]["seed"], 95171)
        raw = [dict(id=TASK["id"], trial=0, repair=PASS["code"])]
        jobs = frozen_jobs({TASK["id"]: TASK}, first, raw)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "retry"
            dump(path, raw, lines=True)
            dump(sidecar(path), manifest(path, retry))
            base = Path(tmp) / "first"
            dump(base, first, lines=True)
            dump(sidecar(base), manifest(base, initial))
            args = configure().parse_args(
                ["judge", "--input", str(path), "--tasks", "unused", "--out", "unused"]
            )
            with self.assertRaisesRegex(ValueError, "first-verdicts"):
                stage_protocol(args, None, jobs)
            args.first_verdicts = base
            result = stage_protocol(args, None, jobs)
            self.assertEqual(result["conditioned_on"], first_fingerprint(first))
            self.assertEqual(result["first_decode"], initial["first_decode"])
            self.assertEqual(result["retry_decode"], retry["retry_decode"])
            for key in ("code", "feedback"):
                shifted = copy.deepcopy(jobs)
                shifted[0]["first"][key] += "changed"
                with self.assertRaisesRegex(ValueError, "feedback"):
                    stage_protocol(args, None, shifted)

    def test_sampled_pass_at_excludes_greedy_retries_and_preserves_contests(self):
        # Four sampled submissions. The first model passes only on greedy and retries.
        x = dict(first=1, greedy=1, attempts=5, eligible=4, fixed=4, timeouts=0, copies=0)
        y = dict(x, first=2, greedy=0, eligible=3, fixed=0)
        row = dict(base=x, adapter=y)
        groups = [[row, row], [dict(base=x, adapter=x)]]
        curve = summarize.sampled_pass_at(groups, [1, 2, 4], 100)
        self.assertEqual(curve, summarize.sampled_pass_at(groups, [1, 2, 4], 100))
        self.assertEqual(curve["samples_per_task"], 4)
        for p, score in zip(curve["estimates"], (1 / 2, 5 / 6, 1)):
            self.assertEqual(p["base"], 0)
            self.assertAlmostEqual(p["adapter"], 2 * score / 3)
            self.assertAlmostEqual(p["delta_pp"], 200 * score / 3)
            self.assertAlmostEqual(p["ci95_pp"][0], 0)
            self.assertAlmostEqual(p["ci95_pp"][1], 100 * score)
        one = summarize.sampled_pass_at([[row]], [1], 100)
        self.assertIsNone(one["estimates"][0]["ci95_pp"])
        summary = summarize.aggregate(groups, 100)
        self.assertIn("pass@2", summarize.display(dict(summary, sampled_pass_at=curve)))
        for ks in ([], [True], [0], [5], [1, 1], [1.5]):
            with self.assertRaises(ValueError):
                summarize.sampled_pass_at(groups, ks, 100)

    def test_published_counts_without_install(self):
        folder = Path(compare.__file__).parent / "results"
        env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
        proc = subprocess.run(
            [
                sys.executable,
                "-S",
                str(folder.parent / "summarize.py"),
                str(folder / "contest-counts.json"),
                "--json",
            ],
            cwd=folder,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        result = json.loads(proc.stdout)
        expected = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        intervals = json.loads((folder / "paired.json").read_text(encoding="utf-8"))
        for k in ("tasks", "contests", "fixed_tasks", "fixed_contests", "draws", "seed"):
            self.assertEqual(result["paired"][k], intervals[k])
        for key, bounds in intervals["ci95_pp"].items():
            self.assertAlmostEqual(
                result["paired"]["delta_pp"][key], intervals["delta_pp"][key], places=8
            )
            for a, b in zip(result["paired"]["ci95_pp"][key], bounds):
                self.assertAlmostEqual(a, b, places=8)
        for name in ("base", "adapter"):
            for field, source in (
                ("first", "first_passes"),
                ("final", "final_passes"),
                ("covered", "first_covered_tasks"),
                ("eligible", "visible_failures"),
                ("fixed", "repair_passes"),
                ("copies", "copies"),
            ):
                self.assertEqual(result[name][field], expected[name][source])
            self.assertEqual(result[name]["timeouts"], expected[name]["first_statuses"]["timeout"])
        frozen = expected["adapter_on_base"]
        self.assertEqual(result["fixed"]["adapter_successes"], frozen["repair_passes"])
        self.assertAlmostEqual(result["fixed"]["adapter_macro"], frozen["repair_task_macro"])
        self.assertEqual(result["fixed"]["adapter_copies"], frozen["copies"])

    def test_public_counts_reconstruct_primary_results(self):
        counts = dict(first=0, greedy=0, attempts=2, eligible=2, fixed=0, timeouts=0, copies=1)
        row = dict(
            base=counts,
            adapter=dict(counts, first=1, eligible=1, fixed=1),
            adapter_fixed=1,
            adapter_fixed_copies=0,
        )
        result = summarize.aggregate([[row], [row]], 100)
        self.assertEqual(result["adapter"]["final"], 4)
        self.assertEqual(result["adapter"]["final_covered"], 2)
        self.assertEqual(result["paired"]["delta_pp"]["final_coverage"], 100.0)
        self.assertEqual(result["fixed"]["adapter_macro"], 0.5)
        self.assertEqual(result["coverage"]["gained"], 2)
        self.assertIn("2/4 (50.00%)", summarize.display(result))
        for data in (
            [],
            [[]],
            [[{}]],
            [[dict(row, adapter_fixed=3)]],
            [[dict(row, adapter=dict(counts, greedy=1))]],
            [[dict(row, base=dict(counts, first=True))]],
        ):
            with self.assertRaises(ValueError):
                summarize.aggregate(data, 100)

    def test_raw_first_pool_and_verified_self_repairs(self):
        task = dict(TASK, split="train")
        checks = [
            attempt(task, i, x, y)
            for i, (x, y) in enumerate(((BAD, PASS), (PASS, None), (HIDDEN, None)))
        ]
        raw = [
            dict(id=r["id"], trial=r["trial"], first=r["first"]["code"], tokens_out=5, stop="fence")
            for r in checks
        ]
        data, _ = review.pools(raw, checks, copy.deepcopy(checks), self_repairs=True)
        self.assertEqual([len(data[k]) for k in ("first", "states", "self")], [3, 1, 1])
        self.assertEqual(data["states"][0]["cases_sha256"], case_digest(task))
        self.assertNotIn("hidden", str(data))
        self.assertEqual(curate.repairs(data["self"], (1, 0, 0))[0]["target"], PASS["code"])
        self.assertEqual(curate.preferences(data["first"], 1)[0]["target"], PASS["code"])
        alt = copy.deepcopy(checks)
        alt[0]["first"]["status"] = "timeout"
        data, excluded = review.pools(raw, checks, alt, self_repairs=True)
        self.assertEqual(excluded["unstable_first"], 1)
        self.assertFalse(data["states"])
        with self.assertRaises(ValueError):
            review.pools(raw, checks, checks[:-1])
        with self.assertRaises(ValueError):
            review.pools([dict(raw[0], first="other"), *raw[1:]], checks, checks)
        with self.assertRaises(ValueError):
            review.pools(raw, checks, [dict(r, split="test") for r in checks])

    def test_cases_follow_all_training_pools_and_proofs(self):
        task = dict(TASK, split="train")
        rows = [attempt(task, 0, BAD, PASS), attempt(task, 1, PASS)]
        raw = [
            dict(id=r["id"], trial=r["trial"], first=r["first"]["code"], tokens_out=5, stop="eos")
            for r in rows
        ]
        pools, _ = review.pools(raw, rows, copy.deepcopy(rows), self_repairs=True)
        evidence = []
        selected = {
            "sft": curate.repairs(pools["self"], (1, 0, 0)),
            "grpo": pools["states"],
            "dpo": curate.preferences(pools["first"], 1, evidence=evidence),
            "evidence": evidence,
        }
        for pool in selected.values():
            self.assertEqual(pool[0]["cases_sha256"], case_digest(task))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {key: root / key for key in (*selected, "tasks")}
            for key, data in dict(selected, tasks=[task]).items():
                dump(files[key], data, lines=True)
            audit = prepare.convert(files, root / "ok", strict_cases=True)
            for key in ("sft", "grpo", "dpo"):
                self.assertEqual(audit["case_provenance"][key]["catalog_matched"], 1)
                saved = read_jsonl(root / "ok" / (key + ".jsonl"))
                self.assertEqual(saved[0]["cases_sha256"], case_digest(task))
            for key in ("sft", "dpo", "evidence", "grpo", "tasks"):
                data = read_jsonl(files[key])[0]
                for change in ("changed", "missing"):
                    modified = data.copy()
                    if key == "tasks":
                        modified["casefold"] = True
                    elif change == "changed":
                        modified["cases_sha256"] = "0" * 64
                    else:
                        del modified["cases_sha256"]
                    files[key].write_text(json.dumps(modified))
                    with self.subTest(key=key, change=change), self.assertRaises(ValueError):
                        prepare.convert(files, root / "bad")
                    self.assertFalse((root / "bad").exists())
                files[key].write_text(json.dumps(data))

    def test_non_grpo_case_drift_and_incomplete_catalog(self):
        task = dict(TASK, split="train")
        different = dict(task, id="another", problem="A separate problem")
        repair = dict(
            REPAIR, id=task["id"], problem=task["problem"], cases_sha256=case_digest(task)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {key: root / key for key in ("tasks", "sft", "dpo", "grpo")}
            dump(files["tasks"], [different], lines=True)
            dump(files["sft"], [repair], lines=True)
            dump(files["dpo"], [dict(repair, rejected="print(0)")], lines=True)
            dump(
                files["grpo"],
                [dict(repair, id=different["id"], problem=different["problem"])],
                lines=True,
            )
            audit = prepare.convert(files, root / "ok")
            self.assertEqual(audit["case_provenance"]["sft"]["fingerprint_only"], 1)
            with self.assertRaisesRegex(ValueError, "strict-cases"):
                prepare.convert(files, root / "strict", strict_cases=True)
            files["tasks"].unlink()
            dump(files["tasks"], [different, dict(task, output_kib=128)], lines=True)
            with self.assertRaisesRegex(ValueError, "SFT"):
                prepare.convert(files, root / "bad")

    def test_resume_rejects_corrupted_or_duplicate_output(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "00.jsonl"
            row = {"id": "x", "trial": 0}
            dump(file, [row], lines=True)
            marker = file.with_suffix(".sha256")
            marker.write_text(predict.file_hash(file), encoding="ascii")
            predict.verify_trial(file, [row], 0)
            file.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                predict.verify_trial(file, [row], 0)
            marker.write_text(predict.file_hash(file), encoding="ascii")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                predict.verify_trial(file, [row], 0)

    def test_questions_and_failure_allowlist(self):
        first = [attempt(TASK, i, x) for i, x in enumerate((BAD, HIDDEN, INVALID, PASS))]
        inputs = replay.problems([TASK])
        self.assertEqual(set(inputs[0]), {"id", "problem", "split"})
        self.assertNotIn("secret", str(predict.requests([TASK], 0, False)))
        retries = replay.failures([TASK], first, 4)
        self.assertEqual(len(retries), 1)
        self.assertEqual(set(retries[0]), {"id", "problem", "split", "trial", "code", "feedback"})
        self.assertNotIn("private", str(retries))
        self.assertEqual(predict.requests(retries, 1, True), [])
        for rows in (
            first[:-1],
            first + [first[0]],
            [dict(first[0], cases_sha256="0" * 64), *first[1:]],
        ):
            with self.assertRaises(ValueError):
                replay.failures([TASK], rows, 4)

    def test_prediction_files_check_grid_and_input(self):
        inputs = replay.problems([TASK])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            meta = dict(stage="first", input_sha256=digest(inputs), trials=1, budget=768)
            dump(path / "run.json", meta)
            row = {
                "id": TASK["id"],
                "trial": 0,
                "tokens_out": 4,
                "stop": "fence",
                "first": "print(4)",
            }
            dump(path / "00.jsonl", [row], lines=True)
            self.assertEqual(replay.combine(path, inputs, "first"), [row])
            (path / "run.json").write_text(
                json.dumps(dict(meta, base_files_sha256="f" * 64)), encoding="ascii"
            )
            with self.assertRaisesRegex(ValueError, "checksum"):
                replay.combine(path, inputs, "first")
            marker = path / "00.sha256"
            marker.write_text(predict.file_hash(path / "00.jsonl"), encoding="ascii")
            self.assertEqual(replay.combine(path, inputs, "first"), [row])
            marker.write_text("0" * 64, encoding="ascii")
            with self.assertRaisesRegex(ValueError, "checksum"):
                replay.combine(path, inputs, "first")
            with self.assertRaises(ValueError):
                replay.combine(path, [dict(inputs[0], problem="other")], "first")
            for wrong in (
                [],
                [row, row],
                [dict(row, trial=1)],
                [dict(row, first="")],
                [dict(row, stop="length", first="")],
                [dict(row, tokens_out=769)],
            ):
                with self.assertRaises(ValueError):
                    replay.check_part(wrong, {TASK["id"]}, 0, "first", 768)

    def test_both_comparisons_and_contest_bootstrap(self):
        a, b, c = [], [], []
        for i, task_id in enumerate(("cf/111/A", "cf/111/B", "cf/222/B")):
            t = dict(TASK, id=task_id, problem=f"Task {i}")
            a.extend([attempt(t, 0, BAD, BAD), attempt(t, 1, HIDDEN)])
            b.extend([attempt(t, 0, PASS), attempt(t, 1, HIDDEN)])
            c.extend([attempt(t, 0, BAD, PASS), attempt(t, 1, HIDDEN)])
        counts, summary = compare.paired(a, b, c, 2)
        self.assertNotIn("cf/", json.dumps([counts, summary]))
        stats = compare.bootstrap(counts, 100)
        self.assertEqual((stats["tasks"], stats["contests"]), (3, 2))
        self.assertEqual(stats["ci95_pp"]["first_rate"], [50.0, 50.0])
        self.assertEqual(stats["delta_pp"]["fixed_repair_macro"], 100.0)
        self.assertEqual(stats["delta_pp"]["fixed_copy_macro"], -100.0)
        self.assertEqual(stats, compare.bootstrap(counts, 100))
        own, own_summary = compare.paired(a, b, None, 2)
        self.assertNotIn("adapter_on_base", own_summary)
        self.assertEqual(set(own[0][0]), {"base", "adapter"})
        independent = summarize.aggregate(own, 100)
        self.assertIsNone(independent["fixed"])
        self.assertIn("No frozen-error run", summarize.display(independent))
        self.assertNotIn("fixed_repair_macro", independent["paired"]["delta_pp"])
        for field in ("first_rate", "final_rate", "coverage", "first_timeout_rate"):
            self.assertEqual(independent["paired"]["ci95_pp"][field], stats["ci95_pp"][field])
        with self.assertRaisesRegex(ValueError, "Cannot mix"):
            compare.bootstrap([counts[0], own[1]], 100)
        with self.assertRaisesRegex(ValueError, "identical"):
            compare.paired(a, b, [dict(c[0], first=dict(BAD, feedback="different")), *c[1:]], 2)
        with self.assertRaises(ValueError):
            compare.paired(a, b, c[:-1], 2)

    def test_curation_priorities_and_split(self):
        other = dict(REPAIR, origin="archived")
        first = curate.repairs([REPAIR, other], (1, 0, 0))
        self.assertEqual(first[0]["origin"], "student-self")
        with self.assertRaises(ValueError):
            curate.repairs([REPAIR, other], (1, 0, 1))
        with self.assertRaises(ValueError):
            curate.repairs([dict(REPAIR, split="dev")], (1, 0, 0))
        good = dict(
            BASE,
            kind="first",
            code="print(2)",
            status="pass",
            tokens_out=10,
            public_ok=True,
            checks=2,
        )
        wrong = dict(good, code="print(1)", public_ok=False, status="wrong_answer")
        hidden = dict(wrong, code="print(4)", public_ok=True, tokens_out=11, checks=1)
        pair = curate.preferences([good, wrong, hidden], 1)[0]
        self.assertEqual(pair["rejected"], hidden["code"])
        for bad in (
            dict(wrong, tokens_out=15),
            dict(wrong, checks=1),
            dict(wrong, code="print( 2 )"),
            dict(wrong, split="test"),
        ):
            with self.assertRaises(ValueError):
                curate.preferences([good, bad], 1)

    def test_curation_verdicts_survive_conversion(self):
        good = dict(
            BASE,
            kind="first",
            code="print(2)",
            status="pass",
            tokens_out=10,
            public_ok=True,
            checks=2,
        )
        wrong = dict(good, code="print(3)", status="wrong_answer", public_ok=False)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            paths = {k: folder / k for k in ("sft", "grpo", "dpo", "tasks", "evidence")}
            dump(paths["sft"], [REPAIR], lines=True)
            dump(paths["grpo"], [REPAIR], lines=True)
            dump(paths["tasks"], [dict(TASK, **BASE)], lines=True)
            pool = folder / "first"
            dump(pool, [good, wrong], lines=True)
            cmd = [
                curate.__file__,
                "dpo",
                "--pool",
                str(pool),
                "--limit",
                "1",
                "--out",
                str(paths["dpo"]),
                "--evidence",
                str(paths["evidence"]),
            ]
            with patch("sys.argv", cmd):
                curate.main()
            proofs = read_jsonl(paths["evidence"])
            self.assertEqual(len(proofs), 1)
            self.assertNotIn("print(", json.dumps(proofs))
            self.assertTrue(proofs[0]["rejected"]["confirmed"])
            stats = prepare.convert(paths, folder / "result")
            self.assertTrue(stats["verified_generation_lengths"])
            self.assertEqual(stats["hidden_only_negatives"], 0)
            with patch("sys.argv", cmd), self.assertRaises(SystemExit), patch("sys.stderr"):
                curate.main()
            self.assertEqual(read_jsonl(paths["evidence"]), proofs)

    def test_preference_proof_rejects_altered_lengths_and_labels(self):
        good = dict(
            BASE,
            kind="first",
            code="print(2)",
            status="pass",
            tokens_out=10,
            public_ok=True,
            checks=2,
        )
        hidden = dict(good, code="print(1)", status="wrong_answer", tokens_out=11, checks=1)
        proofs = []
        pairs = curate.preferences([hidden, good], 1, evidence=proofs)
        self.assertEqual(prepare.pair_evidence(pairs, proofs), 1)
        self.assertFalse(proofs[0]["rejected"]["confirmed"])
        for key, value in (
            ("tokens_out", 12),
            ("ast_sha", "0" * 64),
            ("code_sha", "0" * 64),
            ("public_ok", False),
            ("status", "pass"),
            ("confirmed", 1),
        ):
            altered = copy.deepcopy(proofs)
            altered[0]["rejected"][key] = value
            with self.assertRaises(ValueError):
                prepare.pair_evidence(pairs, altered)
        with self.assertRaises(ValueError):
            prepare.pair_evidence([dict(pairs[0], target_tokens=9)], proofs)
        with self.assertRaises(ValueError):
            prepare.pair_evidence(pairs * 2, proofs * 2)
        left = []
        with self.assertRaises(ValueError):
            curate.preferences([good, hidden], 2, evidence=left)
        self.assertEqual(left, [])
        conflicting = dict(hidden, code="print( 2 )")
        with self.assertRaises(ValueError):
            curate.preferences([good, conflicting, hidden], 1)

    def test_prepare_and_overlap_guards(self):
        with tempfile.TemporaryDirectory() as d:
            here = Path(d)
            paths = {k: here / k for k in ("sft", "grpo", "tasks", "dpo")}
            dump(paths["sft"], [REPAIR], lines=True)
            dump(paths["grpo"], [REPAIR], lines=True)
            dump(
                paths["tasks"],
                [dict(TASK, id="a", problem=BASE["problem"], split="train")],
                lines=True,
            )
            pair = dict(BASE, target="print(2)", rejected="print(1)")
            dump(paths["dpo"], [pair], lines=True)
            result = prepare.convert(paths, here / "out")
            self.assertEqual(result["rows"], {"sft": 1, "grpo": 1, "dpo": 1})
            self.assertFalse(result["verified_generation_lengths"])
            self.assertIn("cases_sha256", read_jsonl(here / "out/grpo.jsonl")[0])
            (here / "grpo").write_text(
                json.dumps(dict(REPAIR, cases_sha256="0" * 64)), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "original judged failure"):
                prepare.convert(paths, here / "wrong-cases")
            self.assertFalse((here / "wrong-cases").exists())
            (here / "grpo").write_text(json.dumps(REPAIR), encoding="utf-8")
            hold = here / "hold"
            dump(hold, [dict(TASK, problem=BASE["problem"])], lines=True)
            with self.assertRaises(ValueError):
                prepare.convert(paths, here / "bad", hold)
            self.assertFalse((here / "bad").exists())
            for split in ("test", None):
                (here / "dpo").write_text(json.dumps(dict(pair, split=split)), encoding="utf8")
                with self.assertRaises(ValueError):
                    prepare.convert(paths, here / "bad")
            with self.assertRaises(ValueError):
                prepare.grpo_tasks([dict(TASK, id="a", split="train", float=True)], [REPAIR])
            with self.assertRaises(ValueError):
                prepare.pair_evidence([pair], [])

    def test_bootstrap_respects_task_weights_and_undefined_subsets(self):
        row = {
            "base": dict(first=0, greedy=0, attempts=1, eligible=0, fixed=0, timeouts=0, copies=0),
            "adapter": dict(
                first=1, greedy=1, attempts=1, eligible=0, fixed=0, timeouts=0, copies=0
            ),
            "adapter_fixed": 0,
            "adapter_fixed_copies": 0,
        }
        null = copy.deepcopy(row)
        null["adapter"]["first"] = 0
        with self.assertRaisesRegex(ValueError, "Impossible"):
            compare.bootstrap([[row, row], [null]], 100, 17)
        null["adapter"]["greedy"] = 0
        stats = compare.bootstrap([[row, row], [null]], 100, 17)
        self.assertAlmostEqual(stats["delta_pp"]["first_rate"], 200 / 3)
        self.assertNotIn("fixed_repair_macro", stats["delta_pp"])
        self.assertEqual(compare.bootstrap([[row]], 100)["ci95_pp"], {})
