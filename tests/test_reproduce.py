"""Check the public study tables without importing model or execution backends."""

import copy
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "recipes" / "codeforge-coder-3b"
with patch.object(sys, "path", [str(ROOT), *sys.path]), patch.dict(sys.modules):
    import reproduce


class PublicCounts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = ROOT / "results/preferences"
        cls.data = reproduce.read(base / "matrix.json")
        cls.study = reproduce.development(ROOT, "p1")
        cls.export = reproduce.read(base / "paired-seeds.json")

    def check_edit(self, change, error):
        evidence = copy.deepcopy(self.export)
        change(evidence)
        with self.assertRaisesRegex(ValueError, error):
            reproduce.reconcile(self.study, evidence, "rpo-dpo", self.data)

    def test_development_count_reconciliation(self):
        summary = self.study["outcomes"]
        self.assertEqual(summary["attempts"], 528)
        self.assertEqual(summary["fixed_errors"], 447)
        self.assertEqual(
            [summary[k]["final"] for k in ("baseline", "current", "gained", "lost")],
            [99, 101, 15, 13],
        )
        self.assertAlmostEqual(summary["delta_pp"]["final"], 200 / 528)

    def test_reject_mislabeled_denominators_and_resampling(self):
        def denominators(e):
            e["runs"][0]["fixed_errors"] += 1

        def bounds(e):
            e["bootstrap"]["ci95_pp"]["final"][0] += 0.01

        def clusters(e):
            e["bootstrap"]["groups_with_fixed_errors"] -= 1

        def seeds(e):
            e["runs"][1]["training_seed"] = 17

        def marginal(e):
            e["runs"][2]["baseline"]["first"] += 1

        for edit, error in [
            (denominators, "denominators"),
            (bounds, "interval"),
            (clusters, "bootstrap"),
            (seeds, "paired evaluation"),
            (marginal, "Counts"),
        ]:
            with self.subTest(error=error):
                self.check_edit(edit, error)

    def test_reject_impossible_transitions_even_when_net_change_matches(self):
        def cannot_lose_more_than_passed(e):
            row = e["runs"][0]
            for k in ("gained", "lost"):
                row[k]["final"] += row["baseline"]["final"] + 1

        def mismatched_pool(e):
            for k in ("gained", "lost"):
                e["pooled"][k]["fixed"] += 1

        self.check_edit(cannot_lose_more_than_passed, "Infeasible")
        self.check_edit(mismatched_pool, "Pooled")

    def test_python_only_development_replay(self):
        raw = subprocess.check_output(
            [
                sys.executable,
                "-B",
                "-S",
                str(ROOT / "reproduce.py"),
                "--dev-only",
                "--json",
            ],
            text=True,
        )
        report = json.loads(raw)
        self.assertEqual(set(report), {"training", "selection", "development", "stability"})
        self.assertEqual(
            report["training"],
            {"fits": 34, "updates": 4218, "selected": 12, "successful_seconds": 23564},
        )
        self.assertEqual(set(report["development"]), {"p1", "p2", "p3", "p4"})
        self.assertIn(report["selection"]["main"], ("p3", "p4"))

    def test_recheck_reconciles_shared_controls_and_excludes_inconsistent_bounds(self):
        tool = reproduce.verify_stability
        summary = tool.development(ROOT, "p12")
        self.assertEqual(summary["policies"], 30)
        self.assertEqual(summary["passes_confirmed"], 413)
        self.assertEqual(summary["timeouts_passing"], 3)
        study = tool.read(ROOT / "results/preferences/stability.json")
        counts = tool.labeled(self.data, "")
        name = "dpo17-fixed"
        record = study["policies"][name]
        updated = study["sensitivity"][name]
        for key in (
            "first_original",
            "final_confirmed",
            "unknown_retries",
            "retry_calls",
        ):
            wrong = dict(updated)
            wrong[key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                tool.policy(counts[name], record, wrong)

    def test_shared_solver_requires_feasible_overlap_per_contest(self):
        tool = reproduce.verify_roles
        index = {
            "p3solver17/p3solver17": 0,
            "p3solver17/simpo17": 1,
            "base/p3solver17": 2,
            "base/simpo17": 3,
        }
        block = [
            [6, 2, 3, 1, 0, 0, 1, 1, 0],
            [6, 2, 3, 1, 0, 0, 2, 0, 0],
            [6, 2, 4, 0, 0, 0, 3, 0, 0],
            [6, 2, 4, 0, 0, 0, 3, 1, 0],
        ]
        co = [0, 0, 0, 2, 0, 0]
        row = tool.numbers(block, index, "simpo", 17, co)
        stats = tool.changes(row)
        self.assertAlmostEqual(stats["final"], 100 / 6)
        self.assertAlmostEqual(stats["solver_repair"], 100 / 3)
        self.assertAlmostEqual(stats["fixed"], 0)
        self.assertAlmostEqual(stats["repair_gain_gap"], 100 / 3)
        for pos, impossible in ((0, 2), (3, 1), (5, -1)):
            corrupt = co.copy()
            corrupt[pos] = impossible
            with self.assertRaisesRegex(ValueError, "overlap"):
                tool.numbers(block, index, "simpo", 17, corrupt)

    def test_likelihood_rates_need_consistent_counts_and_signs(self):
        tool = reproduce.likelihood_summary
        values = [-0.8, -1.2, 0.4, 0.75, 0.5, 0.5]
        row = [values[:3] + [0.0] * 3] + [values.copy() for _ in tool.POLICIES[1:]]
        tool.validate_row(row, 4)
        for i, key, value in (
            (0, 3, 0.25),  # SFT compared with itself
            (1, 2, 0.41),  # mismatched margin
            (2, 4, 0.8),  # fractional pair
            (3, 5, 0.0),  # events with 3 and 2 hits cannot be disjoint in a pool of 4
            (4, 5, 0.75),  # intersection larger than one side
            (5, 0, float("nan")),
        ):
            corrupt = copy.deepcopy(row)
            corrupt[i][key] = value
            with self.subTest(policy=i), self.assertRaises(ValueError):
                tool.validate_row(corrupt, 4)

    def test_likelihood_uses_matched_prompts_and_equal_problem_weights(self):
        tool = reproduce.likelihood_summary
        data = tool.read(ROOT / "results/likelihood/task-means.json")
        protocol = (ROOT / "results/likelihood/protocol.md").read_bytes()
        views = tool.prepare(protocol, data)
        self.assertEqual(
            {k: len(rows) for k, rows in views.items()},
            {"problem": 440, "repair": 440, "additional": 31},
        )
        self.assertEqual(sum(row[0] for row in data["samples"]["training"]), 1696)
        problem = views["problem"][0]
        repair = views["repair"][0]
        changes = tool.effects(problem, repair)
        for pos, field in [(2, 1), (3, 0)]:
            dpo = repair["dpo"][field] - problem["dpo"][field]
            public = repair["public"][field] - problem["public"][field]
            self.assertAlmostEqual(changes[pos], public - dpo)
        with self.assertRaisesRegex(ValueError, "settings"):
            tool.prepare(protocol + b" ", data)
        data["samples"]["training"].pop()
        with self.assertRaisesRegex(ValueError, "tasks"):
            tool.prepare(protocol, data)

    def test_positive_penalty_counts_weight_problems_equally(self):
        tool = reproduce.verify_positive
        first = [
            1,
            [[int(p.startswith("dpop")), 0, -0.02, 0.02] for p in tool.POLICIES],
        ]
        second = [3, [[0, 0, 0.02, 0.12] for p in tool.POLICIES]]
        out = tool.summary([first, second], draws=100)
        self.assertEqual(out["estimates"]["dpop"]["decline_pp"], 50.0)
        self.assertEqual(out["contrasts"]["dpop-dpo/decline_pp"]["change"], 50.0)
        self.assertAlmostEqual(out["estimates"]["rpo"]["chosen_nats"], 0.0)
        for down, both in [(0, 1), (2, 0), (True, 0), (-1, 0)]:
            first[1][0][:2] = [down, both]
            with self.assertRaisesRegex(ValueError, "Impossible"):
                tool.summary([first, second], draws=2)

    def test_positive_grid_checks_optimisation_and_parent_identity(self):
        tool = reproduce.verify_positive
        reader = tool.read
        for field in ("parent", "settings", "token_digest", "steps"):

            def edited(path, key=field):
                data = reader(path)
                if path.name == "training-counts.json":
                    if key == "settings":
                        data["p6dpop17"]["settings"]["dpop_lambda"] = 0.0
                    else:
                        data["p6dpop17"][key] = None
                return data

            with (
                self.subTest(field=field),
                patch.object(tool, "read", edited),
                self.assertRaises(ValueError),
            ):
                tool.training(ROOT)

    def test_additional_case_check_preserves_coverage_and_original_margins(self):
        tool = reproduce.verify_additional
        folder = ROOT / "results/external"
        raw = tool.read(folder / "matrix.json")
        plan = tool.read(folder / "checkpoints.json")
        record = tool.read(folder / "additional.json")

        def change_block(data):
            data["contests"][0][1][0][0] += 500

        def change_uncovered(data):
            data["audit"]["policies"]["base/base"]["final"]["uncovered"] += 1

        def change_verdict(data):
            data["audit"]["unique_outcomes"]["pass"] += 1

        def change_covered(data):
            data["contests"][0][0] = 417

        for edit in (change_block, change_uncovered, change_verdict, change_covered):
            data = copy.deepcopy(record)
            edit(data)
            with self.subTest(edit=edit.__name__), self.assertRaises(ValueError):
                tool.summarize(raw, plan, data)

    def test_specification_pairs_keep_seeds_together_and_match_replays(self):
        tool = reproduce.verify_specifications
        data = {m: {t: ["FFFF0"] * 8 for t in tool.TOPICS} for m in tool.NAMES}
        for model in tool.GROUPS["p7rbroad"]:
            data[model]["grid"][4] = "PPTP0"
        for model in tool.GROUPS["p7rspread"]:
            data[model]["string"][1] = "PTPP0"
        summary = tool.summarize(data)
        self.assertEqual(summary["counts"]["p7rbroad"]["grid"]["both"], 3)
        self.assertEqual(summary["counts"]["p7rbroad"]["all"]["confirmed_both"], 0)
        self.assertEqual(summary["counts"]["p7rspread"]["string"]["one"], 3)
        self.assertEqual(summary["counts"]["p7rspread"]["string"]["replay_both"], 3)
        comparison = summary["contrasts"]["p7rbroad-p7rnarrow"]
        self.assertEqual((comparison["gained"], comparison["lost"]), (3, 0))
        self.assertAlmostEqual(comparison["delta_pp"], 100 / 32)
        self.assertEqual(comparison["interval"], [0.0, 300 / 32])
        for code in ("XPTP0", "FFPP1", "FFFF", "TTTT2", 123):
            with self.assertRaises(ValueError):
                tool.check_cell(code)
        data["base"]["string"].pop()
        with self.assertRaisesRegex(ValueError, "eight pairs"):
            tool.summarize(data)

    def test_coverage_rejects_changed_matching_and_parent(self):
        tool = reproduce.verify_breadth

        def changed(path):
            doc = real(path)
            if path.name == "counts.json":
                doc["summary"]["repeated_sources"] = {}
            return doc

        real = tool.read
        with (
            patch.object(tool, "read", changed),
            self.assertRaisesRegex(ValueError, "matched row"),
        ):
            tool.data(ROOT)

        def wrong_parent(path):
            doc = real(path)
            if path.name == "training-counts.json" and path.parent.name == "rpo":
                doc["p7rspread29"]["parent"] = "0" * 64
            return doc

        with (
            patch.object(tool, "read", wrong_parent),
            self.assertRaisesRegex(ValueError, "p7rspread29"),
        ):
            tool.verify(ROOT)

    def test_independent_and_supplemental_replay(self):
        text = subprocess.check_output(
            [
                sys.executable,
                "-BS",
                str(ROOT / "reproduce.py"),
                "--supplemental",
                "--json",
            ],
            text=True,
        )
        report = json.loads(text)
        self.assertEqual(report["independent"]["outcomes"]["attempts"], 416 * 3)
        extra = report["additional"]
        self.assertEqual((extra["extra_cases"], extra["extra_tasks"]), (1698, 96))
        self.assertEqual(sum(extra["outcomes"].values()) + extra["uncovered"], extra["distinct"])
        self.assertEqual(
            extra["final"]["original"]["delta_pp"],
            report["independent"]["outcomes"]["delta_pp"]["final"],
        )
        self.assertEqual(report["supplemental_training"]["fits"], 18)
        self.assertEqual(report["supplemental_training"]["updates"], 9 * (57 + 115))
        engineering = report["engineering"]
        self.assertEqual(engineering["training"]["additional_fits"], 7)
        self.assertEqual(len(engineering["training"]["comparisons"]), 8)
        self.assertEqual(len(engineering["prediction"]["clean_device_seconds"]), 6)
        self.assertEqual(
            set(engineering["prediction"]["resumed_byte_identical"]),
            {"first2", "retry4"},
        )
        self.assertEqual(report["likelihood"]["draws"], 10000)
        self.assertEqual(len(report["likelihood"]["effects"]), 5)
        self.assertEqual(set(report["retry_transfer"]), {"simpo", "p4copy"})
        self.assertEqual(
            set(report["supplemental"]),
            {
                "sft",
                "rpo",
                "positive",
                "breadth_sft",
                "breadth_rpo",
                "edits",
                "edits_rpo",
                "matched",
                "contrast_rpo",
                "contrast_dpo",
                "mutations_rpo",
                "mutations_dpo",
            },
        )
        self.assertEqual(set(report["reference7b"]), {"dev", "external"})
        self.assertEqual(len(report["modern"]["summary"]["runs"]), 10)
        self.assertEqual(report["modern_training"]["fits"], 8)
        self.assertTrue(report["runtime"]["crossover"])
        self.assertFalse(report["runtime"]["seeded_runtime_permitted"])
        self.assertEqual(report["functions"]["attempts"], 32 * 164)
        self.assertEqual(report["two_failures"]["training"]["fits"], 18)
        retain = report["retention"]
        self.assertEqual(retain["training"]["steps"], 420)
        self.assertEqual(
            retain["summary"]["runs"]["base"], report["modern"]["summary"]["runs"]["official_base"]
        )
        self.assertEqual(retain["checks"]["policies"], 8)
        mutations = report["mutations"]
        self.assertEqual(mutations["training"]["steps"], 12 * 115)
        self.assertGreaterEqual(mutations["changed"], 200)
        for method in ("rpo", "dpo"):
            study = report["supplemental"]["mutations_" + method]
            self.assertEqual(study["display_pair"], "edited-observed")
            transitions = mutations["methods"][method]["changes"][study["display_pair"]]
            for metric, (won, lost, tied) in transitions.items():
                self.assertEqual(sum((won, lost, tied)), 447 if metric.startswith("fixed") else 528)
                self.assertEqual(study["outcomes"]["gained"][metric], won)
                self.assertEqual(study["outcomes"]["lost"][metric], lost)
        self.assertEqual(report["replay"]["training"]["steps"], 15 * 115)
        checks = report["posthoc_checkpoints"]
        for key, expected in (("codeforces", (416, 367)), ("taco_training_holdout", (240, 148))):
            for values in checks[key]["contrasts"].values():
                self.assertEqual((values["final"]["denom"], values["fixed"]["denom"]), expected)
        holdout = report["replay"]["summary"]
        self.assertGreaterEqual(holdout["catalog"]["tasks"], 128)
        self.assertEqual(len(holdout["runs"]), 19)
        self.assertEqual(len(holdout["contrasts"]), 7)
        self.assertEqual(report["stability"]["replay"]["policies"], 37)
        self.assertEqual(report["modern_training"]["steps"], 2 * (105 + 3 * 115))
        for key in ("global", "optimizer"):
            self.assertEqual(report["token_training"][key]["fits"], 9)
            self.assertEqual(report["token_training"][key]["steps"], 1035)
        self.assertEqual(report["token_training"]["calibration"]["active"]["matched"]["edits"], 0)
        self.assertEqual(report["breadth"]["fits"], 15)
        self.assertGreaterEqual(report["breadth"]["covered"]["broad"], 519 + 512)
        self.assertEqual(report["specifications"]["audit"]["policies"], 17)
        for key in ("p7rbroad", "p7rnarrow", "p7rspread"):
            row = report["specifications"]["counts"][key]["all"]
            self.assertEqual(row["both"] + row["one"] + row["neither"], 96)
            self.assertEqual(row["first"], row["both"] * 2 + row["one"])
        self.assertEqual(report["positive"]["fits"], 9)
        self.assertEqual(report["positive"]["steps"], 1035)
        self.assertEqual(report["positive"]["likelihood"]["tasks"], 458)
        self.assertEqual(len(report["positive"]["likelihood"]["contrasts"]), 12)
        for rows in report["retry_transfer"].values():
            self.assertAlmostEqual(
                rows["solver_repair"]["change"] - rows["fixed"]["change"],
                rows["repair_gain_gap"]["change"],
            )
        for stage in report["supplemental"].values():
            self.assertEqual(stage["outcomes"]["attempts"], 176 * 3)
            self.assertEqual(stage["outcomes"]["fixed_errors"], 149 * 3)


class FollowupCounts(unittest.TestCase):
    def synthetic_groups(self):
        v = reproduce.verify_replay
        groups = []
        for n, errors in [(2, 1), (1, 0)]:
            rows = []
            for model in v.MODELS:
                success = int(n == 2 and model[:-2] in ("coverage", "random"))
                rows.append([success, 0, 0, int(model == "base") * errors, 0, 0, 0, 0, 0, 0])
            transitions = []
            for a, b in v.PAIRS:
                by_seed = []
                for seed in v.SEEDS:
                    left, right = (rows[v.MODELS.index(k + str(seed))][0] for k in (a, b))
                    up = max(0, left - right)
                    by_seed.append([up, up, 0, 0])
                transitions.append(by_seed)
            groups.append([[n, errors, 0, 0, 0], rows, transitions])
        return dict(
            models=list(v.MODELS),
            fields=list(v.FIELDS),
            meta=list(v.META),
            metrics=list(v.METRICS),
            pairs=[list(p) for p in v.PAIRS],
            seeds=list(v.SEEDS),
            groups=groups,
        )

    def test_replay_packing_uses_replay_lengths(self):
        mod = reproduce.verify_replay
        folder = ROOT / "results/coverage-replay"
        report = mod.training(ROOT)
        curves = mod.read(folder / "history.json")
        records = mod.read(folder / "training-counts.json")
        info = mod.inputs(ROOT)
        plan = mod.read(folder / "packing.json")
        totals = mod.check_packing(curves, plan)
        self.assertEqual(report["steps"], 1725)
        self.assertEqual(totals["extra"], report["extra_forwards"])
        self.assertEqual(totals["split_batches"], 198)
        altered = copy.deepcopy(curves)
        altered["coverage17"][0][3] += 1
        with self.assertRaisesRegex(ValueError, "packing"):
            mod.check_packing(altered, plan)
        for name, extra in [("same17", 16), ("random17", 1), ("coverage29", 17), ("rpo43", 1)]:
            trace = copy.deepcopy(curves[name])
            self.assertTrue(1 < trace[0][2] < 16)
            trace[0][3] = extra
            with self.assertRaisesRegex(ValueError, "step record"):
                mod.validate_fit(info, name, records[name], trace)

    def test_replay_source_groups_preserve_task_weights_and_seeds(self):
        v = reproduce.verify_replay
        counts = self.synthetic_groups()
        result = v.summarize(counts, dict(tasks=3, groups=2), draws=128)
        primary = result["contrasts"]["coverage-rpo"]
        self.assertAlmostEqual(primary["first"]["delta_pp"], 100 / 3)
        self.assertEqual(primary["first"]["left_only"], 3)
        self.assertEqual(primary["first"]["denominator"], 9)
        self.assertEqual(primary["first"]["valid_draws"], 128)
        self.assertEqual(primary["first"]["ci95_pp"], [0.0, 50.0])
        self.assertFalse(result["allocation_supported"])
        self.assertLess(primary["fixed"]["valid_draws"], 128)
        self.assertEqual(primary["fixed"]["denominator"], 3)
        self.assertEqual(primary["fixed"]["ci95_pp"], [0.0, 0.0])

    def test_replay_source_groups_cannot_invent_gains(self):
        v = reproduce.verify_replay
        counts = self.synthetic_groups()
        counts["groups"][0][2][0][0][0] = 2
        with self.assertRaisesRegex(ValueError, "Impossible paired"):
            v.summarize(counts, dict(tasks=3, groups=2), draws=16)
        counts = self.synthetic_groups()
        counts["groups"][0][1][0][7] = 1
        with self.assertRaisesRegex(ValueError, "Base retries"):
            v.summarize(counts, dict(tasks=3, groups=2), draws=16)

    def test_retention_positions_and_history(self):
        v = reproduce.verify_retention
        data, _ = v.inputs(ROOT)
        with self.assertRaisesRegex(ValueError, "first-answer masks"):
            v.position_budget(dict(data, shared=data["shared"] + 1))
        hist = [
            dict(step, lr=1e-5, epoch=1, steps=i, batch=i, loss=1.0, kl_sum=step["kl_rows"] * 0.01)
            for i, step in enumerate(data["batch_plan"], 1)
        ]
        result = dict(
            first_kl=dict(
                rows_per_epoch=1536, positions_per_epoch=24487, reference_forwards=775, mean_kl=0.01
            )
        )
        v.history(data, "uniform", hist, result)
        with self.assertRaisesRegex(ValueError, "Control used"):
            v.history(data, "gentle", hist, result)
        with self.assertRaisesRegex(ValueError, "denominator"):
            v.history(data, "prefix", hist, dict(first_kl=dict(result["first_kl"], mean_kl=0.02)))
        hist[1]["kl_positions"] -= 1
        with self.assertRaisesRegex(ValueError, "position plan"):
            v.history(data, "uniform", hist, result)

    def test_retention_reused_controls_include_paired_changes(self):
        v = reproduce.verify_retention
        controls = dict(
            models=["official_base", "official_sft", "other"],
            pairs=[["official_sft", "official_base"]],
            contests=[[[2], [[1], [2], [0]], [[1]]], [[1], [[1], [1], [0]], [[0]]]],
        )
        matched = dict(
            models=["base", "sft"],
            pairs=[["sft", "base"]],
            contests=[[[1], [[1], [1]], [[0]]], [[2], [[1], [2]], [[1]]]],
        )
        v.shared(matched, controls)
        matched["contests"][1][2][0][0] = 0
        with self.assertRaisesRegex(ValueError, "controls changed"):
            v.shared(matched, controls)

    def test_retention_replays_use_original_controls_and_fixed_inputs(self):
        v = reproduce.verify_retention
        prior = v.read(ROOT / "results/modern/dev-stability.json")["sensitivity"]
        current = v.read(ROOT / "results/retention/dev-stability.json")["sensitivity"]
        summary = v.read(ROOT / "results/retention/dev-summary.json")
        replay = v.sensitivity_rows(summary, prior, current)
        self.assertEqual(set(replay), set(summary["runs"]))
        self.assertEqual(
            replay["base"]["final_low"], prior["m35officialbase17-own"]["final_replay_lower"]
        )
        self.assertEqual(
            replay["prefix"]["fixed"],
            current["p14prefix17-fixed"]["retry_replay_on_original_inputs"],
        )
        for obj, key, metric in (
            (prior, "m35officialbase17-own", "first_original"),
            (current, "p14prefix17-fixed", "retry_original"),
        ):
            changed = patch.dict(obj[key], {metric: obj[key][metric] + 1})
            with changed, self.assertRaisesRegex(ValueError, "Recheck inputs"):
                v.sensitivity_rows(summary, prior, current)

    def test_retention_decisions_require_two_separate_gains(self):
        v = reproduce.verify_retention

        def item(b):
            return {"ci95_pp": [b, 3.0]}

        pair = {
            "prefix-uniform": {"first": item(1)},
            "prefix-base": {"first": item(0), "fixed": item(1)},
        }
        summary = dict(contrasts=pair, runs={"prefix": {"final": 3}, "base": {"final": 3}})
        self.assertEqual(v.decision(summary), dict(placement_gain=True, dual_gain=False))
        pair["prefix-base"]["first"] = item(1)
        self.assertTrue(v.decision(summary)["dual_gain"])
        summary["runs"]["prefix"]["final"] = 2
        self.assertFalse(v.decision(summary)["dual_gain"])

    def test_retention_repair_diagnostics_check_totals(self):
        v = reproduce.verify_retention
        row = dict(
            invalid=3,
            attempt="a",
            batches=1,
            reused=0,
            outputs="1" * 64,
            diagnostics=dict(
                output_tokens=2450,
                invalid_tokens=2304,
                stops=dict(limit=3, fence=9),
                invalid_by_stop=dict(limit=3),
            ),
        )
        v.generation(row, 12)
        with self.assertRaisesRegex(ValueError, "direct-code"):
            v.generation(row, 11)
        row["diagnostics"]["invalid_tokens"] = 2303
        with self.assertRaisesRegex(ValueError, "permitted"):
            v.generation(row, 12)

    def test_stop_counter_rejects_impossible_program_or_token_counts(self):
        v = reproduce.verify_stops
        profile = dict(
            n=176, invalid=5, parsed=170, parse_errors=1, functions=22, median_characters=340
        )
        measurements = dict(
            output_tokens=20000,
            invalid_tokens=3100,
            stops={"limit": 4, "fence": 171, "eos": 1},
            invalid_by_stop={"limit": 4, "eos": 1},
        )
        record = dict(
            primary=dict(profile, outputs="a" * 64),
            repeat=profile,
            outputs="a" * 64,
            exact=176,
            both_invalid=5,
            lost=0,
            gained=0,
            reused=0,
            seconds=180,
            diagnostics=measurements,
        )
        v.policy(record)
        for key, value in [
            ("both_invalid", 4),
            ("exact", 175),
            ("repeat", dict(profile, functions=24)),
            ("diagnostics", dict(measurements, invalid_tokens=4 * 768)),
            ("diagnostics", dict(measurements, invalid_by_stop={"limit": 3, "eos": 1, "fence": 1})),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                v.policy({**record, key: value})
        v.align({"q": record}, {"runs": {"q": {"first": 71, "eligible": 100}}})
        with self.assertRaisesRegex(ValueError, "Invalid outputs"):
            v.align({"q": record}, {"runs": {"q": {"first": 71, "eligible": 101}}})

    def test_runtime_cannot_drop_a_failed_repeat(self):
        v = reproduce.verify_runtime
        self.assertFalse(v.probes(ROOT)["seeded_runtime_permitted"])
        inputs = ROOT / "results/modern/probes.json"
        modified = v.read(inputs)
        modified["coder"]["cold"].pop()
        original = v.read
        with (
            patch.object(v, "read", lambda p: modified if p == inputs else original(p)),
            self.assertRaisesRegex(ValueError, "Missing cold-cache"),
        ):
            v.probes(ROOT)

    def test_python_function_transfer_counts_rechecks_separately(self):
        v = reproduce.verify_functions
        row = "PP" + "TP" + "W-" * 30
        paired = v.unpack(v.ORDER, [row] * 164)
        comparison = v.paired(paired, "q3", "q7", draws=32)
        self.assertEqual(comparison["gained"], 164)
        self.assertEqual(comparison["interval"], [100.0, 100.0])
        rechecked = v.summarize(paired["q7"])
        self.assertEqual(rechecked["pass"], 0)
        self.assertEqual(rechecked["timeout_to_pass"], 164)
        with self.assertRaisesRegex(ValueError, "repeat verdict"):
            v.unpack(v.ORDER, ["P-" + row[2:]] * 164)

    def test_two_failures_identical_initial_margins(self):
        outcome = reproduce.verify_contrast.training(ROOT)
        self.assertEqual(outcome["fits"], 18)
        self.assertEqual(outcome["steps"], 1350)
        for losses in outcome["first_joint_minus_mean"].values():
            self.assertEqual(losses, [0.0, 0.0, 0.0])

    def test_checkpoint_contrasts_weight_tasks_and_resample_paired_groups(self):
        v = reproduce.verify_scale

        def row(**counts):
            return [counts.get(k, 0) for k in v.FIELDS]

        # The larger group has no fixed failures. Keep it in the first-pass analysis.
        groups = [
            [[1, 1, 0, 0, 0], [row(eligible=1), row(first=1, fixed=1), row(first=1)], []],
            [[3, 0, 3, 0, 0], [row(first=3), row(first=2), row(first=2)], []],
        ]
        table = dict(
            models=["base", "released", "q7"],
            fields=list(v.FIELDS),
            meta=list(v.META),
            groups=groups,
        )
        runs = {
            m: dict(first=3, final=3, first_timeouts=0, fixed=int(m == "released"))
            for m in table["models"]
        }
        summary = dict(groups=2, catalog=dict(tasks=4, fixed_n=1), runs=runs)
        contrasts = v.anchor_effects(table, summary, "groups", draws=500)["contrasts"]
        versus = contrasts["released-base"]
        self.assertEqual(versus["first"]["delta_pp"], 0)
        self.assertEqual(versus["first"]["ci95_pp"], [-100 / 3, 100])
        self.assertEqual(versus["first"]["valid_draws"], 500)
        self.assertEqual(versus["fixed"]["ci95_pp"], [100, 100])
        self.assertLess(versus["fixed"]["valid_draws"], 500)
        self.assertEqual(contrasts["released-q7"]["first"]["ci95_pp"], [0, 0])
        with self.assertRaisesRegex(ValueError, "duplicate checkpoint"):
            v.anchor_effects(
                dict(table, models=["base", "released", "released"]), summary, "groups"
            )
        runs["q7"]["first"] += 1
        with self.assertRaisesRegex(ValueError, "margins differ"):
            v.anchor_effects(table, summary, "groups")

    def test_checkpoint_contrasts_match_existing_independent_7b_intervals(self):
        v = reproduce.verify_scale
        folder = ROOT / "results/reference7b"
        known = v.read(folder / "external-summary.json")
        out = v.anchor_effects(v.read(folder / "external-counts.json"), known, "contests")
        for key, data in known["contrasts"]["released-q7"].items():
            observed = out["contrasts"]["released-q7"][key]
            self.assertEqual(observed["ci95_pp"], data["ci95_pp"])
            self.assertEqual(observed["delta_pp"], data["delta_pp"])
            self.assertEqual(observed["denom"], 367 if key == "fixed" else 416)

    def test_first_answer_structure_and_parent_transitions(self):
        verify = reproduce.verify_contrast.validate_structure
        row = dict(nonempty=3, parsed=2, definitions=1, both=0, gained=1, lost=1, neither=2)
        counts = {"invalid": 1, "wrong_answer": 2, "pass": 1}
        blocks = [(2, 0, 1), (2, 1, 0)]
        verify(row, counts, blocks)
        for changed in (dict(parsed=True), dict(both=-1), dict(nonempty=4), dict(definitions=3)):
            with self.assertRaises(ValueError):
                verify(dict(row, **changed), counts, blocks)
        # The marginal pass counts match. No contest contains both passes.
        with self.assertRaisesRegex(ValueError, "within contests"):
            verify(dict(row, both=1, gained=0, lost=0, neither=3), counts, blocks)
        with self.assertRaisesRegex(ValueError, "within contests"):
            verify(row, counts, [(4, 1, 1)], parent=True)
        verify(dict(row, both=1, gained=0, lost=0, neither=3), counts, [(4, 1, 1)], parent=True)

    def test_edit_projections_reconcile_independently_sorted_contests(self):
        check = reproduce.verify_edits
        read = check.read
        source = ROOT / "results/edits/matrix.json"
        baseline = read(source)
        expected = check.contexts.summarize(baseline, arms=check.ORIGINAL, draws=100)
        alt = copy.deepcopy(baseline)
        alt["contests"].reverse()

        # Rows of two anonymous matrices cannot be joined by line number.
        def reordered(filename):
            return alt if filename == source else read(filename)

        summarize = check.contexts.summarize
        with (
            patch.object(check, "read", side_effect=reordered),
            patch.object(
                check.contexts,
                "summarize",
                side_effect=lambda data, arms: summarize(data, arms=arms, draws=100),
            ),
        ):
            linked = check.paired(ROOT)
            key = "edits-shifted"
            self.assertEqual(
                linked["contrasts"][key]["delta_pp"], expected["contrasts"][key]["delta_pp"]
            )
            # Move a single cell to another competition of the same size.
            # The marginal sum is unchanged, but paired outcomes have changed.
            col = alt["cells"].index("edits17/edits17")
            i, j = next(
                (i, j)
                for i, a in enumerate(alt["contests"])
                for j, b in enumerate(alt["contests"])
                if a[col][0] == b[col][0] and a[col] != b[col]
            )
            a, b = alt["contests"][i], alt["contests"][j]
            a[col], b[col] = b[col], a[col]
            with self.assertRaisesRegex(ValueError, "component blocks"):
                check.paired(ROOT)

    def test_mutation_input_lock_and_anchor_identity(self):
        v = reproduce.verify_mutations
        meta = v.inputs(ROOT)
        left, right = (meta["arms"][name] for name in ("observed", "edited"))
        self.assertEqual(left["anchor"], right["anchor"])
        self.assertEqual(v.screening(ROOT)[1]["replacements"]["changed"], 772)
        actual = v.sha

        def changed(path):
            return "0" * 64 if path.name == "inputs.json" else actual(path)

        with (
            patch.object(v, "sha", side_effect=changed),
            self.assertRaisesRegex(ValueError, "after registration"),
        ):
            v.inputs(ROOT)

    def test_mutation_cells_preserve_seed_and_task_pairing(self):
        v = reproduce.verify_mutations
        # 144 groups have 176 problems in total. Exactly 149 can be retried.
        one = "EXPt" * 3 + "TNWt" * 3 + "PF-P" * 3
        idle = "IX--" * 9
        groups = [["E" + one] * 2 for _ in range(32)]
        groups += [["E" + one] for _ in range(85)]
        groups += [["H" + idle] for _ in range(27)]
        data = dict(order=list(v.ORDER), contests=sorted(groups))
        matrix, report = v.export(data)
        self.assertEqual(len(matrix["contests"]), 144)
        changes = report["changes"]["edited-observed"]
        self.assertEqual(changes["first"], [447, 0, 81])
        self.assertEqual(changes["fixed"], [447, 0, 0])
        self.assertEqual(changes["fixed_copies"], [0, 447, 0])
        self.assertEqual(changes["first_timeouts"], [0, 447, 81])
        self.assertEqual(report["runs"]["edited29"]["first_function"], 149)
        self.assertEqual(report["task_changes"]["edited-observed"]["first_up"], 149)
        self.assertEqual(report["changes"]["edited-original"]["final"], [0, 0, 528])

        def evidence(change):
            return {
                k: {m: value[i] for m, value in change.items()}
                for i, k in enumerate(("gained", "lost"))
            }

        rows = [
            dict(training_seed=s, **evidence(report["per_seed"]["edited-observed"][str(s)]))
            for s in v.SEEDS
        ]
        record = dict(runs=rows, pooled=evidence(changes))
        v.reconcile(report, record)
        for key in ("gained", "lost"):
            record["runs"][0][key]["first"] += 1
        with self.assertRaisesRegex(ValueError, "task outcomes"):
            v.reconcile(report, record)

    def test_mutation_rule_needs_both_controls_and_no_observed_tradeoff(self):
        v = reproduce.verify_mutations

        def comparison(low=0.1, fixed=0.0, final=0.0):
            return {"ci95_pp": {"first": [low, 1.5]}, "delta_pp": {"final": final, "fixed": fixed}}

        rows = {"edited-observed": comparison(), "edited-original": comparison()}
        self.assertTrue(v.decision(rows)["all_criteria"])
        for key in tuple(rows):
            for sample in (comparison(0), comparison(fixed=-0.03), comparison(final=-0.01)):
                self.assertFalse(v.decision({**rows, key: sample})["all_criteria"])
        self.assertTrue(
            v.decision({**rows, "edited-original": comparison(-0.2)})["primary_supported"]
        )

    def test_mutation_invalid_shape_or_missing_repair(self):
        v = reproduce.verify_mutations
        for row in (
            "E" + "IF-P" * 9,
            "E" + "EF-P" * 9,
            "H" + "PFTP" * 9,
            "E" + "PF--" * 9,
            "I" + "IZ--" * 9,
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                v.decode(row)

    def test_spare_cases_keep_uncovered_passes_separate(self):
        v = reproduce.verify_spare
        m = dict(
            original_passes=2,
            audited=1,
            uncovered=1,
            passed_both=0,
            failures={"wrong_answer": 1},
            retained=1,
        )
        self.assertEqual(v.phase(m, 2, 3, 2), {"wrong_answer": 1})
        with self.assertRaisesRegex(ValueError, "More passes"):
            v.phase(m, 2, 3, 3)
        with self.assertRaisesRegex(ValueError, "Inconsistent coverage"):
            v.phase(dict(m, retained=2), 2, 3, 2)

    def test_spare_distinct_programs_and_policy_totals(self):
        v = reproduce.verify_spare
        clear = dict(
            original_passes=1, audited=1, uncovered=0, passed_both=1, failures={}, retained=1
        )
        zero = dict(
            original_passes=0, audited=0, uncovered=0, passed_both=0, failures={}, retained=0
        )
        records = {m: dict(first=1, repaired=0, fixed=0) for m in v.MODELS}
        main = dict(catalog=dict(tasks=2, fixed_n=1, base_first=1), runs=records)
        policies = {
            "x12" + m + "-" + s: dict(
                attempts=2, covered_attempts=2, first=clear, repair=zero, final=clear
            )
            for m in v.MODELS
            for s in ("own", "fixed")
            if (m, s) != ("base", "fixed")
        }
        raw = dict(
            policies=policies,
            unique_programs=1,
            unique_original_passes=1,
            unique_uncovered=0,
            unique_outcomes=dict(pass_count=1),
            phases=["first", "repair"],
            workers=1,
            timeout_seconds=3,
            extra_tasks=2,
            extra_cases=6,
        )
        other = dict(tasks=2, cases=6)
        with self.assertRaisesRegex(ValueError, "Changed audit"):
            v.reconcile(raw, main, other)
        raw["unique_outcomes"] = {"pass": 1}
        totals = v.reconcile(raw, main, other)["totals"]
        self.assertEqual(totals["coverage"]["first"]["passed_both"], 3)
        self.assertEqual(totals["parent"]["first"]["denominator"], 2)
        self.assertEqual(totals["dpo"]["fixed"]["denominator"], 3)
        with self.assertRaisesRegex(ValueError, "More distinct"):
            v.reconcile(
                dict(
                    raw, unique_programs=20, unique_original_passes=20, unique_outcomes={"pass": 20}
                ),
                main,
                other,
            )
        with self.assertRaisesRegex(ValueError, "Different base"):
            policies["x12q7-fixed"]["first"] = zero
            v.reconcile(raw, main, other)
