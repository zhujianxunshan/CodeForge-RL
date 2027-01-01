"""End-to-end experiment contract without network access, Docker or ML imports."""

import copy
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codeforge.cli import main
from codeforge.config import initialize, load_config
from codeforge.experiment import _lock, experiment
from codeforge.io import dump, read_jsonl
from codeforge.protocol import manifest, sidecar
from codeforge.selection import choose
from codeforge.web_report import evaluation_page, repair_examples

FIXTURES = Path(__file__).resolve().parents[1] / "src/codeforge/fixtures"
DEV = [r for r in read_jsonl(FIXTURES / "trajectories.jsonl") if r["split"] == "dev"]
TASKS = read_jsonl(FIXTURES / "tasks.jsonl")
DEC = dict(profile="default", temperature=0.75, max_new_tokens=768, seed=17, version="test")
JUDGE = dict(image="sha256:" + "6" * 64, timeout=3, workers=1, version="test")
META = dict(
    first_decode=DEC,
    first_judge=JUDGE,
    retry_decode=DEC,
    retry_judge=JUDGE,
    strategy="repair",
    conditioned_on=None,
)


class Experiments(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "output"
        self.cfg = self.root / "study.json"
        self.demo = dict(version=1, mode="demo", output="output")
        self.live = dict(
            version=1,
            mode="live",
            output="output",
            model="model",
            tasks="tasks.jsonl",
            device="cpu",
            stages=[dict(method="sft")],
            evaluation=dict(split="dev"),
        )
        dump(self.root / "tasks.jsonl", TASKS, lines=True)
        (self.root / "model").mkdir()
        (self.root / "model" / "weights.safetensors").write_bytes(b"fixture")
        self.replay = dict(
            version=1,
            mode="replay",
            output="output",
            baseline="base",
            checkpoints={"new": "tuned"},
            evaluation=dict(split="dev", strict=True, bootstrap=100),
            select=dict(metric="final_rate"),
        )

    def write(self, config):
        self.cfg.write_text(json.dumps(config), encoding="utf-8")
        return self.cfg

    def fixture(self, key, rows, settings=META):
        path = self.root / key
        dump(path, rows, lines=True)
        if settings:
            dump(sidecar(path), manifest(path, settings))

    def control(self):
        return [dict(r, repair=r["first"]) if r.get("repair") else r for r in DEV]

    def test_replay_table_participates_in_data_checks_and_resume_identity(self):
        stage = dict(
            method="dpo", preference_loss="rpo", data="pairs.jsonl", rpo_replay="labels.jsonl"
        )
        cfg = dict(
            version=1, mode="live", device="cpu", output="output", model="model", stages=[stage]
        )
        pair = dict(
            id="p",
            problem="Pair",
            kind="first",
            split="train",
            target="print(1)",
            rejected="print(2)",
        )
        label = dict(id="s", problem="Another", kind="first", split="train", target="print(3)")
        dump(self.root / "pairs.jsonl", [pair], lines=True)
        labels = self.root / "labels.jsonl"
        dump(labels, [label], lines=True)
        self.write(cfg)

        def plan():
            return experiment(self.cfg, until="train", dry_run=True)

        before = plan()
        audit = before["prepared_data"]
        self.assertEqual(before["tasks"]["train"], 2)
        self.assertEqual(audit["tasks"], 2)
        self.assertEqual(audit["unique_targets"], 2)
        extra = audit["stages"]["dpo"]["replay"]
        self.assertEqual(extra["tasks_outside_pairs"], 1)
        self.assertEqual(extra["targets_outside_pairs"], 1)
        self.assertEqual(extra["new_tasks"], 1)
        self.assertEqual(extra["first"], 1)
        labels.unlink()
        dump(labels, [dict(label, target="print(1 + 2)")], lines=True)
        self.assertNotEqual(plan()["fingerprint"], before["fingerprint"])
        dump(self.root / "prior.jsonl", [dict(label, problem="Different")], lines=True)
        self.write(dict(cfg, stages=[dict(method="sft", data="prior.jsonl"), stage]))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            plan()
        for changes in (
            dict(rpo_replay=""),
            dict(preference_loss="dpo"),
            dict(rpo_anchor="problem"),
            dict(rpo_replay=None),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_config(self.write(dict(cfg, stages=[dict(stage, **changes)])))
        with self.assertRaisesRegex(ValueError, "prepared"):
            load_config(
                self.write(
                    dict(
                        self.live,
                        stages=[
                            dict(method="dpo", preference_loss="rpo", rpo_replay="labels.jsonl")
                        ],
                    )
                )
            )
        self.assertFalse(self.out.exists())

    def test_problem_anchor_requires_collected_repair_prompts(self):
        stage = dict(
            method="dpo", preference_loss="rpo", rpo_anchor="problem", micro_batch_tokens=2048
        )
        cfg = dict(self.live, stages=[stage])
        with self.assertRaisesRegex(ValueError, "dpo_context"):
            load_config(self.write(cfg))
        options = load_config(self.write(dict(cfg, collect={"dpo_context": "mixed"})))
        self.assertEqual(options["stages"][0]["rpo_anchor"], "problem")
        self.assertEqual(options["stages"][0]["micro_batch_tokens"], 2048)
        for value in ["", "typo", True]:
            bad = dict(stage, rpo_anchor=value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "rpo_anchor"):
                load_config(self.write(dict(cfg, stages=[bad])))

    def test_paired_negatives_in_config(self):
        stage = dict(method="dpo", paired_negatives="joint", preference_loss="rpo")
        self.assertEqual(
            load_config(self.write(dict(self.live, stages=[stage])))["stages"][0],
            dict(stage, name="dpo"),
        )
        for options in (
            dict(paired_negatives=2),
            dict(paired_negatives="unknown"),
            dict(preference_loss="dpop"),
            dict(rpo_token_guard="edits"),
            dict(rpo_anchor="problem"),
        ):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, "paired_negatives"),
            ):
                load_config(self.write(dict(self.live, stages=[dict(stage, **options)])))

    def test_optimizer_reference_batching(self):
        stage = dict(method="dpo", reference_batching="optimizer")
        actual = load_config(self.write(dict(self.live, stages=[stage])))
        self.assertEqual(actual["stages"][0], dict(stage, name="dpo"))
        for options in [
            dict(epochs=2),
            dict(method="sft"),
            dict(preference_loss="simpo"),
            dict(reference_batching="unknown"),
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                load_config(self.write(dict(self.live, stages=[dict(stage, **options)])))

    def test_token_guard_in_config(self):
        stage = dict(method="dpo", preference_loss="rpo", rpo_token_guard="edits")
        self.assertEqual(
            load_config(self.write(dict(self.live, stages=[stage])))["stages"][0],
            dict(stage, name="dpo"),
        )
        for tweak in (
            dict(rpo_token_guard="typo"),
            dict(rpo_anchor="problem"),
            dict(preference_loss="simpo"),
        ):
            with self.subTest(tweak=tweak), self.assertRaisesRegex(ValueError, "rpo_token_guard"):
                load_config(self.write(dict(self.live, stages=[dict(stage, **tweak)])))

    def test_dpop_penalty_in_config(self):
        for value in (0, 5, 3.5, -2, True, "3"):
            stage = dict(method="dpo", preference_loss="dpop", dpop_lambda=value)
            with self.subTest(value=value):
                config = self.write(dict(self.live, stages=[stage]))
                if type(value) in (float, int) and value >= 0:
                    self.assertEqual(load_config(config)["stages"][0], dict(stage, name="dpo"))
                else:
                    with self.assertRaises(ValueError):
                        load_config(config)

    def test_preference_stage_and_starting_adapter(self):
        stage = dict(method="dpo", preference_loss="simpo", simpo_gamma=0.5)
        base = dict(self.live, starting_adapter="parent", stages=[stage])
        settings = load_config(self.write(base))
        self.assertEqual(settings["starting_adapter"], (self.root / "parent").resolve())
        self.assertEqual(settings["stages"][0]["preference_loss"], "simpo")
        for changes in (
            {"rank": 8},
            {"rpo_alpha": 0.3},
            {"simpo_gamma": -1},
            {"dpop_lambda": 5},
            {"preference_loss": "other"},
            {"beta": True},
            {"method": "sft"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_config(self.write(dict(base, stages=[dict(stage, **changes)])))

    def test_init_prepared_imports_and_plans_from_outside_the_folder(self):
        from codeforge.cli import configure, dispatch

        parser = configure()
        folder = self.root / "labeled project"
        created = dispatch(parser.parse_args(["init", "--prepared", str(folder)]))
        self.assertEqual(created["mode"], "live")
        examples = Path(__file__).resolve().parents[1] / "examples"
        config = Path(created["config"])
        mapping = Path(created["mapping"])
        self.assertEqual(config.read_bytes(), (examples / "experiments/generic.json").read_bytes())
        self.assertEqual(
            mapping.read_bytes(), (examples / "import-data/training-map.json").read_bytes()
        )
        self.assertIn("private/", (folder / ".gitignore").read_text().splitlines())
        self.assertEqual(list((folder / "private").iterdir()), [])
        (folder / "models/base").mkdir()
        (folder / "models/base/weights.safetensors").write_bytes(b"fixture")
        for method in ("sft", "dpo"):
            target = folder / "private" / (method + ".jsonl")
            argv = [
                "import-training",
                "--method",
                method,
                "--input",
                str(examples / "import-data/preferences.json"),
                "--mapping",
                str(mapping),
                "--out",
                str(target),
            ]
            dispatch(parser.parse_args(argv))
            self.assertEqual(len(read_jsonl(target)), 2)
        plan = experiment(config, dry_run=True, until="train")
        self.assertEqual(plan["plan"], ["train/sft", "train/dpo"])
        audit = plan["prepared_data"]
        self.assertEqual(audit["tasks"], 2)
        self.assertEqual(audit["stages"]["sft"]["new_tasks"], 2)
        self.assertEqual(audit["stages"]["dpo"]["targets_seen_earlier"], 2)
        self.assertEqual(audit["stages"]["dpo"]["new_tasks"], 0)
        self.assertEqual(audit["targets_also_rejected"], 0)
        self.assertFalse((folder / "runs").exists())
        with self.assertRaises(FileExistsError):
            initialize(folder, prepared=True)

    def test_token_checks_cannot_start_a_run_or_collect_unprepared_examples(self):
        cfg = self.write(self.demo)
        with self.assertRaisesRegex(ValueError, "--dry-run"):
            experiment(cfg, check_tokens=True)
        for options in (self.demo, self.live):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, "prepared training"),
            ):
                experiment(self.write(options), dry_run=True, check_tokens=True)
        self.assertFalse(self.out.exists())

    def test_init_rejects_conflicting_project_types_before_writing(self):
        folder = self.root / "never-created"
        with self.assertRaisesRegex(ValueError, "prepared"):
            initialize(folder, live=True, prepared=True)
        with self.assertRaisesRegex(ValueError, "format|configuration"):
            initialize(folder, fmt="ini", prepared=True)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            main(["init", str(folder), "--live", "--prepared"])
        self.assertFalse(folder.exists())

    def test_demo_works_from_another_directory_without_optional_dependencies(self):
        folder = self.root / "sample directory"
        cfg = initialize(folder)["config"]
        with (
            patch("codeforge.pipeline.DockerJudge", side_effect=AssertionError),
            patch("codeforge.generation.load_generator", side_effect=AssertionError),
        ):
            plan = experiment(cfg, dry_run=True)
            self.assertFalse((folder / "runs").exists())
            self.assertEqual(plan["plan"], ["build-data", "evaluate/recorded", "report"])
            result = experiment(cfg)
        page = Path(result["report"])
        self.assertIn("Teaching example", page.read_text())
        self.assertIn("Source changes", page.read_text())
        self.assertIn("SFT examples", page.read_text())
        report = json.loads(page.with_suffix(".json").read_text())
        audit = json.loads((folder / "runs/first/data/audit.json").read_text())
        self.assertEqual(report["data_audit"], audit)
        self.assertEqual(report["counts"], audit["rows"])
        self.assertEqual((audit["sft"]["first"], audit["sft"]["repair"]), (2, 1))
        self.assertEqual(len(read_jsonl(folder / "runs/first/data/sft.jsonl")), 3)
        with self.assertRaises(FileExistsError):
            initialize(folder)
        with self.assertRaises(FileExistsError):
            experiment(cfg)

    def test_resume_validates_artifacts_before_reusing_them(self):
        path = self.write(self.demo)
        experiment(path, until="collect")
        data = self.out / "data/sft.jsonl"
        stamp = data.stat().st_mtime_ns
        self.assertFalse((self.out / "report").exists())
        experiment(path, resume=True)
        self.assertEqual(data.stat().st_mtime_ns, stamp)
        self.assertEqual(experiment(path, resume=True)["completed"], "report")
        with _lock(self.out), self.assertRaisesRegex(ValueError, "already running"):
            experiment(path, resume=True)
        self.write(dict(self.demo, evaluation={"seed": 88}))
        with self.assertRaisesRegex(ValueError, "Cannot resume"):
            experiment(path, resume=True)
        self.write(self.demo)
        data.write_text("modified")
        with self.assertRaisesRegex(ValueError, "Modified"):
            experiment(path, resume=True)

    def test_config_validation_does_not_create_outputs(self):
        for changes in (
            dict(version=True),
            dict(mode="unknown"),
            dict(output=""),
            dict(unexpected=1),
            dict(stages=[dict(method="sft", rank=0)]),
            dict(stages=[dict(method="sft", checkpoint_every=0)]),
            dict(stages=[dict(method="grpo", checkpoint_every=2)]),
            dict(stages=[dict(method="dpo", checkpoint_every=True)]),
            dict(stages=[dict(method="sft", lr=float("nan"))]),
            dict(stages=[dict(method="grpo", temperature=0)]),
            dict(stages=[dict(method="sft", beta=1)]),
            dict(stages=[dict(method="sft"), dict(method="sft")]),
            dict(stages=[dict(method="dpo", name="../one")]),
            dict(evaluation={"seed": True}),
            dict(evaluation={"strict": "true"}),
            dict(evaluation={"bootstrap": 28}),
            dict(collect={"max_ratio": 0.5}),
            dict(collect={"samples": False}),
            dict(judge={"timeout": 0}),
            dict(evaluation={"split": "test"}),
            dict(evaluation={"strategy": "resample", "fixed_repairs": True}),
            dict(evaluation={"seed": 4}, select={"metric": "test_rate"}),
            dict(profile="coder-3b"),
            dict(judge={"image": "-v"}),
            dict(stages=[dict(method="sft", data="manual"), dict(method="dpo")]),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_config(self.write(dict(self.live, **changes)))
        self.cfg.write_text('{"mode":"demo","mode":"live","version":1,"output":"x"}')
        with self.assertRaisesRegex(ValueError, "unique"):
            load_config(self.cfg)
        self.assertFalse(self.out.exists())

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "YAML extra not installed")
    def test_prepared_yaml_uses_the_same_stages_and_json_mapping(self):
        result = initialize(self.root / "prepared", fmt="yaml", prepared=True)
        cfg = load_config(result["config"])
        self.assertEqual(cfg["profile"], "default")
        self.assertEqual([s["method"] for s in cfg["stages"]], ["sft", "dpo"])
        mapping = json.loads(Path(result["mapping"]).read_text())
        self.assertEqual(mapping, {"problem": "question", "target": "chosen"})

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "YAML extra not installed")
    def test_yaml_safe_and_equal_to_json(self):
        a = initialize(self.root / "yaml", fmt="yaml")
        cfg = Path(a["config"])
        yaml_plan = load_config(cfg)
        json_plan = load_config(self.write(dict(self.demo, evaluation=dict(include_code=True))))
        yaml_plan.pop("output")
        json_plan.pop("output")
        self.assertEqual(yaml_plan, json_plan)
        experiment(cfg)
        for extra in (
            "mode: demo\nmode: live",
            "mode: !!python/object:builtins.dict {}",
            "mode: &m demo\nx: *m",
            "mode: demo\n1: text",
            "mode: [",
        ):
            cfg.write_text("version: 1\noutput: demo\n" + extra)
            with self.subTest(test=extra), self.assertRaises(ValueError):
                load_config(cfg)

    def test_yaml_extra_has_a_clear_install_hint(self):
        cfg = self.root / "study.yml"
        cfg.write_text("version: 1")
        with patch.dict("sys.modules", yaml=None), self.assertRaisesRegex(ValueError, "config"):
            load_config(cfg)

    def test_tokenizer_only_cannot_train_resume_or_replace_a_full_plan(self):
        path = self.write(self.live)
        for flags in (
            dict(until="train"),
            dict(dry_run=True),
            dict(dry_run=True, until="collect"),
            dict(dry_run=True, until="train", resume=True),
        ):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "--tokenizer-only"):
                experiment(path, tokenizer_only=True, **flags)
        preview = dict(tokenizer_only=True, until="train", dry_run=True)
        for cfg in (self.demo, self.replay, self.live):
            with self.subTest(mode=cfg["mode"]), self.assertRaisesRegex(ValueError, "prepared"):
                experiment(self.write(cfg), **preview)
        plan = dict(self.live, stages=[dict(method="sft", data="rows.jsonl")])
        with self.assertRaisesRegex(ValueError, "config.json"):
            experiment(self.write(plan), **preview)
        self.assertFalse(self.out.exists())

    def test_dry_run_validates_model_and_stage_options(self):
        plan = experiment(self.write(self.live), dry_run=True)
        self.assertEqual(plan["tasks"], {"train": 3, "dev": 1, "test": 1})
        self.assertEqual(
            plan["plan"], ["collect", "build-data", "train/sft", "evaluate/sft", "report"]
        )
        self.assertFalse(self.out.exists())
        no_tasks = copy.deepcopy(self.live)
        del no_tasks["tasks"]
        with self.assertRaisesRegex(ValueError, "task catalog"):
            experiment(self.write(no_tasks), dry_run=True)
        with self.assertRaisesRegex(ValueError, "model"):
            experiment(self.write(dict(self.live, model="none")), dry_run=True)

    def test_matched_sft_plans_check_the_source_and_objective(self):
        stage = dict(method="sft", sft_context="balanced")
        live = dict(self.live, stages=[stage], collect={"sft_source": "repair"})
        self.assertIn("train/sft", experiment(self.write(live), dry_run=True)["plan"])
        for source in ({}, {"sft_source": "first"}, {"sft_source": "mixed"}):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "sft_source"):
                load_config(self.write(dict(live, collect=source)))
        for change in (
            dict(sft_context="mixed"),
            dict(edit_weight=4),
            dict(copy_penalty=0.02),
            dict(method="dpo"),
            dict(method="grpo"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_config(self.write(dict(live, stages=[{**stage, **change}])))
        self.assertFalse(self.out.exists())

    def test_matched_prepared_sft_uses_the_same_repair_file(self):
        row = dict(
            id="p",
            split="train",
            kind="repair",
            problem="Print two.",
            code="print(3)",
            feedback="Wrong",
            target="print(2)",
        )
        data = self.root / "repairs.jsonl"
        dump(data, [row], lines=True)
        config = dict(self.live, profile="coder-3b")
        del config["tasks"]
        fingerprints = set()
        for mode in ("repair", "problem", "balanced"):
            config["stages"] = [dict(method="sft", data=data.name, sft_context=mode, batch=1)]
            plan = experiment(self.write(config), dry_run=True, until="train")
            self.assertEqual(plan["plan"], ["train/sft"])
            fingerprints.add(plan["fingerprint"])
            counts = plan["prepared_data"]["stages"]["sft"]
            self.assertEqual(counts["first"], int(mode != "repair"))
            self.assertEqual(counts["repair_only_tasks"], int(mode == "repair"))
        self.assertEqual(len(fingerprints), 3)
        self.assertEqual(read_jsonl(data), [row])
        data.unlink()
        dump(data, [dict(row, kind="first")], lines=True)
        with self.assertRaisesRegex(ValueError, "repair records"):
            experiment(self.cfg, dry_run=True, until="train")
        self.assertFalse(self.out.exists())

    def test_deterministic_stage_flag_must_be_boolean(self):
        from codeforge.experiment import _train_args

        config = copy.deepcopy(self.live)
        for method in ("sft", "dpo", "grpo"):
            for value in (True, False, 0, 1, None, "false"):
                config["stages"] = [dict(method=method, deterministic=value)]
                if type(value) is bool:
                    project = load_config(self.write(config))
                    args = _train_args(project, project["stages"][0], "train.jsonl", None, "model")
                    self.assertIs(args.deterministic, value)
                else:
                    with self.assertRaisesRegex(ValueError, "boolean"):
                        load_config(self.write(config))

    def test_parallel_stages_keep_global_batch_and_reject_online_grpo(self):
        config = copy.deepcopy(self.live)
        config["stages"] = [
            dict(method="sft", batch=4, devices=2),
            dict(method="dpo", batch=4, devices=2),
        ]
        self.assertEqual([x["devices"] for x in load_config(self.write(config))["stages"]], [2, 2])
        for invalid in (
            dict(method="sft", batch=1, devices=2),
            dict(method="dpo", batch=2, devices=True),
            dict(method="grpo", devices=2),
        ):
            config["stages"] = [invalid]
            with self.assertRaisesRegex(ValueError, "devices"):
                load_config(self.write(config))

    def test_prepared_supervision_without_judge_catalog(self):
        config = copy.deepcopy(self.live)
        del config["tasks"]
        row = dict(
            id="p",
            split="train",
            kind="repair",
            problem="Print two.",
            code="print(3)",
            feedback="Wrong",
            target="print(2)",
        )
        dump(self.root / "sft", [row], lines=True)
        config["stages"] = [dict(method="sft", data="sft")]
        plan = experiment(self.write(config), dry_run=True, until="train")
        self.assertEqual(plan["tasks"]["train"], 1)
        with self.assertRaisesRegex(ValueError, "catalog"):
            experiment(self.cfg, dry_run=True)
        config["stages"] = [dict(method="grpo", data="sft")]
        with self.assertRaisesRegex(ValueError, "catalog"):
            experiment(self.write(config), dry_run=True, until="train")

    def test_strict_replay_fixed_policy_and_selection(self):
        self.fixture("base", self.control())
        self.fixture("tuned", DEV)
        self.fixture("fixed", DEV)
        config = dict(self.replay, fixed={"new": "fixed"})
        path = self.write(config)
        plan = experiment(path, dry_run=True)
        self.assertIn("fixed/new", plan["plan"])
        result = experiment(path)
        report = json.loads((self.out / "report/report.json").read_text())
        self.assertEqual(report["selection"]["selected"], "new")
        self.assertTrue(report["fixed"]["new"]["splits"]["dev"]["comparison"]["fixed_repairs"])
        self.assertFalse(report["comparisons"]["new"]["splits"]["dev"]["comparison"]["regressions"])
        page = Path(result["report"]).read_text()
        self.assertIn("Development choice", page)
        self.assertNotIn("Source changes", page)
        self.assertNotIn(DEV[0]["problem"], page)
        alter = copy.deepcopy(DEV)
        alter[0]["first"]["feedback"] = "another"
        self.fixture("shifted", alter)
        with self.assertRaisesRegex(ValueError, "fixed replay"):
            experiment(self.write(dict(self.replay, fixed=dict(new="shifted"))), dry_run=True)

    def test_fixed_repair_selection_requires_complete_controls(self):
        limit = {"max_fixed_repair_drop_pp": 0}
        with self.assertRaisesRegex(ValueError, "evaluation.fixed_repairs"):
            load_config(self.write(dict(self.live, select=limit)))
        for value in (True, None, -1, 100.01, "0"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "max_fixed"):
                load_config(
                    self.write(dict(self.replay, select={"max_fixed_repair_drop_pp": value}))
                )
        for files in ({}, {"new": "one"}):
            cfg = dict(
                self.replay, checkpoints={"new": "a", "other": "b"}, fixed=files, select=limit
            )
            with self.assertRaisesRegex(ValueError, "every checkpoint"):
                load_config(self.write(cfg))

    def test_fixed_repair_selection_replays_only_identified_policies(self):
        cfg = self.write(
            dict(self.replay, fixed={"new": "fixed"}, select={"max_fixed_repair_drop_pp": 0})
        )
        self.fixture("base", self.control())
        self.fixture("tuned", DEV)
        self.fixture("fixed", DEV)
        with self.assertRaisesRegex(ValueError, "explicit LoRA"):
            experiment(cfg, dry_run=True)
        self.assertFalse(self.out.exists())

        def meta(first, retry):
            return dict(
                META, first_decode=dict(DEC, lora=first), retry_decode=dict(DEC, lora=retry)
            )

        adapter = dict(config="a" * 64, weights="b" * 64)
        cfg = self.write(
            dict(
                self.replay,
                baseline="identified-base",
                checkpoints={"new": "identified-tuned"},
                fixed={"new": "identified-fixed"},
                select={"max_fixed_repair_drop_pp": 0},
            )
        )
        self.fixture("identified-base", self.control(), meta(None, None))
        self.fixture("identified-tuned", DEV, meta(adapter, adapter))
        self.fixture("identified-fixed", DEV, meta(None, adapter))
        experiment(cfg, dry_run=True)
        result = experiment(cfg)
        summary = json.loads((self.out / "report/report.json").read_text())
        pick = summary["selection"]
        self.assertEqual(pick["selected"], "new")
        actual = summary["fixed"]["new"]["splits"]["dev"]["comparison"]["delta_pp"]
        self.assertGreater(actual["repair_task_macro"], 0)
        self.assertEqual(
            pick["decisions"]["new"]["fixed_repair_delta_pp"], actual["repair_task_macro"]
        )
        self.assertIn("fixed repair change", Path(result["report"]).read_text())
        self.assertIn("fixed repair change", (self.out / "report/report.md").read_text())

    def test_fixed_repair_selection_cannot_trade_identical_mistakes_for_more_solves(self):
        policy = dict(
            metric="final_rate",
            min_gain_pp=0,
            max_first_drop_pp=0,
            max_timeout_increase_pp=0,
            max_fixed_repair_drop_pp=0.25,
        )

        def result(gain, repair_delta, is_fixed):
            delta = dict(
                final_rate=gain, first_rate=0, first_timeout_rate=0, repair_task_macro=repair_delta
            )
            comp = dict(
                fixed_repairs=is_fixed,
                delta_pp=delta,
                comparability=dict(status="matched", notes=[]),
            )
            return {"splits": {"dev": {"comparison": comp}}}

        candidates = {"large": result(4, 6, False), "small": result(2, 5, False)}
        controls = {"large": result(-1, -0.26, True), "small": result(1, -0.25, True)}
        pick = choose(candidates, policy, fixed=controls)
        self.assertEqual(pick["selected"], "small")
        self.assertEqual(pick["decisions"]["large"]["reasons"], ["fixed_repair_drop"])
        self.assertEqual(choose(candidates, policy)["selected"], "baseline")
        controls["large"] = result(0, 0, False)
        with self.assertRaisesRegex(ValueError, "matched fixed"):
            choose(candidates, policy, fixed=controls)
        controls["large"] = {"splits": {"test": {}}}
        with self.assertRaisesRegex(ValueError, "dev"):
            choose(candidates, policy, fixed=controls)
        del policy["max_fixed_repair_drop_pp"]
        self.assertEqual(choose(candidates, policy)["selected"], "large")

    def test_fixed_replay_matches_both_adapter_identities(self):
        def protocol(solver, repairer):
            return dict(
                META, first_decode=dict(DEC, lora=solver), retry_decode=dict(DEC, lora=repairer)
            )

        first = dict(config="a" * 64, weights="b" * 64)
        retry = dict(config="c" * 64, weights="d" * 64)
        self.fixture("base", self.control(), protocol(None, None))
        self.fixture("tuned", DEV, protocol(first, retry))
        cfg = dict(self.replay)
        del cfg["select"]
        for file, solver, repairer, message in (
            ("solver", first, retry, "baseline solver"),
            ("other", None, first, "candidate repairer"),
            ("bare", None, None, "candidate repairer"),
        ):
            self.fixture(file, DEV, protocol(solver, repairer))
            path = self.write(dict(cfg, fixed={"new": file}))
            with self.subTest(name=file), self.assertRaisesRegex(ValueError, message):
                experiment(path, dry_run=True)
        self.fixture("correct", DEV, protocol(None, retry))
        plan = experiment(self.write(dict(cfg, fixed={"new": "correct"})), dry_run=True)
        self.assertIn("fixed/new", plan["plan"])
        self.assertFalse(self.out.exists())

    def test_historical_replays_cannot_silently_select(self):
        self.fixture("base", DEV, None)
        self.fixture("tuned", DEV, None)
        with self.assertRaisesRegex(ValueError, "strict"):
            experiment(self.write(self.replay), dry_run=True)
        with self.assertRaisesRegex(ValueError, "strict dev"):
            load_config(self.write(dict(self.replay, evaluation=dict(strict=False))))
        with self.assertRaisesRegex(ValueError, "strict dev"):
            load_config(self.write(dict(self.replay, evaluation=dict(strict=True, split="test"))))
        del self.replay["select"]
        self.replay["evaluation"] = {"split": "test"}
        with self.assertRaisesRegex(ValueError, "test-only"):
            experiment(self.write(self.replay), dry_run=True)
        self.replay["evaluation"] = {}
        result = experiment(self.write(self.replay))
        self.assertIn("Settings unverified", Path(result["report"]).read_text())

    def test_dry_run_refuses_selection_across_different_policies(self):
        self.fixture("base", self.control())
        other = [dict(r, retry_strategy="rewrite") if r.get("repair") else r for r in DEV]
        self.fixture("tuned", other, dict(META, strategy="rewrite"))
        with self.assertRaisesRegex(ValueError, "matching retry strategies"):
            experiment(self.write(self.replay), dry_run=True)
        self.assertFalse(self.out.exists())
        del self.replay["select"]
        experiment(self.write(self.replay), dry_run=True)

    def test_sampling_config_and_replay(self):
        for fields in (
            {"pass_at": [True]},
            {"pass_at": []},
            {"pass_at": "1"},
            {"pass_at": [1, 1]},
            {"pass_at": [2]},
            {"pass_at": [1], "temperature": 0},
        ):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "pass_at"):
                load_config(self.write(dict(self.live, evaluation=fields)))
        self.fixture("base", self.control())
        self.fixture("tuned", DEV)
        self.replay["evaluation"]["pass_at"] = [1]
        path = self.write(self.replay)
        result = experiment(path)
        self.assertIn("pass@1", Path(result["report"]).read_text())
        self.assertIn("pass@1", (self.out / "report/report.md").read_text())
        bad = dict(META, retry_decode=dict(DEC, lora=None))
        for key in ("base", "tuned"):
            sidecar(self.root / key).unlink()
            dump(sidecar(self.root / key), manifest(self.root / key, bad))
        with self.assertRaisesRegex(ValueError, "one checkpoint"):
            experiment(path, dry_run=True)

    def test_selection_rejects_timeouts_and_has_deterministic_ties(self):
        def run(gain, first, timeout):
            delta = dict(final_rate=gain, first_rate=first, first_timeout_rate=timeout)
            return {
                "splits": {
                    "dev": {
                        "comparison": dict(
                            delta_pp=delta, comparability=dict(status="matched", notes=[])
                        )
                    }
                }
            }

        policy = dict(
            metric="final_rate", min_gain_pp=0.5, max_first_drop_pp=0, max_timeout_increase_pp=0
        )
        candidates = {"risky": run(10, 3, 1), "loses": run(11, -1, 0), "flat": run(0.25, 0, 0)}
        self.assertEqual(choose(candidates, policy)["selected"], "baseline")
        candidates.update(c=run(1, 1, 0), b=run(1, 2, 0), a=run(1, 2, 0))
        self.assertEqual(choose(candidates, policy)["selected"], "a")
        with self.assertRaisesRegex(ValueError, "dev"):
            choose({"other": {"splits": {"test": {}}}}, policy)

    def test_report_escapes_code_and_excludes_private_fields(self):
        from codeforge.metrics import report

        rows = copy.deepcopy(DEV)
        rows[0]["first"]["code"] = "print('</code><script>bad()</script>')"
        rows[0]["first"]["feedback"] = "private feedback"
        result = report(rows)
        normal = evaluation_page(result, [])
        self.assertNotIn("bad()", normal)
        with_code = evaluation_page(result, repair_examples(rows))
        self.assertIn("&lt;script&gt;", with_code)
        self.assertNotIn("<script", with_code)
        self.assertNotIn("private feedback", with_code)
        self.assertNotIn(rows[0]["problem"], with_code)
        self.assertNotIn(rows[0]["id"], with_code)
        self.assertNotIn("https://", with_code)
        self.assertIn("default-src 'none'", with_code)
        rows[0]["retry_strategy"] = "resample"
        self.assertFalse(repair_examples(rows))

    def test_partial_trials_resume_and_reject_tampering(self):
        config = dict(self.live, collect={"samples": 1}, stages=[])
        path = self.write(config)
        with (
            patch("codeforge.pipeline.DockerJudge") as docker,
            patch("codeforge.generation.load_generator") as make,
        ):
            docker.return_value.image = JUDGE["image"]
            docker.return_value.return_value = dict(status="pass", public_ok=True, feedback="")
            make.return_value.side_effect = [
                "print(1)",
                RuntimeError("stop"),
                "print(2)",
                "print(3)",
            ]
            with self.assertRaisesRegex(RuntimeError, "stop"):
                experiment(path, until="collect")
            partial = self.out / ".collection.pending/rows.jsonl.partial/0.json"
            self.assertTrue(partial.is_file())
            original = partial.read_text()
            partial.write_text(original.replace("print(1)", "print(0)"))
            with self.assertRaisesRegex(ValueError, "Corrupted"):
                experiment(path, until="collect", resume=True)
            partial.write_text(original)
            experiment(path, until="collect", resume=True)
            self.assertEqual(make.return_value.call_count, 4)
            self.assertTrue((self.out / "data/sft.jsonl").exists())

    def test_cli_does_not_write_outputs_on_bad_config(self):
        from io import StringIO

        with patch("sys.stderr", new_callable=StringIO) as errors:
            self.assertEqual(
                main(["experiment", "--config", str(self.write(dict(self.demo, wrong="value")))]), 1
            )
        self.assertIn("Unknown", errors.getvalue())
        self.assertFalse(self.out.exists())

    def test_numeric_history_import_and_validation(self):
        self.fixture("base", self.control())
        self.fixture("tuned", DEV)
        log = self.root / "train.json"
        sft = dict(method="sft", steps=1, history=[dict(batch=1, steps=1, loss=0.9)])
        extra = dict(batch=1, steps=0, rollouts=6, passes=0)
        grpo = dict(
            method="grpo", steps=2, history=[extra, dict(extra, batch=2, steps=2, passes=1)]
        )
        dump(self.root / "rollouts", grpo)
        cfg = self.write(dict(self.replay, training={"warmup": "train.json", "online": "rollouts"}))
        for broken in (
            [],
            {},
            dict(sft, history=[]),
            dict(sft, steps=7),
            dict(sft, history=[dict(batch=1, steps=1, loss=float("nan"))]),
            dict(grpo, history=[dict(extra, passes=7)]),
            dict(grpo, history=[dict(extra, steps=1)]),
            dict(grpo, history=[dict(extra, rollouts=0)]),
        ):
            log.write_text(json.dumps(broken))
            with self.subTest(item=broken), self.assertRaises(ValueError):
                experiment(cfg, dry_run=True)
        log.write_text(json.dumps(dict(sft, private="not for export")))
        result = experiment(cfg)
        html = Path(result["report"]).read_text()
        record = (self.out / "report/report.json").read_text()
        self.assertIn("Rollout pass rate", html)
        self.assertIn("Training loss", html)
        self.assertNotIn("not for export", record + html)
        self.assertEqual(json.loads(record)["training"]["online"], grpo)
        log.write_text(json.dumps(sft))
        with self.assertRaisesRegex(ValueError, "Cannot resume"):
            experiment(cfg, resume=True)

    def test_live_fixed_branch_and_model_fingerprint(self):
        adapter = self.root / "lora"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text("{}")
        path = adapter / "adapter_model.safetensors"
        path.write_bytes(b"start")
        config = dict(
            self.live,
            stages=[],
            checkpoints=dict(new="lora"),
            evaluation=dict(fixed_repairs=True),
            select={"max_fixed_repair_drop_pp": 0},
        )
        cfg = self.write(config)

        def verdict(task, code):
            ok = code == "print(3)"
            return dict(
                status="pass" if ok else "wrong_answer",
                public_ok=ok,
                feedback="" if ok else "Expected 3",
            )

        with (
            patch("codeforge.pipeline.DockerJudge") as docker,
            patch("codeforge.generation.load_generator") as make,
        ):
            docker.return_value.image = JUDGE["image"]
            docker.return_value.side_effect = verdict
            make.return_value.side_effect = ["print(9)", "print(9)", "print(3)", "print(3)"]
            experiment(cfg)
            self.assertEqual(make.return_value.call_count, 4)
            self.assertIn("Expected 3", make.return_value.call_args.args[0])
            self.assertEqual(docker.return_value.call_count, 4)
            record = json.loads((self.out / "report/report.json").read_text())
            self.assertEqual(record["selection"]["selected"], "new")
            self.assertEqual(record["selection"]["decisions"]["new"]["fixed_repair_delta_pp"], 100)
            fixed = record["fixed"]["new"]["splits"]["dev"]
            self.assertTrue(fixed["comparison"]["fixed_repairs"])
            self.assertEqual(fixed["current"]["repair_passes"], 1)
            self.assertEqual(fixed["baseline"]["repair_passes"], 0)
            stamp = path.stat()
            path.write_bytes(b"other")
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            with self.assertRaisesRegex(ValueError, "Cannot resume"):
                experiment(cfg, resume=True)

    def test_recover_after_publish_and_before_directory_rename(self):
        config = dict(self.live, collect={"samples": 1}, stages=[])
        cfg = self.write(config)
        with (
            patch("codeforge.pipeline.DockerJudge") as docker,
            patch("codeforge.generation.load_generator") as make,
        ):
            docker.return_value.image = JUDGE["image"]
            docker.return_value.return_value = dict(status="pass", public_ok=True, feedback="")
            make.return_value.return_value = "print(3)"
            experiment(cfg, until="collect")
            final = self.out / "collection"
            pending = self.out / ".collection.pending"
            final.rename(pending)
            experiment(cfg, until="collect", resume=True)
            final.rename(pending)
            (pending / ".complete.json").unlink()
            partial = pending / "rows.jsonl.partial"
            partial.mkdir()
            data = pending / "rows.jsonl"
            original = data.read_text()
            data.write_text(original + " ")
            with self.assertRaisesRegex(ValueError, "metadata"):
                experiment(cfg, until="collect", resume=True)
            self.assertTrue(partial.exists())
            data.write_text(original)
            experiment(cfg, until="collect", resume=True)
            self.assertTrue((final / ".complete.json").is_file())
            self.assertFalse((final / partial.name).exists())
            self.assertEqual(make.return_value.call_count, 3)

    def test_adapter_as_baseline_and_no_observable_failures(self):
        for key in ("current-release", "new"):
            (self.root / key).mkdir()
            (self.root / key / "adapter_config.json").write_text("{}")
            (self.root / key / "adapter_model.safetensors").write_bytes(key.encode())
        cfg = self.write(
            dict(
                self.live,
                stages=[],
                baseline_adapter="current-release",
                checkpoints={"new": "new"},
                evaluation={"fixed_repairs": True},
                select={"max_fixed_repair_drop_pp": 0},
            )
        )
        with (
            patch("codeforge.pipeline.DockerJudge") as docker,
            patch("codeforge.generation.load_generator") as make,
        ):
            docker.return_value.image = JUDGE["image"]
            docker.return_value.return_value = dict(status="pass", public_ok=True, feedback="")
            make.return_value.return_value = "print(3)"
            result = experiment(cfg)
            self.assertEqual(
                [item.args[0].adapter.name for item in make.call_args_list],
                ["current-release", "new"],
            )
            report = json.loads((self.out / "report/report.json").read_text())
            self.assertEqual(report["fixed_unavailable"], "no_observable_failures")
            self.assertEqual(report["fixed"], {})
            decision = report["selection"]["decisions"]["new"]
            self.assertIsNone(decision["fixed_repair_delta_pp"])
            self.assertIn("fixed_repair_unavailable", decision["reasons"])
            self.assertTrue(report["baseline_adapter"])
            self.assertEqual(report["selection"]["selected"], "baseline")
            self.assertIn("separate adapter", Path(result["report"]).read_text())
            self.assertNotIn("current-release", Path(result["report"]).read_text())
            self.assertIn("no observable failures", (self.out / "report/report.md").read_text())
            (self.root / "current-release" / "adapter_model.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Cannot resume"):
                experiment(cfg, resume=True)

    def test_recover_when_only_metadata_is_published(self):
        cfg = self.write(dict(self.live, collect={"samples": 1}, stages=[]))
        link = os.link

        def interrupted(source, target):
            if Path(target).name == "rows.jsonl":
                raise KeyboardInterrupt
            link(source, target)

        with (
            patch("codeforge.pipeline.DockerJudge") as docker,
            patch("codeforge.generation.load_generator") as make,
        ):
            docker.return_value.image = JUDGE["image"]
            docker.return_value.return_value = dict(status="pass", public_ok=True, feedback="")
            make.return_value.return_value = "print(3)"
            with (
                patch("codeforge.pipeline.os.link", side_effect=interrupted),
                self.assertRaises(KeyboardInterrupt),
            ):
                experiment(cfg, until="collect")
            path = self.out / ".collection.pending/rows.jsonl"
            self.assertFalse(path.exists())
            self.assertTrue(sidecar(path).exists())
            experiment(cfg, until="collect", resume=True)
            self.assertEqual(make.return_value.call_count, 3)
            self.assertTrue((self.out / "collection/.complete.json").is_file())
