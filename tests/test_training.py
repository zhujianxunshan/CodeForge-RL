"""Training fixtures use a tiny local model and never run generated programs."""

import argparse
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from codeforge.training import add_arguments, sft_prompts, train


def arguments(root, method, rows, *options):
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    data = root / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    return parser.parse_args(
        [
            "--method",
            method,
            "--model",
            str(root),
            "--device",
            "cpu",
            "--data",
            str(data),
            "--out",
            str(root / method),
            "--batch",
            "2",
            "--rank",
            "2",
            "--lr",
            "0.005",
            *options,
        ]
    )


BASE = {"id": "a", "split": "train", "problem": "Print two."}
FIRST = dict(BASE, kind="first", target="print(2)")
REPAIR = dict(BASE, kind="repair", code="print(3)", feedback="Expected 2. Got 3.")
PAIR = dict(FIRST, rejected="print(3)")


class TrainingInputs(unittest.TestCase):
    def test_guard_masks_use_chosen_coordinates(self):
        from codeforge.training.token_guard import select

        old, new = [1, 4, 3, 2, 6, 7], [1, 5, 3, 6, 8, 7, 9]
        edits = select(old, new, "edits")
        self.assertEqual(edits["guard_positions"], [1, 3, 4, 6])
        self.assertEqual(edits["shift_overlap"], 2)
        self.assertEqual(select(old, new, "shifted")["guard_positions"], [0, 2, 4, 6])
        self.assertEqual(select(old, new, "all")["guard_positions"], list(range(7)))
        self.assertEqual(select([1, 2, 3], [1, 2], "edits")["guard_positions"], [1])
        with self.assertRaisesRegex(ValueError, "distinct"):
            select(old, old, "edits")

    def test_paired_negatives_need_explicit_consistent_inputs(self):
        triple = dict(PAIR, rejected_alt="print(0)")
        with tempfile.TemporaryDirectory() as tmp:
            for method, rows, options, reason in [
                ("dpo", [triple], [], "paired-negatives"),
                ("sft", [triple], ["--paired-negatives", "mean"], "Preference options"),
                ("dpo", [triple, PAIR], ["--paired-negatives", "mean"], "rejected_alt"),
                (
                    "dpo",
                    [dict(triple, rejected_alt=" print(3)")],
                    ["--paired-negatives", "joint"],
                    "distinct",
                ),
                (
                    "dpo",
                    [dict(triple, rejected_alt="print(2)")],
                    ["--paired-negatives", "mean"],
                    "distinct",
                ),
                (
                    "dpo",
                    [triple],
                    ["--paired-negatives", "mean", "--preference-loss", "simpo"],
                    "paired_negatives",
                ),
                (
                    "dpo",
                    [triple],
                    [
                        "--paired-negatives",
                        "joint",
                        "--preference-loss",
                        "rpo",
                        "--rpo-token-guard",
                        "all",
                    ],
                    "paired_negatives",
                ),
            ]:
                with (
                    self.subTest(options=options, reason=reason),
                    self.assertRaisesRegex(ValueError, reason),
                ):
                    train(arguments(Path(tmp), method, rows, *options))

    def test_reference_batches_require_one_epoch_and_a_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            for method, options in [
                ("sft", []),
                ("dpo", ["--epochs", "2"]),
                ("dpo", ["--preference-loss", "simpo"]),
            ]:
                with self.subTest(method=method, options=options), self.assertRaises(ValueError):
                    train(
                        arguments(
                            Path(tmp), method, [PAIR], "--reference-batching", "optimizer", *options
                        )
                    )

    def test_guard_requires_pair_rpo(self):
        with tempfile.TemporaryDirectory() as tmp:
            for method, rows, flags in (
                ("sft", [FIRST], []),
                ("dpo", [PAIR], []),
                ("dpo", [PAIR], ["--preference-loss", "dpop"]),
                ("dpo", [PAIR], ["--preference-loss", "rpo", "--rpo-alpha", "0"]),
                ("dpo", [PAIR], ["--preference-loss", "rpo", "--rpo-anchor", "problem"]),
            ):
                with self.subTest(flags=flags), self.assertRaises(ValueError):
                    train(arguments(Path(tmp), method, rows, "--rpo-token-guard", "edits", *flags))

    def test_replica_bounds(self):
        with tempfile.TemporaryDirectory() as temp:
            for method, devices in (("sft", 0), ("dpo", 3), ("grpo", 2)):
                with self.assertRaisesRegex(ValueError, "devices"):
                    train(arguments(Path(temp), method, [FIRST], "--devices", str(devices)))

    def test_context_controls_preserve_order_and_balance_each_task(self):
        rows = [
            dict(REPAIR, id=name, target=f"print({i})", trial=i)
            for name, count in (("a", 5), ("b", 3), ("c", 2))
            for i in range(count)
        ]
        self.assertIs(sft_prompts(rows, None), rows)
        self.assertIs(sft_prompts(rows, "repair"), rows)
        stripped = sft_prompts(rows, "problem")
        self.assertTrue(all(r["kind"] == "first" for r in stripped))
        for row in stripped:
            self.assertEqual(set(row), {"id", "split", "problem", "kind", "target"})
        mixed = sft_prompts(rows, "balanced")
        self.assertEqual(mixed, list(reversed(sft_prompts(rows[::-1], "balanced"))))
        self.assertEqual(sum(r["kind"] == "first" for r in mixed), 5)
        self.assertEqual([r["target"] for r in mixed], [r["target"] for r in rows])
        self.assertTrue(all(r["kind"] == "repair" for r in rows))
        for name in ("a", "b", "c"):
            group = [int(r["kind"] == "first") for r in mixed if r["id"] == name]
            self.assertLessEqual(abs(len(group) - 2 * sum(group)), 1)
        with self.assertRaisesRegex(ValueError, "repair records"):
            sft_prompts([FIRST], "balanced")

    def test_context_comparisons_require_plain_sft_on_repairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method, rows, flags in (
                ("sft", [FIRST], []),
                ("dpo", [PAIR], []),
                ("sft", [dict(REPAIR, target="print(2)")], ["--edit-weight", "4"]),
                ("sft", [dict(REPAIR, target="print(2)")], ["--copy-penalty", "0.02"]),
            ):
                with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "context"):
                    train(arguments(root, method, rows, "--sft-context", "problem", *flags))

    def test_padded_token_budget_keeps_every_record(self):
        from codeforge.training import defaults

        with tempfile.TemporaryDirectory() as tmp:
            for method, n in [("sft", "0"), ("dpo", "-2"), ("grpo", "128")]:
                with self.subTest(method=method), self.assertRaisesRegex(ValueError, "budget"):
                    defaults(arguments(Path(tmp), method, [PAIR], "--micro-batch-tokens", n))

    def test_independent_replay_requires_matching_training_tables(self):
        from codeforge.io import dump
        from codeforge.training import _read_training, defaults

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "labels.jsonl"

            def load(rows, flags=(), pairs=None, method="dpo", loss="rpo"):
                if src.exists():
                    src.unlink()
                dump(src, rows, lines=True)
                opts = ["--rpo-replay", str(src), *flags]
                if loss:
                    opts += ["--preference-loss", loss]
                args = arguments(root, method, pairs or [PAIR], *opts)
                defaults(args)
                return _read_training(args)[0]

            external = dict(FIRST, id="b", problem="Different problem")
            self.assertEqual(load([external])[0]["_rpo_replay"], external)
            for rows in (
                [],
                [FIRST, FIRST],
                [dict(FIRST, split="test")],
                [PAIR],
                [dict(FIRST, problem="Changed")],
                [dict(FIRST, _rpo_replay=FIRST)],
            ):
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    load(rows)
            for flags in (
                ["--rpo-anchor", "problem"],
                ["--rpo-anchor", "pair"],
                ["--rpo-alpha", "0"],
                ["--rpo-token-guard", "edits"],
            ):
                with self.subTest(flags=flags), self.assertRaises(ValueError):
                    load([FIRST], flags)
            for method, loss in (("sft", None), ("dpo", "dpo"), ("dpo", "simpo"), ("dpo", "dpop")):
                with self.subTest(loss=loss), self.assertRaises(ValueError):
                    load([FIRST], method=method, loss=loss)
            with self.assertRaisesRegex(ValueError, "reserved"):
                load([FIRST], pairs=[dict(PAIR, _rpo_replay=FIRST)])

    def test_rejects_inactive_or_unsupported_anchor(self):
        with tempfile.TemporaryDirectory() as tmp:
            for flags in [
                [],
                ["--preference-loss", "simpo"],
                ["--preference-loss", "rpo", "--rpo-alpha", "0"],
                ["--preference-loss", "rpo"],
            ]:
                with (
                    self.subTest(flags=flags),
                    self.assertRaisesRegex(ValueError, "RPO|rpo_anchor"),
                ):
                    train(arguments(Path(tmp), "dpo", [PAIR], "--rpo-anchor", "problem", *flags))

    def test_preference_options_are_method_specific(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arg, value, method, loss in [
                ("--rpo-alpha", "1", "dpo", "dpo"),
                ("--rpo-alpha", "-1", "dpo", "rpo"),
                ("--simpo-gamma", "1", "dpo", "rpo"),
                ("--simpo-gamma", "nan", "dpo", "simpo"),
                ("--dpop-lambda", "-1", "dpo", "dpop"),
                ("--dpop-lambda", "inf", "dpo", "dpop"),
                ("--dpop-lambda", "5", "dpo", "dpo"),
                ("--dpop-lambda", "0", "sft", None),
                ("--beta", "0", "dpo", "dpo"),
                ("--preference-loss", "simpo", "sft", None),
            ]:
                flags = ["--preference-loss", loss] if loss else []
                with self.subTest(arg=arg, loss=loss), self.assertRaises(ValueError):
                    train(arguments(root, method, [PAIR], *flags, arg, value))

    def test_validation_needs_no_model_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method, record, error in [
                ("sft", dict(FIRST, split="dev"), "split=train"),
                ("sft", dict(FIRST, target=" "), "target"),
                ("dpo", dict(PAIR, rejected=PAIR["target"]), "identical"),
                ("grpo", REPAIR, "--tasks"),
            ]:
                with self.subTest(row=record), self.assertRaisesRegex(ValueError, error):
                    train(arguments(root, method, [record]))
            with self.assertRaises(FileExistsError):
                train(arguments(root, "sft", [FIRST], "--out", str(root)))

    def test_task_catalog_guards_grpo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = dict(
                BASE,
                split="test",
                public=[{"input": "", "output": "2"}],
                hidden=[{"input": "9", "output": "2"}],
            )
            path = root / "tasks.jsonl"
            path.write_text(json.dumps(task) + "\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "training task"):
                train(arguments(root, "grpo", [REPAIR], "--tasks", str(path)))


@unittest.skipUnless(
    all(find_spec(p) for p in ("torch", "peft", "transformers")),
    "Install the training extra for local CPU smoke tests",
)
class TrainerSmoke(unittest.TestCase):
    def setUp(self):
        import torch
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        original = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, original)
        torch.set_num_threads(1)
        torch.manual_seed(123)
        vocab = ["<pad>", "<eos>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
        tokenizer = Tokenizer(models.BPE({k: i for i, k in enumerate(vocab)}, []))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        self.tok = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            eos_token="<eos>",
            pad_token="<pad>",
            chat_template="{{messages[0]['content']}}\nAnswer\n",
        )
        self.tok.save_pretrained(self.root)
        cfg = Qwen2Config(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=2048,
            pad_token_id=0,
            eos_token_id=1,
            bos_token_id=1,
        )
        Qwen2ForCausalLM(cfg).save_pretrained(self.root)

    def test_deterministic_mode_is_scoped_even_if_the_first_forward_fails(self):
        import torch

        from codeforge.training.engine import deterministic_ops

        def state():
            return (
                torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cudnn.benchmark,
            )

        before = state()
        args = arguments(self.root, "sft", [FIRST], "--deterministic")
        with self.assertRaises(InterruptedError), deterministic_ops(args):
            self.assertEqual(state(), (True, False, False))
            raise InterruptedError()
        self.assertEqual(state(), before)
        args.device = "cuda"
        with (
            patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": ""}),
            self.assertRaisesRegex(ValueError, "CUBLAS_WORKSPACE_CONFIG"),
            deterministic_ops(args),
        ):
            self.fail("CUDA configuration must be checked before model loading")
        with (
            patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}),
            deterministic_ops(args),
        ):
            self.assertEqual(state(), (True, False, False))
        self.assertEqual(state(), before)
        args.deterministic = False
        with deterministic_ops(args):
            self.assertEqual(state(), before)

    def test_strict_cpu_repeated_fits_match_and_record_the_setting(self):
        from codeforge.training import engine

        for method, rows in (("sft", [FIRST]), ("dpo", [PAIR])):
            records = []
            for i in (1, 2):
                args = arguments(self.root, method, rows, "--deterministic")
                args.out = self.root / f"{method}-{i}"
                args.dry_run = True
                self.assertIs(train(args)["deterministic"], True)
                args.dry_run = False
                original = engine.load

                def checked(settings, load=original):
                    self.assertTrue(engine.torch.are_deterministic_algorithms_enabled())
                    self.assertFalse(engine.torch.is_deterministic_algorithms_warn_only_enabled())
                    return load(settings)

                with patch.object(engine, "load", side_effect=checked):
                    train(args)
                record = json.loads((args.out / "training.json").read_text(encoding="utf8"))
                self.assertIs(record["options"]["deterministic"], True)
                self.assertNotIn("cublas_workspace_config", record["options"])
                records.append(record)
            for field in ("history", "adapter_sha256"):
                self.assertEqual(records[0][field], records[1][field])

    def test_score_pairs_matches_full_causal_logits_and_adapter_reference(self):
        import torch

        from codeforge.cli import configure, dispatch
        from codeforge.io import dump
        from codeforge.training import engine

        pairs = [
            dict(REPAIR, target="print(2+0)", rejected="print(3)"),
            PAIR,
            dict(FIRST, target="print( 1+1 )", rejected="print(100)"),
        ]
        data = self.root / "scores-input.jsonl"
        dump(data, pairs, lines=True)
        parser = configure()
        args = ["score-pairs", "--model", str(self.root), "--data", str(data), "--device", "cpu"]

        def run(name, *flags):
            return dispatch(parser.parse_args([*args, "--out", str(self.root / name), *flags]))

        with patch("codeforge.pair_scores.load_local", side_effect=AssertionError):
            plan = run("single", "--dry-run")
        self.assertNotIn("optimizer_steps", plan)
        self.assertFalse((self.root / "single").exists())

        result = run("single")
        with self.assertRaises(FileExistsError):
            run("single")
        packed = ["--micro-batch-tokens", "8192"]
        run("packed", *packed)
        score = self.root / "packed/scores.json"
        serial = json.loads((self.root / "single/scores.json").read_text())
        parallel = json.loads(score.read_text())
        for private in ("print(", str(self.root), "Print two", "Expected 2"):
            self.assertNotIn(private, score.read_text())
        self.assertEqual(result["scores_sha256"], serial["sha256"])
        self.assertEqual(result["chosen_tokens"], plan["tokens_per_epoch"]["target"]["total"])
        self.assertEqual(result["kinds"], {"first": 2, "repair": 1})
        tok, base = engine.load_local(self.root, "cpu", torch.float32)
        opts = arguments(self.root, "dpo", pairs)
        opts.max_length = 2048
        with torch.no_grad():
            for index, pair in enumerate(pairs):
                item = engine.encode(tok, pair, opts)
                prefix = item["prefix"]
                for slot, label in enumerate(("target", "rejected")):
                    response = item[label]
                    sequence = torch.tensor([prefix + response])
                    logits = base(input_ids=sequence).logits[0, len(prefix) - 1 : -1]
                    expected = logits.log_softmax(-1)[torch.arange(len(response)), response].sum()
                    for record in (serial, parallel):
                        row = record["scores"][index]
                        self.assertEqual(row[slot], len(response))
                        self.assertAlmostEqual(row[slot + 2], expected.item(), delta=5e-5)
        with self.assertRaisesRegex(ValueError, "settings"):
            run("mismatch", "--reference", str(score))
        self.assertFalse((self.root / "mismatch").exists())
        train(opts)
        checkpoint = self.root / "dpo/adapter_model.safetensors"
        before = checkpoint.read_bytes()
        comparison = run("fit", *packed, "--adapter", str(opts.out), "--reference", str(score))
        self.assertEqual(before, checkpoint.read_bytes())
        self.assertEqual(comparison["reference_sha256"], parallel["sha256"])
        self.assertIn("margin_up_chosen_down", comparison["change"]["pair_mean"])
        same = run("repeat", *packed, "--reference", str(score))
        self.assertEqual(set(same["change"]["task_mean"].values()), {0.0})

    def test_configured_token_checks_reuse_the_tokenizer_and_identify_bad_stages(self):
        from codeforge.cli import configure, dispatch
        from codeforge.io import dump
        from codeforge.training import preview

        project = self.root / "prepared"
        project.mkdir()
        dump(project / "sft.jsonl", [FIRST, dict(REPAIR, target=FIRST["target"])], lines=True)
        dump(project / "dpo.jsonl", [PAIR], lines=True)
        stages = [
            dict(method="sft", data="sft.jsonl", batch=2),
            dict(method="dpo", data="dpo.jsonl", batch=1, epochs=3),
        ]
        config = dict(
            version=1,
            mode="live",
            model=str(self.root),
            stages=stages,
            output="runs",
            device="cuda",
        )
        path = project / "config.json"
        dump(path, config)
        parser = configure()
        flags = ["experiment", "--config", str(path), "--until", "train", "--dry-run"]
        with (
            patch("codeforge.training.engine.load", side_effect=AssertionError),
            patch(
                "codeforge.training.preview.load_tokenizer", wraps=preview.load_tokenizer
            ) as load,
            patch("codeforge.pipeline.DockerJudge", side_effect=AssertionError),
        ):
            basic = dispatch(parser.parse_args(flags))
            load.assert_not_called()
            result = dispatch(parser.parse_args(flags + ["--check-tokens"]))
            load.assert_called_once()
        budgets = result.pop("token_budgets")
        self.assertEqual(result, basic)
        self.assertEqual(budgets["sft"]["rows"], 2)
        self.assertEqual(budgets["sft"]["optimizer_steps"], 1)
        self.assertEqual(budgets["dpo"]["optimizer_steps"], 3)
        self.assertIn("rejected", budgets["dpo"]["tokens_per_epoch"])
        stages[1]["max_length"] = 2
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "stage dpo.*row 1"):
            dispatch(parser.parse_args(flags + ["--check-tokens"]))
        self.assertFalse((project / "runs").exists())

    def test_portable_plan_skips_all_weights_and_identifies_token_changes(self):
        from codeforge.cli import configure, dispatch
        from codeforge.io import dump

        project = self.root / "laptop"
        project.mkdir()
        model = project / "model"
        self.tok.save_pretrained(model)
        (model / "config.json").write_bytes((self.root / "config.json").read_bytes())
        dump(project / "solutions.jsonl", [FIRST], lines=True)
        dump(project / "pairs.jsonl", [PAIR], lines=True)
        stages = [
            dict(method="sft", data="solutions.jsonl"),
            dict(method="dpo", data="pairs.jsonl"),
        ]
        config = dict(
            version=1,
            mode="live",
            model="model",
            starting_adapter="gpu-only",
            stages=stages,
            output="out",
            device="cuda",
        )
        path = project / "config.json"
        dump(path, config)
        parser = configure()
        flags = ["experiment", "--config", str(path), "--until", "train"]
        preview = flags + ["--dry-run", "--tokenizer-only"]
        with (
            patch("codeforge.experiment._weights", side_effect=AssertionError),
            patch("codeforge.training.engine.load", side_effect=AssertionError),
            patch("codeforge.experiment._Journal", side_effect=AssertionError),
        ):
            plan = dispatch(parser.parse_args(preview))
            self.assertTrue(plan["tokenizer_only"])
            self.assertFalse(plan["weights_checked"])
            self.assertNotIn("fingerprint", plan)
            self.assertEqual(plan["plan"], ["train/sft", "train/dpo"])
            self.assertEqual(plan["prepared_data"]["tasks"], 1)
            self.tok.chat_template = self.tok.chat_template.replace("Answer", "Output")
            self.tok.save_pretrained(model)
            changed = dispatch(parser.parse_args(preview))
        for name in ("sft", "dpo"):
            a, b = (item["token_budgets"][name] for item in (plan, changed))
            self.assertEqual(a["normalized_rows_sha256"], b["normalized_rows_sha256"])
            self.assertEqual(a["tokens_per_epoch"], b["tokens_per_epoch"])
            self.assertNotEqual(a["encoded_rows_sha256"], b["encoded_rows_sha256"])
        for opts in ([], ["--resume"], ["--dry-run", "--check-tokens"]):
            with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, "safetensors"):
                dispatch(parser.parse_args(flags + opts))
        (model / "model.safetensors").write_bytes(b"fixture")
        with self.assertRaisesRegex(ValueError, "adapter directory"):
            dispatch(parser.parse_args(flags + ["--dry-run"]))
        self.assertFalse((project / "out").exists())

    def test_token_preview_uses_same_sft_and_preference_lengths_without_weights(self):
        from codeforge.training import defaults, engine

        repair = dict(REPAIR, target=FIRST["target"], rejected=REPAIR["code"])
        args = arguments(
            self.root,
            "dpo",
            [PAIR, repair, PAIR],
            "--preference-loss",
            "rpo",
            "--rpo-anchor",
            "problem",
            "--epochs",
            "2",
            "--micro-batch-tokens",
            "8",
            "--devices",
            "2",
            "--dry-run",
        )
        with (
            patch("codeforge.training.engine.load", side_effect=AssertionError),
            patch("codeforge.training.parallel.launch", side_effect=AssertionError),
        ):
            report = train(args)
        self.assertFalse(args.out.exists())
        self.assertTrue(report["dry_run"])
        self.assertEqual((report["rows"], report["tasks"]), (3, 1))
        self.assertEqual(report["max_length"], 2048)
        self.assertEqual(report["kinds"], {"first": 2, "repair": 1})
        self.assertEqual(report["last_batch"], 1)
        self.assertEqual(report["optimizer_steps"], 4)
        self.assertEqual(report["main_rows_over_group_budget"], 3)
        lengths = report["tokens_per_epoch"]
        items = [engine.encode(self.tok, r, args) for r in (PAIR, repair, PAIR)]
        for key in ("prefix", "target", "rejected"):
            self.assertEqual(lengths[key]["total"], sum(len(i[key]) for i in items))
        self.assertEqual(lengths["extra_prefix"]["total"], len(items[1]["anchor_prefix"]))
        self.assertEqual(lengths["extra_target"]["total"], len(items[1]["target"]))
        self.assertNotIn(REPAIR["feedback"], json.dumps(report))
        self.assertNotIn(FIRST["target"], json.dumps(report))
        sft = arguments(self.root, "sft", [repair], "--sft-context", "problem", "--dry-run")
        defaults(sft)
        summary = train(sft)
        self.assertEqual(summary["kinds"], {"first": 1})
        expected = engine.encode(self.tok, FIRST, sft)
        self.assertEqual(summary["tokens_per_epoch"]["prefix"]["total"], len(expected["prefix"]))
        self.assertFalse(sft.out.exists())

    def test_token_preview_grpo_reserves_rollouts_and_never_runs_judge(self):
        example = dict(REPAIR, cases_sha256="7" * 64)
        exchange = self.root / "exchange"
        args = arguments(
            self.root,
            "grpo",
            [example, example],
            "--samples",
            "3",
            "--epochs",
            "2",
            "--max-new-tokens",
            "12",
            "--reward-dir",
            str(exchange),
            "--dry-run",
        )
        with patch("codeforge.training.engine.run", side_effect=AssertionError):
            report = train(args)
        self.assertFalse(args.out.exists() or exchange.exists())
        self.assertEqual(report["planned_completions"], 12)
        self.assertEqual(report["max_generated_tokens"], 144)
        self.assertEqual(report["batches"], 2)
        self.assertNotIn("optimizer_steps", report)
        lengths = report["tokens_per_epoch"]
        self.assertEqual(lengths["longest_sequence"]["max"], lengths["prefix"]["max"] + 12)
        args.max_length = lengths["longest_sequence"]["max"] - 1
        with self.assertRaisesRegex(ValueError, "Training row 1"):
            train(args)
        self.assertFalse(args.out.exists() or exchange.exists())

    def test_token_preview_uses_only_config_and_tokenizer(self):
        (self.root / "model.safetensors").unlink()
        args = arguments(
            self.root, "sft", [FIRST], "--dry-run", "--profile", "plain", "--device", "cuda"
        )
        report = train(args)
        self.assertEqual(report["optimizer_steps"], 1)
        self.assertEqual(report["profile"], "plain")
        self.assertFalse(args.out.exists())
        args.max_length = 2
        with self.assertRaisesRegex(ValueError, "Training row 1"):
            train(args)

    def test_first_divergence_compares_both_contexts_with_real_model_and_adapter(self):
        import importlib.util

        import torch
        from transformers import AutoModelForCausalLM

        from codeforge.training import engine

        module = Path(__file__).resolve().parents[1] / "examples/first_divergence.py"
        spec = importlib.util.spec_from_file_location("first_divergence", module)
        example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(example)
        data = [dict(REPAIR, target=FIRST["target"], rejected=REPAIR["code"])]
        options = arguments(self.root, "dpo", data, "--max-length", "2048")
        options.rpo_anchor = "problem"
        item = list(example.prepare(data, self.tok, options))[0]
        arg = ["--model", str(self.root), "--device", "cpu", "--data", str(options.data)]
        first = self.root / "analysis.json"
        result = example.main([*arg, "--out", str(first), "--details"])
        self.assertIsNone(result["adapter"])
        summary = result["sets"][0]
        self.assertEqual(summary["pairs"], 1)
        self.assertEqual(summary["different_at_start"], 0)
        self.assertNotIn("print(2)", first.read_text())
        self.assertNotIn(REPAIR["feedback"], first.read_text())
        model = AutoModelForCausalLM.from_pretrained(self.root, local_files_only=True).eval()
        encoded = engine.encode(self.tok, data[0], options)
        j = item["shared"]
        self.assertEqual(encoded["target"][:j], encoded["rejected"][:j])
        self.assertNotEqual(encoded["target"][j], encoded["rejected"][j])
        for context, prefix in (("repair", "prefix"), ("first", "anchor_prefix")):
            sequence = encoded[prefix] + encoded["target"]
            with torch.no_grad():
                full = model(input_ids=torch.tensor([sequence])).logits[0]
            probs = full[len(encoded[prefix]) + j - 1].softmax(-1)
            observed = summary[context]["mean_probability"]
            self.assertAlmostEqual(sum(observed.values()), 1)
            for k in ("target", "original"):
                self.assertAlmostEqual(observed[k], probs[item[k]].item(), places=6)
        with self.assertRaisesRegex(ValueError, "already exists"):
            example.main([*arg, "--out", str(first)])
        options.rpo_anchor = None
        train(options)
        adapted = self.root / "adapted.json"
        probe = example.main([*arg, "--out", str(adapted), "--adapter", str(options.out)])
        self.assertIsNotNone(probe["adapter"])
        self.assertNotIn("observations", probe["sets"][0])
        self.assertEqual(
            summary["prefixes_and_labels_sha256"], probe["sets"][0]["prefixes_and_labels_sha256"]
        )
        tied = example.classify(torch.tensor([2.0, 2.0, -1.0]), 1, 0)
        self.assertEqual((tied["tied_max"], tied["top"]), (1, "original"))
        bad = [dict(data[0], rejected="print(-1)")]
        with self.assertRaisesRegex(ValueError, "copy"):
            list(example.prepare(bad, self.tok, options))
        with self.assertRaisesRegex(ValueError, "finite"):
            example.classify(torch.tensor([0.0, float("nan")]), 0, 1)

    def test_fenced_chat_tokens_agree_for_sft_dpo_sampling_and_inference(self):
        from codeforge import coder
        from codeforge.generation import load_generator
        from codeforge.prompts import extract, prompt
        from codeforge.training import defaults, engine

        row = dict(REPAIR, target="print(2)")
        cfg = arguments(
            self.root, "sft", [FIRST, row], "--profile", "fenced", "--max-length", "2048"
        )
        defaults(cfg)
        net = load_generator(
            argparse.Namespace(
                model=self.root,
                device="cpu",
                adapter=None,
                profile="fenced",
                temperature=0,
                max_new_tokens=32,
            )
        )
        for item in [FIRST, row]:
            encoded = engine.encode(self.tok, item, cfg)
            self.assertEqual(encoded["prefix"], net.encode(prompt(item)))
            self.assertTrue(self.tok.decode(encoded["prefix"]).endswith(coder.OPENING))
            answer = encoded["target"]
            self.assertTrue(self.tok.decode(answer).startswith("print(2)"))
            self.assertEqual(answer[-1], self.tok.eos_token_id)
            for stopped in (answer, answer[:-1], answer + [self.tok.pad_token_id]):
                self.assertEqual(engine._program(self.tok, stopped, "fenced"), "print(2)")
                self.assertEqual(extract(coder.fenced_response(self.tok, stopped)), "print(2)")
            missing = self.tok.encode("print(2)", add_special_tokens=False)
            self.assertEqual(engine._program(self.tok, missing, "fenced"), "")
            self.assertEqual(
                engine._program(self.tok, missing + [self.tok.eos_token_id], "fenced"), ""
            )
            self.assertEqual(engine._program(self.tok, answer[:-1], "default"), "")
        self.assertEqual(train(cfg)["steps"], 1)
        dpo = arguments(
            self.root,
            "dpo",
            [PAIR],
            "--profile",
            "fenced",
            "--adapter",
            str(cfg.out),
            "--max-length",
            "2048",
        )
        self.assertEqual(train(dpo)["steps"], 1)
        self.assertEqual(
            json.loads((dpo.out / "training.json").read_text())["options"]["profile"], "fenced"
        )

    def test_fenced_stops_per_sequence_without_qwen_token_ids(self):
        import torch
        from transformers import Qwen2ForCausalLM

        from codeforge import coder
        from codeforge.generation import load_generator
        from codeforge.prompts import extract, prompt
        from codeforge.training import engine

        model = load_generator(
            argparse.Namespace(
                model=self.root,
                device="cpu",
                adapter=None,
                profile="fenced",
                temperature=0,
                max_new_tokens=32,
            )
        )
        sequences = [model.encode(prompt(x)) for x in (FIRST, REPAIR)]
        good = self.tok.encode("print(2)\n```", add_special_tokens=False)
        short = self.tok.encode("pass", add_special_tokens=False) + [self.tok.eos_token_id]

        def complete(_model, *, input_ids, stopping_criteria, **kw):
            ids = input_ids
            for j, token in enumerate(good):
                pos = short[j] if j < len(short) else self.tok.pad_token_id
                ids = torch.cat((ids, torch.tensor([[token], [pos]])), dim=1)
                hit = stopping_criteria(ids, None).tolist()
                self.assertEqual(hit, [j == len(good) - 1, j >= len(short) - 1])
            return ids

        with patch.object(Qwen2ForCausalLM, "generate", complete):
            results = model.batch(sequences, 17)
            stats = []
            self.assertEqual(model.batch(sequences, 17, diagnostics=stats), results)
        self.assertEqual(stats, [[len(good), "fence"], [len(short), "eos"]])
        self.assertEqual(extract(results[0]), "print(2)")
        self.assertEqual(results[1], "")
        probe = coder.fence_stop(self.tok, 1, 1, "cpu", end_ids=(self.tok.eos_token_id,))
        for x in coder.END_IDS:
            self.assertFalse(probe(torch.tensor([[42, x]])).item())
        self.assertTrue(probe(torch.tensor([[42, self.tok.eos_token_id]])).item())
        net = Qwen2ForCausalLM.from_pretrained(self.root, local_files_only=True)
        cfg = argparse.Namespace(profile="fenced", temperature=0.8, samples=2, max_new_tokens=32)

        def multi(_model, **kw):
            kw["input_ids"] = kw["input_ids"].expand(2, -1)
            return complete(_model, **kw)

        with patch.object(Qwen2ForCausalLM, "generate", multi):
            answers = engine.sample(net, self.tok, sequences[0], cfg)
        self.assertEqual(answers, [good, short])

    def test_batched_left_padding_eos_and_raw_predict_on_tiny_cpu_model(self):
        import torch
        from transformers import Qwen2ForCausalLM

        from codeforge.cli import configure, dispatch
        from codeforge.generation import load_generator
        from codeforge.io import read_jsonl
        from codeforge.protocol import read_protocol

        parser = configure()
        fixtures = Path(__file__).resolve().parents[1] / "src/codeforge/fixtures/tasks.jsonl"
        requests = self.root / "inputs.jsonl"
        dispatch(
            parser.parse_args(
                [
                    "prepare-requests",
                    "--split",
                    "train",
                    "--tasks",
                    str(fixtures),
                    "--out",
                    str(requests),
                ]
            )
        )
        args = parser.parse_args(
            [
                "predict",
                "--device",
                "cpu",
                "--model",
                str(self.root),
                "--input",
                str(requests),
                "--out",
                str(self.root / "raw.jsonl"),
                "--max-new-tokens",
                "4",
                "--samples",
                "2",
                "--greedy-first",
                "--temperature",
                "0.75",
                "--batch-size",
                "2",
            ]
        )
        model = load_generator(args)

        def complete(_model, *, input_ids, attention_mask, **kwargs):
            self.assertEqual(attention_mask.tolist(), [[0, 0, 1], [1, 1, 1]])
            self.assertEqual(input_ids.tolist(), [[0, 0, 9], [0, 7, 8]])
            tail = torch.tensor([[9, 1, 0, 0], [7, 8, 9, 1]])
            return torch.cat((input_ids, tail), dim=1)

        with patch.object(Qwen2ForCausalLM, "generate", complete):
            self.assertEqual(
                model.batch([[9], [0, 7, 8]], 18),
                [self.tok.decode([9]), self.tok.decode([7, 8, 9])],
            )
        summary = dispatch(args)
        self.assertEqual((summary["batches"], summary["trials"]), (4, 6))
        self.assertEqual(
            [(r["id"], r["trial"]) for r in read_jsonl(args.out)],
            [(q["id"], j) for q in read_jsonl(requests) for j in range(2)],
        )
        info = read_protocol(args.out)["first_decode"]["batch"]
        self.assertEqual((info["batch"], info["schedule"]), (2, "greedy-then-sample"))
        self.assertEqual(info["device"], "cpu")
        args.profile = "plain"
        args.out = self.root / "plain.jsonl"
        self.assertEqual(dispatch(args)["trials"], 6)
        self.assertEqual(read_protocol(args.out)["first_decode"]["profile"], "plain")

    @unittest.skipUnless(
        os.getenv("CODEFORGE_DISTRIBUTED_TESTS") == "1", "opt in to a spawned inference replica"
    )
    def test_spawned_prediction_reuses_verified_batches_after_parent_failure(self):
        from codeforge import prediction_workers
        from codeforge.cli import configure, dispatch
        from codeforge.protocol import read_protocol, sidecar

        work = self.root / "collect"
        work.mkdir()
        model = str(self.root)
        fixtures = Path(__file__).resolve().parents[1] / "src/codeforge/fixtures/tasks.jsonl"
        requests = str(work / "inputs.jsonl")
        parser = configure()
        dispatch(
            parser.parse_args(
                [
                    "prepare-requests",
                    "--split",
                    "train",
                    "--tasks",
                    str(fixtures),
                    "--out",
                    requests,
                ]
            )
        )
        prefix = [
            "predict",
            "--model",
            model,
            "--input",
            requests,
            "--device",
            "cpu",
            "--max-new-tokens",
            "4",
            "--samples",
            "2",
            "--greedy-first",
            "--temperature",
            "0.7",
            "--batch-size",
            "1",
        ]
        prefix.append("--diagnostics")
        one = work / "one.jsonl"
        two = work / "two.jsonl"
        result = dispatch(parser.parse_args([*prefix, "--out", str(one)]))
        parallel = [*prefix, "--out", str(two), "--devices", "2"]
        original = prediction_workers._generate

        def interrupt(model, item, args):
            original(model, item, args)
            raise RuntimeError("parent interrupted")

        interrupted = patch.object(prediction_workers, "_generate", side_effect=interrupt)
        with interrupted, self.assertRaisesRegex(RuntimeError, "parent interrupted"):
            dispatch(parser.parse_args(parallel))
        self.assertFalse(two.exists())
        self.assertFalse(sidecar(two).exists())
        complete = list((work / "two.jsonl.partial").glob("[0-9]*.json"))
        self.assertTrue(complete)
        retried = dispatch(parser.parse_args([*parallel, "--resume"]))
        self.assertEqual(retried["trials"], result["trials"])
        self.assertEqual(retried["batches"], result["batches"])
        self.assertEqual(retried["active_replicas"], 2)
        self.assertEqual(retried["reused_batches"], len(complete))
        self.assertEqual(retried["diagnostics"], result["diagnostics"])
        self.assertEqual(sum(result["diagnostics"]["stops"].values()), result["trials"])
        self.assertEqual(sum(result["diagnostics"]["invalid_by_stop"].values()), result["invalid"])
        self.assertEqual(one.read_bytes(), two.read_bytes())
        self.assertFalse((work / "two.jsonl.partial").exists())
        info = read_protocol(two)
        self.assertEqual(info["first_decode"]["batch"].pop("devices"), 2)
        self.assertEqual(info, read_protocol(one))

    def test_resume_mid_epoch_replays_identical_sft_and_pair_updates(self):
        self.check_resume("rpo")

    def test_dpop_resume_uses_original_parent_for_both_references(self):
        self.check_resume("dpop")

    def test_guard_resume_keeps_frozen_token_scores_and_training_counts(self):
        self.check_resume("rpo", guard="shifted")

    def test_optimizer_reference_cache_survives_restart(self):
        self.check_resume("rpo", guard="edits", matched=True)

    def test_paired_negatives_resume_uses_both_original_references(self):
        self.check_resume("rpo", matched=True, paired=True)

    def test_replay_checkpoint_resume_preserves_the_aligned_auxiliary_loss(self):
        self.check_resume("rpo", matched=True, paired=True, replay=True)

    def test_sft_retention_resume_reproduces_kl_counts_and_weights(self):
        self.check_resume("dpo", retention=True)

    def check_resume(
        self, objective, guard=None, matched=False, paired=False, replay=False, retention=False
    ):
        from codeforge.experiment import experiment
        from codeforge.io import dump
        from codeforge.training.checkpoint import Checkpoint

        work = self.root / "study"
        work.mkdir()
        for method, row in (("sft", REPAIR), ("dpo", PAIR)):
            rows = [dict(row, target=f"print({i})") for i in [2, 4, 5, 8, 11]]
            if retention and method == "sft":
                rows[:2] = [FIRST, dict(FIRST, target="print(1+1)")]
            if matched and method == "dpo":
                rows.extend(dict(row, target=f"print({i})") for i in (14, 15, 16, 17))
            if method == "dpo" and paired:
                rows = [dict(row, rejected_alt="print(32)") for row in rows]
            dump(work / (method + ".jsonl"), rows, lines=True)
        options = dict(batch=2, epochs=2, checkpoint_every=2, micro_batch_tokens=1600)
        stages = [
            dict(options, method="sft", data="sft.jsonl", rank=2),
            dict(options, method="dpo", data="dpo.jsonl", preference_loss=objective),
        ]
        if retention:
            stages[0].update(
                sft_loss="dft", first_kl=0.4, first_kl_tokens=3, first_kl_mode="uniform"
            )
        if replay:
            stages[-1]["rpo_replay"] = "labels.jsonl"
            labels = [
                dict(FIRST, id=f"label{i}", problem=f"Return {i}", target=f"print({i})")
                for i in range(len(rows))
            ]
            dump(work / "labels.jsonl", labels, lines=True)
        if guard:
            stages[-1]["rpo_token_guard"] = guard
        if matched:
            stages[-1].update(epochs=1, reference_batching="optimizer")
        if paired:
            stages[-1]["paired_negatives"] = "joint"
        config = dict(version=1, mode="live", device="cpu", model="..", stages=stages)
        reference = work / "reference.json"
        run = work / "run.json"
        dump(reference, dict(config, output="full"))
        dump(run, dict(config, output="partial"))
        experiment(reference, until="train")
        original = Checkpoint.save

        def interrupt(state, history):
            original(state, history)
            if len(history) == 4:
                raise InterruptedError("preempted")

        for i, method in enumerate(("sft", "dpo")):
            with patch.object(Checkpoint, "save", interrupt), self.assertRaises(InterruptedError):
                experiment(run, until="train", resume=bool(i))
            path = work / "partial" / f".train-{method}.safetensors"
            raw = path.read_bytes()
            self.assertNotIn(b"Print two", raw)
            self.assertFalse((work / "partial" / f"train-{method}").exists())
            path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                experiment(run, until="train", resume=True)
            path.write_bytes(raw)
            if not i:
                wrong = raw
            else:
                path.write_bytes(wrong)
                with self.assertRaisesRegex(ValueError, "does not match"):
                    experiment(run, until="train", resume=True)
                path.write_bytes(raw)
        experiment(run, until="train", resume=True)
        self.assertFalse(list((work / "partial").glob("*.safetensors")))
        for method in ("sft", "dpo"):
            folder = f"train-{method}/adapter"
            saved = [
                json.loads((work / key / folder / "training.json").read_text())
                for key in ("full", "partial")
            ]
            if retention and method == "sft":
                self.assertEqual(saved[0]["first_kl"], saved[1]["first_kl"])
                self.assertEqual(saved[0]["first_kl"]["positions_per_epoch"], 6)
                self.assertEqual(saved[0]["options"]["sft_loss"], "dft")
                self.assertGreater(saved[0]["first_kl"]["mean_kl"], 0.0)
            if matched and method == "dpo":
                self.assertEqual(saved[0]["options"]["reference_batching"], "optimizer")
                if replay:
                    self.assertEqual(saved[0]["replay_supervision"], saved[1]["replay_supervision"])
                    self.assertEqual(saved[0]["options"]["rpo_anchor"], "replay")
                    self.assertEqual(saved[0]["replay_supervision"]["rows"], 9)
                if paired:
                    self.assertEqual(saved[0]["options"]["paired_negatives"], "joint")
                    self.assertGreater(saved[0]["preference_tokens"]["rejected_alt"], 0)
                    self.assertNotIn("guard_active", saved[0]["history"][0])
                if guard:
                    self.assertEqual(saved[0]["history"][0]["guard_active"], 0)
                self.assertEqual(saved[0]["steps"], 5)
            else:
                self.assertEqual(saved[0]["steps"], 6)
            self.assertEqual(saved[0]["history"], saved[1]["history"])
            if guard and method == "dpo":
                self.assertEqual(saved[0]["token_guard"], saved[1]["token_guard"])
                self.assertEqual(saved[0]["options"]["rpo_token_guard"], guard)
            self.assertEqual(saved[0]["adapter_sha256"], saved[1]["adapter_sha256"])

    def test_frozen_batches_replay_row_order_and_rank_assignment(self):
        import random

        from codeforge.training import batching, engine
        from codeforge.training.parallel import Replicas

        data = [
            dict(prefix=[1] * w, target=[2], rejected=[3], row=i)
            for i, w in enumerate([3, 7, 1, 4, 8, 2, 3, 9, 4])
        ]
        args = argparse.Namespace(
            seed=17, reference_batching="optimizer", batch=4, micro_batch_tokens=24
        )
        original = list(range(9))
        shuffled = list(data)
        random.Random(17).shuffle(shuffled)
        for rank in range(3):
            replicas = Replicas(rank, 3)
            expected = []
            observed = []
            for start in range(0, len(data), 4):
                part = replicas.local(shuffled[start : start + 4])
                expected.extend([[r["row"] for r in group] for group in batching.groups(part, 24)])

            def collect(_, rows, budget):
                return [[r["row"] for r in group] for group in batching.groups(rows, budget)]

            with patch.object(engine, "_references", side_effect=collect) as calls:
                engine._cache_references(None, data, args, replicas)
            for call in calls.call_args_list:
                observed.extend(collect(*call.args))
            self.assertEqual(expected, observed)
            self.assertEqual([r["row"] for r in data], original)

    def test_paired_negatives_gradient_symmetry_and_limits(self):
        from types import SimpleNamespace

        import torch

        from codeforge.training.contrast import objective, reduce_margins

        a = torch.tensor(
            [[-0.7, 1.5], [3.0, 3.0], [0.0, 0.0], [1.0e6, -1.0e6]],
            requires_grad=True,
            dtype=torch.float64,
        )
        beta = 0.7
        mean = reduce_margins(a, beta, "mean")
        joint = reduce_margins(a, beta, "joint")
        self.assertTrue(torch.isfinite(joint).all())
        torch.testing.assert_close(joint, reduce_margins(a.flip(1), beta, "joint"))
        torch.testing.assert_close(mean, torch.nn.functional.softplus(-a * beta).mean(1))
        torch.testing.assert_close(joint[:3], (1 + (-a[:3] * beta).exp().mean(1)).log())
        self.assertTrue((joint >= mean - 1e-12).all())
        pair_grad = torch.autograd.grad(mean.sum(), a)[0]
        both_grad = torch.autograd.grad(joint.sum(), a)[0]
        torch.testing.assert_close(pair_grad[1:3], both_grad[1:3])
        self.assertTrue(abs(pair_grad[0, 0]) < abs(both_grad[0, 0]))
        self.assertTrue(abs(pair_grad[0, 1]) > abs(both_grad[0, 1]))
        with self.assertRaisesRegex(ValueError, "two"):
            reduce_margins(a[:, :1], beta, "mean")
        good, bad, alt = [
            torch.tensor(z, dtype=torch.float64, requires_grad=True)
            for z in ([-0.1, -0.4], [-0.2], [-0.3, -0.8, -0.5])
        ]
        row = dict(reference=0.4, reference_alt=-0.9)
        args = SimpleNamespace(
            preference_loss="rpo", beta=beta, paired_negatives="mean", rpo_alpha=0.2
        )
        direct = objective(good, bad, alt, row, args)
        classic = (
            sum(
                torch.nn.functional.softplus(-beta * (good.sum() - z.sum() - ref))
                for z, ref in [(bad, 0.4), (alt, -0.9)]
            )
            / 2
            - 0.2 * good.mean()
        )
        torch.testing.assert_close(direct, classic)
        torch.testing.assert_close(
            torch.autograd.grad(direct, (good, bad, alt)),
            torch.autograd.grad(classic, (good, bad, alt)),
        )

    def test_paired_negatives_preview_and_fit_match(self):
        from codeforge.training import defaults, preview

        rows = [
            dict(PAIR, rejected_alt="print(0)"),
            dict(PAIR, rejected_alt="print(99999999)"),
            dict(REPAIR, target="print(2)", rejected="print(6)", rejected_alt="print(1)"),
        ]
        for mode, loss in [("mean", "dpo"), ("mean", "rpo"), ("joint", "rpo")]:
            args = arguments(
                self.root,
                "dpo",
                rows,
                "--paired-negatives",
                mode,
                "--preference-loss",
                loss,
                "--micro-batch-tokens",
                "4096",
                "--reference-batching",
                "optimizer",
            )
            args.out = self.root / (mode + "-" + loss)
            defaults(args)
            planned = preview.plan(args, rows)
            self.assertEqual(planned["paired_negatives"], mode)
            self.assertEqual(planned["optimizer_steps"], 2)
            train(args)
            measured = json.loads((args.out / "training.json").read_text())
            self.assertEqual(measured["steps"], 2)
            self.assertEqual(measured["options"]["paired_negatives"], mode)
            self.assertEqual(measured["encoded_rows_sha256"], planned["encoded_rows_sha256"])
            for k in ("prefix", "target", "rejected", "rejected_alt"):
                self.assertEqual(
                    measured["preference_tokens"][k], planned["tokens_per_epoch"][k]["total"]
                )
            if loss == "dpo":
                self.assertAlmostEqual(measured["history"][0]["loss"], 0.69314718, places=5)
        too_long = [dict(PAIR, rejected_alt="print(1)" * 300)]
        with self.assertRaisesRegex(ValueError, "Alternate rejected"):
            train(arguments(self.root, "dpo", too_long, "--paired-negatives", "joint"))

    def test_guarded_rpo_gradients_and_counts(self):
        import torch

        from codeforge.training import engine

        # The aggregate improves. Only one selected token drops past the tolerance.
        good = torch.tensor([-1.5, -2.5, -0.75, -0.25], dtype=torch.float64, requires_grad=True)
        bad = torch.tensor([-1.5, -2.75], dtype=torch.float64, requires_grad=True)
        args = argparse.Namespace(preference_loss="rpo", beta=0.1, rpo_alpha=0.2)
        row = dict(reference=-0.75, guard_positions=[0, 2, 3], guard_reference=[-1.0, -0.7, -3.0])
        base = engine._pair_scores(good, bad, row, args)
        args.rpo_token_guard = "edits"
        value = engine._pair_scores(good, bad, row, args)
        self.assertAlmostEqual(float((value - base).detach()), 0.5 * 0.4 / 3)
        (value - base).backward()
        torch.testing.assert_close(good.grad, good.new_tensor([-1 / 6, 0.0, 0.0, 0.0]))
        torch.testing.assert_close(bad.grad, torch.zeros_like(bad))
        self.assertEqual(row["_guard_active"].item(), 1)
        self.assertFalse(row["_guard_active"].requires_grad)

    def test_guarded_preview_and_training_match_for_each_mask(self):
        rows = [PAIR, dict(PAIR, target="a = 2\\nprint(a)"), dict(PAIR, rejected="print(3 + 1)")]
        per_mask = {}
        for mode in ("edits", "shifted", "all"):
            flags = ["--preference-loss", "rpo", "--rpo-token-guard", mode, "--epochs", "2"]
            if mode != "all":
                flags.extend(["--micro-batch-tokens", "4096"])
            opts = arguments(self.root, "dpo", rows, *flags)
            opts.out = self.root / mode
            preview = train(arguments(self.root, "dpo", rows, "--dry-run", *flags))
            self.assertEqual(preview["rpo_token_guard"], mode)
            train(opts)
            info = json.loads((opts.out / "training.json").read_text())
            self.assertEqual(info["encoded_rows_sha256"], preview["encoded_rows_sha256"])
            stats = info["token_guard"]
            per_mask[mode] = stats["positions_per_epoch"]
            self.assertEqual(
                per_mask[mode], preview["tokens_per_epoch"]["guard_positions"]["total"]
            )
            self.assertEqual(stats["observed"], per_mask[mode] * 2)
            self.assertEqual(sum(x["guard_active"] for x in info["history"]), stats["active"])
            self.assertEqual(info["history"][0]["guard_active"], 0)
            if mode == "all":
                self.assertEqual(per_mask[mode], info["preference_tokens"]["target"])
        self.assertEqual(per_mask["edits"], per_mask["shifted"])
        self.assertLess(per_mask["edits"], per_mask["all"])

    def test_failed_snapshot_write_preserves_previous_file(self):
        from codeforge.experiment import experiment
        from codeforge.io import dump
        from codeforge.training import checkpoint

        work = self.root / "study"
        work.mkdir()
        dump(work / "sft.jsonl", [FIRST, dict(REPAIR, target="print(2)"), FIRST], lines=True)
        config = work / "experiment.json"
        dump(
            config,
            dict(
                version=1,
                mode="live",
                device="cpu",
                model="..",
                output="fit",
                stages=[dict(method="sft", data="sft.jsonl", checkpoint_every=1)],
            ),
        )
        path = work / "fit/.train-sft.safetensors"
        original = checkpoint.save_file
        committed = []

        def fail(tensors, target, metadata):
            if path.exists():
                committed.append(path.read_bytes())
                Path(target).write_bytes(b"incomplete")
                raise OSError("disk interrupted")
            original(tensors, target, metadata=metadata)

        with patch.object(checkpoint, "save_file", fail), self.assertRaises(OSError):
            experiment(config, until="train")
        self.assertEqual(path.read_bytes(), committed[0])
        experiment(config, until="train", resume=True)
        self.assertFalse(path.exists())

    @unittest.skipUnless(
        os.getenv("CODEFORGE_DISTRIBUTED_TESTS") == "1", "opt in to two local Gloo workers"
    )
    def test_two_workers_recover_after_last_update_before_publication(self):
        from codeforge.experiment import experiment
        from codeforge.io import dump

        work = self.root / "study"
        work.mkdir()
        dump(work / "dpo.jsonl", [PAIR, PAIR, PAIR], lines=True)
        config = work / "experiment.json"
        dump(
            config,
            dict(
                version=1,
                mode="live",
                device="cpu",
                model="..",
                output="run",
                stages=[
                    dict(
                        method="dpo",
                        data="dpo.jsonl",
                        checkpoint_every=2,
                        devices=2,
                        batch=2,
                        rank=2,
                    )
                ],
            ),
        )
        actual = []

        def stop_after_training(args):
            train(args)
            actual.append(json.loads((args.out / "training.json").read_text()))
            raise InterruptedError("lost before publishing")

        with (
            patch("codeforge.training.train", stop_after_training),
            self.assertRaises(InterruptedError),
        ):
            experiment(config, until="train")
        path = work / "run/.train-dpo.safetensors"
        self.assertTrue(path.is_file())
        experiment(config, until="train", resume=True)
        info = json.loads((work / "run/train-dpo/adapter/training.json").read_text())
        self.assertEqual(info, actual[0])
        self.assertFalse(path.exists())

    def test_context_arms_share_all_targets_and_supervision_budgets(self):
        rows = [dict(REPAIR, target=f"print({n})") for n in (1, 2)]
        logs = []
        for arm in ("repair", "problem", "balanced"):
            args = arguments(
                self.root, "sft", rows, "--sft-context", arm, "--out", str(self.root / arm)
            )
            train(args)
            log = json.loads((args.out / "training.json").read_text())
            self.assertEqual(log["options"]["sft_context"], arm)
            self.assertEqual(log["options"]["edit_weight"], 1)
            self.assertEqual(log["options"]["copy_penalty"], 0)
            self.assertEqual(log["kinds"], {"repair": 2})
            logs.append(log)
        self.assertEqual(logs[0]["prompt_kinds"], {"repair": 2})
        self.assertEqual(logs[1]["prompt_kinds"], {"first": 2})
        self.assertEqual(logs[2]["prompt_kinds"], {"first": 1, "repair": 1})
        for key in (
            "normalized_rows_sha256",
            "target_sha256",
            "target_tokens_sha256",
            "supervised_tokens",
            "steps",
        ):
            self.assertEqual(len({log[key] for log in logs}), 1)
        self.assertEqual(len({log["input_tokens"] for log in logs}), 3)
        self.assertEqual(len({log["prompt_assignment_sha256"] for log in logs}), 3)

    def test_micro_batches_keep_token_alignment_objectives_and_gradients(self):
        import torch

        from codeforge.training import batching, engine

        first = dict(FIRST, problem="Longer request. Print two and stop.")
        fixed = dict(REPAIR, target="print(1+1)")
        for obj in ("sft", "retention", "dpo", "rpo", "simpo", "dpop"):
            sft = obj in ("sft", "retention")
            args = arguments(
                self.root,
                "sft" if sft else "dpo",
                [FIRST],
                *(
                    ["--first-kl", "0.8", "--first-kl-mode", "uniform", "--sft-loss", "dft"]
                    if obj == "retention"
                    else []
                    if sft
                    else ["--preference-loss", obj]
                ),
            )
            tok, model = engine.load(args)
            examples = [first, fixed, dict(first, target="print(2 + 0)")]
            if not sft:
                examples = [dict(r, rejected="print(17)") for r in examples]
            rows = [engine.encode(tok, row, args) for row in examples]
            scales = {id(row): w for row, w in zip(rows, [0.2, 1.3, 1.5])}
            self.assertEqual([len(g) for g in batching.groups(rows, 1)], [1, 1, 1])
            groups = list(batching.groups(rows, 4096))
            self.assertEqual([len(g) for g in groups], [3])
            if not sft and obj != "simpo":
                with torch.no_grad():
                    engine._references(model, rows, None)
                    ref = [(r["reference"], r["reference_chosen"]) for r in rows]
                    engine._references(model, rows, 4096)
                for index, (r, (expected, chosen)) in enumerate(zip(rows, ref)):
                    self.assertAlmostEqual(r["reference"], expected, delta=2e-5)
                    self.assertAlmostEqual(r["reference_chosen"], chosen, delta=2e-5)
                    r["reference"] = expected + 0.3
                    r["reference_chosen"] = chosen + (-1 if index % 2 else 1) * 0.1
            gradients = []
            losses = []
            for parts in ([[r] for r in rows], groups):
                model.zero_grad(set_to_none=True)
                value = 0.0
                for chunk in parts:
                    loss = engine.batch_loss(model, chunk, args, scales) / len(rows)
                    loss.backward()
                    value += loss.item()
                losses.append(value)
                gradients.append(
                    torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])
                )
            with self.subTest(obj=obj):
                self.assertAlmostEqual(losses[0], losses[1], delta=3e-6)
                torch.testing.assert_close(gradients[0], gradients[1], atol=2e-6, rtol=1e-4)

    def test_training_with_micro_batches_and_partial_tail(self):
        for method, rows in (("sft", [FIRST] * 3), ("dpo", [PAIR] * 3)):
            args = arguments(self.root, method, rows, "--micro-batch-tokens", "4096")
            self.assertEqual(train(args)["steps"], 2)
            info = json.loads((args.out / "training.json").read_text())
            self.assertEqual(info["options"]["micro_batch_tokens"], 4096)
            self.assertEqual([r["micro_batches"] for r in info["history"]], [1, 1])

    def test_plain_gpt2_fused_attention_train_continue_and_export(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel

        from codeforge.export import export_adapter
        from codeforge.generation import load_generator
        from codeforge.prompts import plain_prefix, prompt
        from codeforge.training.engine import encode

        root = self.root / "base"
        root.mkdir()
        self.tok.chat_template = None
        self.tok.bos_token = self.tok.eos_token
        self.tok.save_pretrained(root)
        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=len(self.tok),
                n_layer=1,
                n_head=2,
                n_embd=16,
                n_positions=512,
                eos_token_id=self.tok.eos_token_id,
                bos_token_id=self.tok.bos_token_id,
            )
        )
        model.save_pretrained(root, safe_serialization=True)
        with self.assertRaisesRegex(ValueError, "profile plain"):
            train(arguments(root, "sft", [FIRST]))
        args = arguments(root, "sft", [FIRST, FIRST], "--profile", "plain")
        self.assertEqual(train(args)["steps"], 1)
        tokens = encode(self.tok, FIRST, args)
        self.assertEqual(tokens["prefix"], plain_prefix(self.tok, prompt(FIRST)))
        self.assertEqual(tokens["prefix"][0], self.tok.bos_token_id)
        self.assertEqual(tokens["prefix"].count(self.tok.bos_token_id), 1)
        opts = json.loads((args.out / "training.json").read_text())["options"]
        self.assertEqual(opts["target_modules"], ["c_attn"])
        exported = root / "portable"
        stats = export_adapter(args.out, "test/tiny", exported)
        self.assertEqual(stats["tensors"], 2)
        cfg = json.loads((exported / "adapter_config.json").read_text())
        self.assertTrue(cfg["fan_in_fan_out"])
        self.assertEqual(cfg["target_modules"], ["c_attn"])
        dpo = arguments(
            root,
            "dpo",
            [PAIR],
            "--adapter",
            str(exported),
            "--profile",
            "plain",
        )
        with patch(
            "peft.utils.save_and_load.check_file_exists_on_hf_hub",
            side_effect=AssertionError("unexpected Hub query"),
            create=True,
        ):
            self.assertEqual(train(dpo)["steps"], 1)
        generator = load_generator(
            argparse.Namespace(
                model=root,
                adapter=dpo.out,
                device="cpu",
                temperature=0.0,
                max_new_tokens=2,
                profile="plain",
            )
        )
        seen = []
        original = GPT2LMHeadModel.generate

        def capture(model, *args, **kwargs):
            seen.append(kwargs["input_ids"].tolist()[0])
            return original(model, *args, **kwargs)

        with torch.no_grad(), patch.object(GPT2LMHeadModel, "generate", capture):
            self.assertIsInstance(generator(prompt(FIRST), 17), str)
        self.assertEqual(seen, [tokens["prefix"]])

    def test_preference_gradients_for_unequal_completions(self):
        import math

        import torch

        from codeforge.training import engine

        for good, bad, reference in [
            ([-0.2, -0.8], [-0.1, -0.45, -0.45], 0.0),
            ([-0.5, -2.9, -0.7, -0.04], [-1.45], -0.32),
            ([-2.7], [-0.1, -0.05, -0.8], 4.2),
        ]:
            for kind in ("dpo", "rpo", "simpo"):
                with self.subTest(kind=kind, chosen=len(good), rejected=len(bad)):
                    sim = kind == "simpo"
                    beta, gamma, alpha = (2.0 if sim else 0.1), 1.0, 0.2
                    a, b = (len(good), len(bad)) if sim else (1, 1)
                    z = gamma if sim else beta * reference
                    z -= beta * (sum(good) / a - sum(bad) / b)
                    grad = beta / (1 + math.exp(-z))
                    expected = math.log1p(math.exp(z))
                    pos = -grad / a
                    if kind == "rpo":
                        expected -= alpha * sum(good) / len(good)
                        pos -= alpha / len(good)
                    row = dict(prefix=[1], target=[2], rejected=[3])
                    if not sim:
                        row["reference"] = reference
                    args = argparse.Namespace(
                        preference_loss=kind, beta=beta, rpo_alpha=alpha, simpo_gamma=gamma
                    )
                    x, y = [
                        torch.tensor(v, dtype=torch.float64, requires_grad=True)
                        for v in (good, bad)
                    ]
                    with patch.object(engine, "log_probs", side_effect=[x, y]):
                        loss = engine.preference_loss(None, row, args)
                    loss.backward()
                    self.assertAlmostEqual(loss.item(), expected, places=12)
                    for g in x.grad.tolist():
                        self.assertAlmostEqual(g, pos, places=12)
                    for g in y.grad.tolist():
                        self.assertAlmostEqual(g, grad / b, places=12)

    def test_dpop_gradient_only_penalizes_decreased_chosen_likelihood(self):
        import math

        import torch

        from codeforge.training import engine

        # Sequences have different lengths. Include a tie and a zero coefficient.
        for parent_good, penalty in ((-1.5, 5), (-1.0, 5), (-0.75, 5), (-0.75, 0)):
            with self.subTest(parent_good=parent_good, penalty=penalty):
                beta = 0.3
                parent_bad = -2.65
                good = torch.tensor([-0.25, -0.75], dtype=torch.float64, requires_grad=True)
                bad = torch.tensor([-0.5, -1.0, -0.5], dtype=torch.float64, requires_grad=True)
                row = dict(reference=parent_good - parent_bad, reference_chosen=parent_good)
                args = argparse.Namespace(preference_loss="dpop", beta=beta, dpop_lambda=penalty)
                loss = engine._pair_scores(good, bad, row, args)
                loss.backward()
                change = -1.0 - parent_good
                gap = change - (-2.0 - parent_bad) + penalty * min(change, 0.0)
                expected = math.log1p(math.exp(-beta * gap))
                slope = beta / (1 + math.exp(beta * gap))
                self.assertAlmostEqual(loss.item(), expected, places=12)
                for x in good.grad.tolist():
                    self.assertAlmostEqual(x, -slope * (1 + penalty * (change < 0)), places=12)
                for x in bad.grad.tolist():
                    self.assertAlmostEqual(x, slope, places=12)

    def test_independent_replay_matches_explicit_gradients_for_pair_and_joint(self):
        import torch
        from torch.nn import functional as F

        from codeforge.io import dump
        from codeforge.training import _read_training, defaults, engine

        src = self.root / "replay.jsonl"
        labels = [
            dict(FIRST, id="b", problem="Print five.", target="print(5)"),
            dict(REPAIR, target="print(1 + 1)"),
        ]
        dump(src, labels, lines=True)
        for reduction in (None, "mean", "joint"):
            pairs = [PAIR, dict(PAIR, target="print(2+0)")]
            flags = [
                "--preference-loss",
                "rpo",
                "--rpo-replay",
                str(src),
                "--micro-batch-tokens",
                "4096",
                "--rpo-alpha",
                "0.35",
            ]
            if reduction:
                flags += ["--paired-negatives", reduction]
                pairs = [dict(row, rejected_alt="print(0)") for row in pairs]
            args = arguments(self.root, "dpo", pairs, *flags)
            defaults(args)
            tok, model = engine.load(args)
            records, _ = _read_training(args)
            rows = [engine.encode(tok, row, args) for row in records]
            self.assertNotEqual(rows[0]["anchor_prefix"], rows[0]["prefix"])
            self.assertNotEqual(rows[0]["anchor_target"], rows[0]["target"])
            with torch.no_grad():
                engine._references(model, rows, 4096)
            for row in rows:
                row["reference"] += 1.25
                if reduction:
                    row["reference_alt"] -= 2.0
            gradients = []
            losses = []
            for style in ("explicit", "batched", "serial"):
                model.zero_grad(set_to_none=True)
                if style == "explicit":
                    parts = []
                    for row in rows:
                        pos = engine.log_probs(model, row["prefix"], row["target"]).sum()
                        neg = engine.log_probs(model, row["prefix"], row["rejected"]).sum()
                        a = -args.beta * (pos - neg - row["reference"])
                        pair = F.softplus(a)
                        if reduction:
                            other = engine.log_probs(
                                model, row["prefix"], row["rejected_alt"]
                            ).sum()
                            b = -args.beta * (pos - other - row["reference_alt"])
                            pair = (
                                (pair + F.softplus(b)) / 2
                                if reduction == "mean"
                                else torch.log1p((a.exp() + b.exp()) / 2)
                            )
                        replay = engine.log_probs(
                            model, row["anchor_prefix"], row["anchor_target"]
                        ).mean()
                        parts.append(pair - args.rpo_alpha * replay)
                    terms = [sum(parts)]
                elif style == "batched":
                    terms = engine.loss_terms(model, rows, args, {})
                else:
                    terms = [engine.preference_loss(model, r, args) for r in rows]
                total = 0
                for part in terms:
                    total += part.item() / 2
                    (part / 2).backward()
                gradients.append(
                    torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])
                )
                losses.append(total)
            for i in (1, 2):
                self.assertAlmostEqual(losses[0], losses[i], delta=2e-5)
                torch.testing.assert_close(gradients[0], gradients[i], rtol=1e-4, atol=2e-5)

    def test_replay_token_budget_and_fit_agree(self):
        from codeforge.io import dump

        src = self.root / "aux.jsonl"
        labels = [
            dict(FIRST, id="b", problem="Print five.", target="print(1 + 4)"),
            dict(REPAIR, target="print(1+1)"),
        ]
        dump(src, labels, lines=True)

        def options(*more):
            return arguments(
                self.root,
                "dpo",
                [PAIR, PAIR],
                "--preference-loss",
                "rpo",
                "--rpo-replay",
                str(src),
                "--micro-batch-tokens",
                "4096",
                *more,
            )

        announced = train(options("--dry-run"))
        train(options())
        result = json.loads((self.root / "dpo" / "training.json").read_text())
        for field in ("encoded_rows_sha256", "normalized_rows_sha256"):
            self.assertEqual(announced[field], result[field])
        for field, value in announced["replay_supervision"].items():
            self.assertEqual(result["replay_supervision"][field], value)
        self.assertEqual(result["replay_supervision"]["kinds"], {"first": 1, "repair": 1})
        self.assertEqual(result["history"][0]["extra_forwards"], 1)
        self.assertNotIn(str(src), json.dumps(result))
        self.assertNotIn("Print five", json.dumps(result))
        self.assertNotIn("problem_supervision", result)
        self.assertEqual(
            announced["tokens_per_epoch"]["extra_target"]["total"],
            result["replay_supervision"]["extra_answer_tokens"],
        )

    def test_problem_anchor_changes_only_chosen_nll_context(self):
        import torch

        from codeforge.training import batching, engine

        pair = dict(REPAIR, target="print(2)", rejected="print(3)")
        other = dict(pair, target="print(1 + 1)", code="print(4)", rejected="print(4)")
        args = arguments(
            self.root,
            "dpo",
            [pair, other, PAIR],
            "--preference-loss",
            "rpo",
            "--rpo-anchor",
            "problem",
            "--micro-batch-tokens",
            "4096",
        )
        tok, model = engine.load(args)
        rows = [engine.encode(tok, row, args) for row in (pair, other, PAIR)]
        self.assertEqual(rows[0]["anchor_prefix"], rows[2]["prefix"])
        self.assertEqual(rows[1]["anchor_prefix"], rows[2]["prefix"])
        self.assertNotEqual(rows[0]["prefix"], rows[2]["prefix"])
        self.assertNotIn("anchor_prefix", rows[2])
        with torch.no_grad():
            engine._references(model, rows, 4096)
        for r in rows:
            r["reference"] += 0.4
        losses, gradients = [], []
        for style in ("explicit", "serial", "grouped"):
            model.zero_grad(set_to_none=True)
            loss = 0.0
            if style == "explicit":
                for r in rows:
                    primary = engine.dpo_loss(model, r, args.beta)
                    supervised = -engine.log_probs(model, rows[2]["prefix"], r["target"]).mean()
                    term = (primary + args.rpo_alpha * supervised) / len(rows)
                    term.backward()
                    loss += term.item()
            elif style == "serial":
                for r in rows:
                    term = engine.preference_loss(model, r, args) / len(rows)
                    term.backward()
                    loss += term.item()
            else:
                for group in batching.groups(rows, 4096):
                    for term in engine.loss_terms(model, group, args, {}):
                        (term / len(rows)).backward()
                        loss += term.item() / len(rows)
            losses.append(loss)
            gradients.append(
                torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])
            )
        for i in (1, 2):
            self.assertAlmostEqual(losses[i], losses[0], delta=3e-6)
            torch.testing.assert_close(gradients[i], gradients[0], atol=2e-6, rtol=1e-4)

        self.assertEqual(train(args)["steps"], 2)
        log = json.loads((args.out / "training.json").read_text())
        self.assertEqual(log["problem_supervision"]["rows"], 2)
        self.assertEqual(
            log["problem_supervision"]["extra_prefix_tokens"], 2 * len(rows[2]["prefix"])
        )
        self.assertEqual(log["options"]["rpo_anchor"], "problem")
        self.assertEqual(len(log["chosen_prompt_sha256"]), 64)
        self.assertGreaterEqual(sum(x.get("extra_forwards", 0) for x in log["history"]), 1)

    def test_repair_preference_changes_only_prefix_tokens(self):
        logs = []
        for kind in ("first", "repair"):
            data = PAIR if kind == "first" else dict(PAIR, **REPAIR)
            args = arguments(self.root, "dpo", [data], "--out", str(self.root / kind))
            train(args)
            info = json.loads((args.out / "training.json").read_text())
            self.assertEqual(info["kinds"], {kind: 1})
            logs.append(info)
        self.assertNotEqual(logs[0]["pair_tokens_sha256"], logs[1]["pair_tokens_sha256"])
        self.assertEqual(logs[0]["response_pairs_sha256"], logs[1]["response_pairs_sha256"])
        for field in ("target", "rejected"):
            self.assertEqual(
                logs[0]["preference_tokens"][field], logs[1]["preference_tokens"][field]
            )

    def test_four_objectives_share_parent_and_pairs(self):
        from codeforge.training import engine

        start = arguments(self.root, "sft", [FIRST])
        train(start)
        parent = json.loads((start.out / "training.json").read_text())
        tokens = set()
        for loss in ("dpo", "rpo", "simpo", "dpop"):
            with self.subTest(loss=loss):
                args = arguments(
                    self.root,
                    "dpo",
                    [PAIR, dict(PAIR, rejected="print(9 + 1)")],
                    "--adapter",
                    str(start.out),
                    "--out",
                    str(self.root / loss),
                    "--preference-loss",
                    loss,
                )
                with patch.object(engine, "log_probs", wraps=engine.log_probs) as logps:
                    self.assertEqual(train(args)["steps"], 1)
                self.assertEqual(logps.call_count, 4 if loss == "simpo" else 8)
                record = json.loads((args.out / "training.json").read_text())
                tokens.add(record["pair_tokens_sha256"])
                self.assertEqual(record["parent_adapter_sha256"], parent["adapter_sha256"])
                self.assertEqual(record["options"]["preference_loss"], loss)
                self.assertEqual(record["options"]["beta"], 2 if loss == "simpo" else 0.1)
                self.assertEqual(record["options"].get("rpo_alpha"), 0.2 if loss == "rpo" else None)
                self.assertEqual(
                    record["options"].get("dpop_lambda"), 5.0 if loss == "dpop" else None
                )
                self.assertEqual(
                    record["options"].get("simpo_gamma"), 1 if loss == "simpo" else None
                )
        self.assertEqual(len(tokens), 1)

    def test_cpu_sft_then_dpo(self):
        import torch
        from safetensors.torch import load_file

        args = arguments(self.root, "sft", [FIRST, dict(REPAIR, target="print(2)"), FIRST])
        self.assertEqual(train(args)["steps"], 2)
        record = json.loads((args.out / "training.json").read_text())
        self.assertEqual(record["kinds"], {"first": 2, "repair": 1})
        self.assertEqual(record["options"]["rank"], 2)
        self.assertIsNone(record["parent_adapter_sha256"])
        self.assertNotIn(str(self.root), json.dumps(record))
        self.assertNotIn("print(3)", json.dumps(record))
        sft = load_file(str(args.out / "adapter_model.safetensors"))
        self.assertTrue(any(t.any() for name, t in sft.items() if "lora_B" in name))
        args = arguments(self.root, "dpo", [PAIR], "--adapter", str(args.out))
        self.assertEqual(train(args)["steps"], 1)
        new = json.loads((args.out / "training.json").read_text())
        self.assertEqual(new["parent_adapter_sha256"], record["adapter_sha256"])
        self.assertNotEqual(new["adapter_sha256"], record["adapter_sha256"])
        dpo = load_file(str(args.out / "adapter_model.safetensors"))
        self.assertTrue(any(not torch.equal(sft[name], dpo[name]) for name in sft))

    @unittest.skipUnless(
        os.getenv("CODEFORGE_DISTRIBUTED_TESTS") == "1", "opt in to two local Gloo workers"
    )
    def test_two_replicas_keep_the_optimizer_denominator_and_short_tail(self):
        import torch
        from safetensors.torch import load_file

        for objective in (
            "sft",
            "retention",
            "rpo",
            "dpop",
            "guarded",
            "matched",
            "paired",
            "replay",
        ):
            guarded = objective in ("guarded", "matched")
            method = "sft" if objective in ("sft", "retention") else "dpo"
            rows = [
                FIRST,
                dict(REPAIR, target="print(1+1)"),
                dict(FIRST, target="print(2 + 0)"),
                FIRST,
                dict(REPAIR, target="print(2)"),
            ]
            flags = [
                "--batch",
                "4",
                "--lr",
                "0.0001",
                "--epochs",
                "2",
            ]
            if objective == "matched":
                flags[-1] = "1"
                flags += ["--reference-batching", "optimizer"]
            if objective == "retention":
                flags += ["--sft-loss", "dft", "--first-kl", "0.5", "--first-kl-tokens", "4"]
            # Match unpadded calls at the DPOP hinge. The other cases also test grouping.
            if objective != "dpop":
                flags += ["--micro-batch-tokens", "4096"]
            if method == "dpo":
                loss = "rpo" if guarded or objective in ("paired", "replay") else objective
                if objective == "replay":
                    path = self.root / "distributed-replay.jsonl"
                    path.write_text(
                        "".join(
                            json.dumps(dict(FIRST, id=str(i), target=f"print({i})")) + "\n"
                            for i in range(len(rows))
                        )
                    )
                    flags += ["--rpo-replay", str(path)]
                if objective == "paired":
                    rows = [dict(r, rejected_alt="print(0)") for r in rows]
                    flags += ["--paired-negatives", "joint"]
                flags += ["--preference-loss", loss, "--deterministic"]
                if guarded:
                    flags += ["--rpo-token-guard", "edits"]
                if objective == "rpo":
                    flags += ["--rpo-anchor", "problem"]
                rows = [dict(r, rejected="print(3)") for r in rows]
            results = []
            for devices in (1, 2):
                opts = arguments(self.root, method, rows, *flags, "--devices", str(devices))
                opts.out = self.root / f"{objective}-{devices}"
                record = train(opts)
                self.assertEqual(record["steps"], 2 if objective == "matched" else 4)
                self.assertEqual(record["out"], str(opts.out))
                info = json.loads((opts.out / "training.json").read_text(encoding="utf8"))
                weights = load_file(str(opts.out / "adapter_model.safetensors"))
                self.assertEqual(info["options"].get("devices", 1), devices)
                self.assertEqual(info["options"].get("deterministic", False), method == "dpo")
                if devices == 2:
                    self.assertEqual(info["options"]["backend"], "gloo")
                results.append((info, weights))
            (before, a), (after, b) = results
            self.assertEqual(before["normalized_rows_sha256"], after["normalized_rows_sha256"])
            self.assertEqual(before.get("pair_tokens_sha256"), after.get("pair_tokens_sha256"))
            if guarded:
                self.assertEqual(before["token_guard"], after["token_guard"])
            for x, y in zip(before["history"], after["history"]):
                if objective == "retention":
                    self.assertEqual(x["kl_positions"], y["kl_positions"])
                    self.assertEqual(x["kl_rows"], y["kl_rows"])
                    self.assertAlmostEqual(x["kl_sum"], y["kl_sum"], delta=5e-5)
                self.assertAlmostEqual(x["loss"], y["loss"], delta=5e-5)
            self.assertEqual(set(a), set(b))
            for key in a:
                torch.testing.assert_close(a[key], b[key], atol=2e-5, rtol=1e-4)
            self.assertFalse(list(self.root.glob(".cf-workers-*")))

    def test_first_answer_replay_with_repair_rows_in_coder_sft(self):
        from codeforge import coder

        args = arguments(
            self.root,
            "sft",
            [FIRST, dict(REPAIR, target="print(2)")],
            "--profile",
            "coder-3b",
            "--rank",
            "16",
        )
        with patch.object(coder, "check_model"):
            self.assertEqual(train(args)["steps"], 1)
        info = json.loads((args.out / "training.json").read_text(encoding="utf8"))
        self.assertEqual(info["kinds"], {"first": 1, "repair": 1})
        self.assertGreater(info["supervised_tokens"], 0)

    def test_coder_profile_cpu_chain(self):
        from codeforge import coder
        from codeforge.training import engine

        flags = ["--profile", "coder-3b", "--rank", "16", "--batch", "1"]
        sft = arguments(self.root, "sft", [dict(REPAIR, target="print(2)")], *flags)
        with self.assertRaisesRegex(ValueError, "Qwen2.5-Coder"):
            train(sft)
        # Exercise the whole training loop on a tiny synthetic Qwen2. Its vocabulary and
        # layer count differ from the production model and the two verdicts are scripted.
        with patch.object(coder, "check_model"), patch.object(coder, "END_IDS", (1, 0)):
            self.assertEqual(train(sft)["steps"], 1)
            task = dict(
                BASE, public=[{"input": "", "output": "2"}], hidden=[{"input": "9", "output": "2"}]
            )
            taskfile = self.root / "tasks.jsonl"
            dump_text = json.dumps(task) + "\n"
            taskfile.write_text(dump_text, encoding="utf8")
            grpo = arguments(
                self.root,
                "grpo",
                [REPAIR],
                *flags,
                "--adapter",
                str(sft.out),
                "--tasks",
                str(taskfile),
                "--samples",
                "2",
                "--max-new-tokens",
                "64",
            )
            samples = [self.tok.encode(f"print({n})\n```") for n in (2, 3)]
            with (
                patch.object(engine, "sample", return_value=samples),
                patch("codeforge.judge.DockerJudge") as client,
            ):
                client.return_value.return_value = {"status": "wrong_answer"}
                client.return_value.side_effect = [{"status": "pass"}, {"status": "wrong_answer"}]
                self.assertEqual(train(grpo)["steps"], 2)
            dpo = arguments(self.root, "dpo", [PAIR], *flags, "--adapter", str(grpo.out))
            self.assertEqual(train(dpo)["steps"], 1)
            manifests = [
                json.loads((args.out / "training.json").read_text()) for args in (sft, grpo, dpo)
            ]
            for i in (1, 2):
                self.assertEqual(
                    manifests[i]["parent_adapter_sha256"], manifests[i - 1]["adapter_sha256"]
                )
            self.assertEqual(manifests[2]["options"]["seed"], 43)
            self.assertEqual(manifests[0]["options"]["betas"], [0.9, 0.95])
            self.assertEqual(manifests[0]["options"]["weight_decay"], 0.01)
            self.assertEqual(manifests[0]["options"]["schedule"], "warmup_cosine")
            self.assertAlmostEqual(engine.lr_factor(18, 256), 1.0)
            self.assertAlmostEqual(engine.lr_factor(256, 256), 0.15)

    def test_fence_stop_masks_rows_and_handles_padded_vocabulary(self):
        import torch

        from codeforge import coder

        stop = coder.fence_stop(self.tok, 1, 2, "cpu")
        tick = self.tok.encode("`")[0]
        tokens = torch.tensor([[3, tick], [2, len(self.tok) + 9]])
        self.assertFalse(stop(tokens).any())
        tokens = torch.cat((tokens, torch.tensor([[tick], [151645]])), dim=1)
        self.assertEqual(stop(tokens).tolist(), [False, True])
        tokens = torch.cat((tokens, torch.tensor([[tick], [151643]])), dim=1)
        self.assertTrue(stop(tokens).all())
        self.assertEqual(stop.done.tolist(), [3, 2])
        self.assertIs(stop.table, coder.fence_stop(self.tok, 1, 1, "cpu").table)

    def test_cpu_grpo_update_and_empty_group(self):
        from safetensors.torch import load_file

        from codeforge.training import engine

        task = dict(
            BASE, public=[{"input": "", "output": "2"}], hidden=[{"input": "9", "output": "2"}]
        )
        tasks = self.root / "tasks.jsonl"
        tasks.write_text(json.dumps(task) + "\n", encoding="utf8")
        args = arguments(
            self.root,
            "grpo",
            [REPAIR],
            "--tasks",
            str(tasks),
            "--samples",
            "2",
            "--max-new-tokens",
            "64",
        )
        good, bad = [self.tok.encode(f"```python\nprint({n})\n```") + [1] for n in (2, 3)]
        with (
            patch.object(engine, "sample", return_value=[good, bad]),
            patch("codeforge.judge.DockerJudge") as mock,
        ):
            mock.return_value.return_value = {"status": "wrong_answer"}
            with self.assertRaisesRegex(ValueError, "mixed-reward"):
                train(args)
            self.assertFalse(args.out.exists())
            mock.return_value.side_effect = [{"status": "pass"}, {"status": "wrong_answer"}]
            result = train(args)
            self.assertEqual(result["steps"], 2)
            self.assertEqual(result["rollouts"], 2)
            self.assertEqual(result["passes"], 1)
            self.assertEqual(result["mixed_groups"], 1)
            self.assertEqual(result["groups"], 1)
            state = load_file(str(args.out / "adapter_model.safetensors"))
            self.assertTrue(any(t.any() for name, t in state.items() if "lora_B" in name))

    def test_grpo_separate_judge_matches_local_update(self):
        from codeforge import rewards
        from codeforge.io import case_digest, dump
        from codeforge.training import engine

        task = dict(
            BASE, public=[{"input": "", "output": "2"}], hidden=[{"input": "9", "output": "2"}]
        )
        rows = [
            dict(REPAIR, cases_sha256=case_digest(task)),
            dict(BASE, kind="first", cases_sha256=case_digest(task)),
        ]
        tasks = self.root / "private.jsonl"
        dump(tasks, [task], lines=True)
        opts = ("--samples", "2", "--max-new-tokens", "64")
        good, bad = [self.tok.encode(f"```python\nprint({n})\n```") + [1] for n in (2, 3)]
        verdicts = [{"status": s} for s in ("pass", "wrong_answer", "wrong_answer", "wrong_answer")]
        image = "sha256:" + "4" * 64
        args = arguments(self.root, "grpo", rows, "--tasks", str(tasks), *opts)
        with (
            patch.object(engine, "sample", side_effect=[[good, bad], [bad, bad]]),
            patch("codeforge.judge.DockerJudge") as local,
        ):
            local.return_value.image = image
            local.return_value.side_effect = verdicts
            train(args)
        direct = json.loads((args.out / "training.json").read_text())
        publish = rewards._publish

        def exchange(path, data):
            publish(path, data)
            if "groups" in data:
                judge = argparse.Namespace(
                    tasks=tasks,
                    image=args.image,
                    timeout=args.timeout,
                    workers=1,
                    request=path,
                    out=path.with_name("000001.reply.json"),
                )
                rewards.score(judge)

        args = arguments(self.root, "grpo", rows, "--reward-dir", str(self.root / "queue"), *opts)
        args.out = self.root / "split"
        with (
            patch.object(engine, "sample", side_effect=[[good, bad], [bad, bad]]),
            patch.object(rewards, "_publish", side_effect=exchange),
            patch.object(rewards, "DockerJudge") as remote,
            patch("codeforge.judge.DockerJudge") as local,
        ):
            remote.return_value.image = image
            remote.return_value.side_effect = verdicts
            train(args)
            local.assert_not_called()
        staged = json.loads((args.out / "training.json").read_text())
        self.assertEqual(staged.pop("reward_exchange")["batches"], 1)
        self.assertEqual(direct, staged)

    def test_real_sampling_and_truncation(self):
        from codeforge.training import engine

        args = arguments(self.root, "grpo", [REPAIR], "--max-new-tokens", "3", "--samples", "2")
        tok, model = engine.load(args)
        responses = engine.sample(model, tok, [2, 3, 4], args)
        self.assertEqual(len(responses), 2)
        self.assertTrue(all(0 < len(r) <= 3 for r in responses))
        self.assertEqual(engine.reward(tok, None, {}, [2, 3]), 0)
