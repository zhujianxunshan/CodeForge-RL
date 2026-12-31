"""Training fixtures use a tiny local model and never run generated programs."""

import argparse
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from codeforge.training import add_arguments, train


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

    def test_real_sampling_and_truncation(self):
        from codeforge.training import engine

        args = arguments(self.root, "grpo", [REPAIR], "--max-new-tokens", "3", "--samples", "2")
        tok, model = engine.load(args)
        responses = engine.sample(model, tok, [2, 3, 4], args)
        self.assertEqual(len(responses), 2)
        self.assertTrue(all(0 < len(r) <= 3 for r in responses))
        self.assertEqual(engine.reward(tok, None, {}, [2, 3]), 0)
