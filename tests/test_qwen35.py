"""Offline checks for direct code generation with dense Qwen3.5 text weights."""

import json
import tempfile
import unittest
from argparse import Namespace
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

from codeforge import coder

try:
    MODERN = metadata.version("transformers").startswith("5.")
except metadata.PackageNotFoundError:
    MODERN = False


class DirectPrefix(unittest.TestCase):
    def test_fails_closed_if_template_keeps_thinking_enabled(self):
        class Chat:
            def apply_chat_template(self, chat, **kw):
                self.kw = kw
                return "<|im_start|>assistant\n<think>\n"

        tok = Chat()
        with self.assertRaisesRegex(ValueError, "empty thinking"):
            coder.fenced_prefix(tok, "Hi", direct=True)
        self.assertIs(tok.kw["enable_thinking"], False)
        self.assertIs(tok.kw["add_generation_prompt"], True)
        with self.assertRaisesRegex(ValueError, "dense"):
            coder.check_direct_config(SimpleNamespace(model_type="qwen2"))
        text = SimpleNamespace(model_type="qwen3_5_text")
        self.assertIs(coder.check_direct_config(text), text)
        self.assertIs(
            coder.check_direct_config(SimpleNamespace(model_type="qwen3_5", text_config=text)), text
        )


@unittest.skipUnless(MODERN, "Use the train-qwen35 extra in a dedicated environment")
class DenseTextTest(unittest.TestCase):
    def setUp(self):
        import torch
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        keep = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, keep)
        torch.manual_seed(112)
        vocab = ["<pad>", "<eos>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
        raw = Tokenizer(models.BPE({k: i for i, k in enumerate(vocab)}, []))
        raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        raw.decoder = decoders.ByteLevel()
        self.tok = PreTrainedTokenizerFast(
            tokenizer_object=raw,
            eos_token="<eos>",
            pad_token="<pad>",
            chat_template=(
                "{{messages[0]['content']}}\n<|im_start|>assistant\n<think>\n"
                "{% if enable_thinking is false %}{{'\\n</think>\\n\\n'}}{% endif %}"
            ),
        )
        self.tok.save_pretrained(self.root)
        config = Qwen3_5TextConfig(
            vocab_size=len(vocab),
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            layer_types=["linear_attention", "full_attention"],
            max_position_embeddings=2048,
            rope_parameters={
                "rope_type": "default",
                "mrope_section": [2, 1, 1],
                "partial_rotary_factor": 0.5,
                "rope_theta": 10000000,
            },
            pad_token_id=0,
            eos_token_id=1,
            bos_token_id=1,
            tie_word_embeddings=True,
        )
        Qwen3_5ForCausalLM(config).save_pretrained(self.root)

    def test_direct_sft_preference_and_reload(self):
        from test_training import FIRST, REPAIR, arguments

        from codeforge.export import export_adapter
        from codeforge.generation import load_generator
        from codeforge.prompts import prompt
        from codeforge.training import engine, train

        rows = [FIRST, dict(REPAIR, target="print(2 + 0)")]
        flags = ["--profile", "qwen35-direct", "--micro-batch-tokens", "2048"]
        preview = train(arguments(self.root, "sft", rows, *flags, "--dry-run"))
        self.assertEqual(preview["max_length"], 2048)
        sft = arguments(self.root, "sft", rows, *flags)
        self.assertEqual(train(sft)["steps"], 1)
        before = json.loads((sft.out / "training.json").read_text())
        self.assertEqual(before["encoded_rows_sha256"], preview["encoded_rows_sha256"])
        pairs = [dict(row, rejected="print(3)") for row in rows]
        dpo = arguments(
            self.root, "dpo", pairs, *flags, "--adapter", str(sft.out), "--preference-loss", "rpo"
        )
        self.assertEqual(train(dpo)["steps"], 1)
        after = json.loads((dpo.out / "training.json").read_text())
        self.assertEqual(before["adapter_sha256"], after["parent_adapter_sha256"])
        self.assertNotEqual(before["adapter_sha256"], after["adapter_sha256"])
        options = Namespace(
            model=self.root,
            adapter=dpo.out,
            device="cpu",
            profile="qwen35-direct",
            temperature=0,
            max_new_tokens=3,
        )
        net = load_generator(options)
        requests = []
        for pair in pairs:
            encoded = engine.encode(self.tok, pair, dpo)
            self.assertEqual(encoded["prefix"], net.encode(prompt(pair)))
            ending = "<think>\n\n</think>\n\n" + coder.OPENING
            self.assertTrue(self.tok.decode(encoded["prefix"]).endswith(ending))
            self.assertEqual(
                engine._program(self.tok, encoded["target"], dpo.profile), pair["target"]
            )
            requests.append(encoded["prefix"])
        expected = net.batch(requests, 55)
        self.assertEqual(len(expected), 2)
        stats = []
        self.assertEqual(net.batch(requests, 55, diagnostics=stats), expected)
        self.assertEqual(len(stats), 2)
        self.assertTrue(all(0 < n <= 3 and stop in ("fence", "eos", "limit") for n, stop in stats))
        portable = self.root / "portable"
        exported = export_adapter(dpo.out, "local/tiny-qwen35", portable)
        self.assertEqual(exported["sha256"]["adapter_model.safetensors"], after["adapter_sha256"])
        options.adapter = portable
        self.assertEqual(load_generator(options).batch(requests, 55), expected)

    def test_dft_with_first_answer_kl_tracks_only_first_rows(self):
        from test_training import FIRST, REPAIR, arguments

        from codeforge.training import train

        rows = [FIRST, dict(REPAIR, target="print(1+1)"), dict(FIRST, target="print(4-2)")]
        flags = [
            "--profile",
            "qwen35-direct",
            "--micro-batch-tokens",
            "2100",
            "--sft-loss",
            "dft",
            "--first-kl",
            "0.5",
            "--first-kl-tokens",
            "8",
        ]
        plan = train(arguments(self.root, "sft", rows, *flags, "--dry-run"))
        self.assertEqual(plan["first_kl"]["positions_per_epoch"], 16)
        self.assertEqual(plan["first_kl"]["mode"], "prefix")
        run = arguments(self.root, "sft", rows, *flags)
        self.assertEqual(train(run)["steps"], 2)
        info = json.loads((run.out / "training.json").read_text())
        self.assertEqual(info["encoded_rows_sha256"], plan["encoded_rows_sha256"])
        self.assertEqual(info["first_kl"]["rows_per_epoch"], 2)
        self.assertEqual(info["first_kl"]["positions_per_epoch"], 16)
        self.assertEqual(info["options"]["first_kl"], 0.5)
        self.assertEqual(sum(v["kl_rows"] for v in info["history"]), 2)
        self.assertAlmostEqual(info["history"][0]["kl_sum"], 0.0, delta=1e-5)

    def test_rollouts_ignore_saved_sampling_defaults(self):
        from test_training import FIRST, arguments
        from transformers import GenerationConfig

        from codeforge.training import engine

        # Simulate a checkpoint that would silently force a different output type and count.
        GenerationConfig(
            do_sample=True, return_dict_in_generate=True, num_return_sequences=4, top_k=1
        ).save_pretrained(self.root)
        args = arguments(self.root, "sft", [FIRST], "--profile", "qwen35-direct")
        tok, model = engine.load(args)
        args.samples = 2
        args.temperature = 0.7
        args.max_new_tokens = 4
        answers = engine.sample(model, tok, engine.encode(tok, FIRST, args)["prefix"], args)
        self.assertEqual(len(answers), 2)
        self.assertTrue(all(isinstance(v, list) and 0 < len(v) <= 4 for v in answers))

    def test_default_chat_still_returns_plain_token_lists(self):
        from test_training import FIRST, arguments

        from codeforge.generation import load_generator
        from codeforge.prompts import prompt
        from codeforge.training import defaults, engine

        args = arguments(self.root, "sft", [FIRST])
        defaults(args)
        args.adapter = None
        net = load_generator(args)
        tokens = engine.encode(self.tok, FIRST, args)["prefix"]
        self.assertIsInstance(tokens, list)
        self.assertEqual(tokens, net.encode(prompt(FIRST)))
