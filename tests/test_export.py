"""Portable adapters exclude local paths and retain the original adapter bytes."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from codeforge.export import CONFIG, WEIGHTS, export_adapter, inspect_weights, portable_config
from codeforge.generation import load_generator
from codeforge.io import dump
from codeforge.protocol import file_hash

CFG = dict(
    r=2,
    lora_alpha=4,
    lora_dropout=0.0,
    task_type="CAUSAL_LM",
    peft_type="LORA",
    target_modules=["v_proj", "q_proj"],
    bias="none",
    base_model_name_or_path="/private/work/base",
    revision="local",
)


class PortableConfig(unittest.TestCase):
    def test_switch_rejects_base_modifying_adapters_before_loading(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / WEIGHTS).write_bytes(b"fake")
            dump(root / CONFIG, dict(CFG, bias="all"))
            args = SimpleNamespace(model=root, adapter=None, retry_adapter=root)
            with self.assertRaisesRegex(ValueError, "standard CodeForge"):
                load_generator(args)

    def test_peft_019_allows_only_inactive_config_objects(self):
        plain = portable_config(CFG, "demo/model")
        new = dict(CFG, peft_version="0.19.1", lora_ga_config=None, use_bdlora=None)
        self.assertEqual(portable_config(new, "demo/model"), plain)
        for key in ("use_bdlora", "lora_ga_config"):
            for option in ({}, {"rank": 8}, True, []):
                with self.subTest(key=key, option=option), self.assertRaisesRegex(ValueError, key):
                    portable_config(dict(new, **{key: option}), "demo/model")

    def test_config_keeps_only_inference_fields(self):
        cfg = portable_config(CFG, "demo/Model-2.5")
        self.assertEqual(cfg["base_model_name_or_path"], "demo/Model-2.5")
        self.assertEqual(cfg["target_modules"], ["q_proj", "v_proj"])
        self.assertNotIn("revision", cfg)
        self.assertNotIn("private", json.dumps(cfg))
        for name in ("", "/machine/base", "org/../base", "x", "x/a\n", "https://local.example"):
            with self.assertRaisesRegex(ValueError, "identifier"):
                portable_config(CFG, name)
        for change in (
            {"r": True},
            {"use_dora": True},
            {"modules_to_save": ["other"]},
            {"target_modules": ["q_proj"]},
            {"unknown": "flag"},
            {"alpha_pattern": {"q_proj": 8}},
        ):
            with self.assertRaises(ValueError):
                portable_config(dict(CFG, **change), "demo/model")


@unittest.skipUnless(
    all(importlib.util.find_spec(k) for k in ("safetensors", "torch")), "train extra not installed"
)
class PortableWeights(unittest.TestCase):
    def setUp(self):
        import torch
        from safetensors.torch import save_file

        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.src = Path(root.name)
        self.out = self.src / "export"
        self.weights = self.src / WEIGHTS
        self.tensors = {
            f"base_model.model.model.layers.0.self_attn.{p}_proj.lora_{k}.weight": torch.randn(2, 8)
            if k == "A"
            else torch.randn(8, 2)
            for p in "qv"
            for k in "AB"
        }
        save_file(self.tensors, self.weights, metadata={"format": "pt"})
        dump(self.src / CONFIG, CFG)
        dump(
            self.src / "training.json",
            dict(
                method="sft",
                options=dict(rank=2),
                adapter_sha256=file_hash(self.weights),
                trainable=64,
            ),
        )
        (self.src / "README.md").write_text("local training host and private material")

    def test_export_is_local_and_complete(self):
        result = export_adapter(self.src, "demo/model", self.out)
        self.assertEqual((result["parameters"], result["tensors"]), (64, 4))
        self.assertEqual({p.name for p in self.out.iterdir()}, {WEIGHTS, CONFIG, "SHA256SUMS"})
        self.assertEqual((self.out / WEIGHTS).read_bytes(), self.weights.read_bytes())
        for k, h in result["sha256"].items():
            self.assertEqual(file_hash(self.out / k), h)
            self.assertIn(f"{h}  {k}", (self.out / "SHA256SUMS").read_text())
        with self.assertRaises(FileExistsError):
            export_adapter(self.src, "demo/model", self.out)
        self.weights.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "training.json"):
            export_adapter(self.src, "demo/model", self.src / "bad")
        self.assertFalse((self.src / "bad").exists())

    def test_reject_bad_tensors_and_metadata(self):
        from safetensors.torch import save_file

        save_file(self.tensors, self.weights, metadata={"private": "source"})
        with self.assertRaisesRegex(ValueError, "metadata"):
            inspect_weights(self.weights, 2)
        save_file(self.tensors, self.weights)
        with self.assertRaisesRegex(ValueError, "rank"):
            inspect_weights(self.weights, 3)
        key = next(iter(self.tensors))
        self.tensors[key][0, 0] = float("nan")
        save_file(self.tensors, self.weights)
        with self.assertRaisesRegex(ValueError, "values"):
            inspect_weights(self.weights, 2)
        self.tensors.pop(key)
        save_file(self.tensors, self.weights)
        with self.assertRaisesRegex(ValueError, "pairs"):
            inspect_weights(self.weights, 2)
