"""Loss and configuration checks for first-answer retention. No program execution."""

import json
import math
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

from test_training import FIRST, PAIR, REPAIR, arguments

from codeforge.config import load_config
from codeforge.training import defaults, retention, train


class FirstAnswerOptions(unittest.TestCase):
    def test_uniform_indices_include_both_ends_without_replacement(self):
        for size in range(1, 37):
            for cap in range(1, 18):
                k = min(size, cap)
                for mode in ("prefix", "uniform"):
                    indices = retention.positions(size, cap, mode)
                    self.assertEqual(len(indices), k)
                    self.assertEqual(sorted(set(indices)), indices)
                    self.assertEqual(indices[0], 0)
                    self.assertEqual(
                        indices[-1], size - 1 if mode == "uniform" and k > 1 else k - 1
                    )
                    gaps = [b - a for a, b in zip(indices, indices[1:])]
                    if gaps:
                        self.assertLessEqual(max(gaps) - min(gaps), 1)
        self.assertEqual(retention.positions(11, 4, "uniform"), [0, 3, 6, 10])
        with self.assertRaises(ValueError):
            retention.positions(0, 2, "prefix")

    def test_reject_options_before_loading_a_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repair = dict(REPAIR, target="print(2)")
            for method, row, flags, why in [
                ("sft", FIRST, ["--first-kl", "0"], "positive finite"),
                ("sft", FIRST, ["--first-kl", "nan"], "positive finite"),
                ("sft", FIRST, ["--first-kl-tokens", "8"], "Choose"),
                ("sft", FIRST, ["--first-kl-mode", "prefix"], "Choose"),
                ("sft", FIRST, ["--first-kl", "1", "--first-kl-tokens", "0"], "positive number"),
                ("sft", repair, ["--first-kl", "1"], "at least one first-answer"),
                ("sft", repair, ["--sft-context", "problem", "--sft-loss", "dft"], "Matched"),
                ("sft", FIRST, ["--first-kl", "1", "--adapter", str(root)], "fresh LoRA"),
                ("dpo", PAIR, ["--sft-loss", "dft"], "require SFT"),
                ("grpo", repair, ["--first-kl", "0.3"], "require SFT"),
            ]:
                args = arguments(root, method, [row], *flags)
                with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, why):
                    train(args)
            args = arguments(root, "sft", [FIRST], "--first-kl", "2")
            defaults(args)
            self.assertEqual((args.first_kl_mode, args.first_kl_tokens), ("prefix", 16))

    def test_experiment_config_uses_the_same_restrictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "study.json"
            stage = dict(
                method="sft",
                data="train.jsonl",
                sft_loss="dft",
                first_kl=0.25,
                first_kl_tokens=5,
                first_kl_mode="uniform",
            )
            config = dict(mode="live", version=1, model="base", output="run", stages=[stage])
            file.write_text(json.dumps(config))
            self.assertEqual(load_config(file)["stages"][0]["first_kl_tokens"], 5)
            for bad in (
                dict(first_kl=True),
                dict(first_kl=0),
                dict(first_kl_tokens=False),
                dict(first_kl_tokens=2.5),
                dict(first_kl_mode=None),
                dict(sft_loss="CPO"),
            ):
                file.write_text(json.dumps(dict(config, stages=[dict(stage, **bad)])))
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    load_config(file)
            file.write_text(json.dumps(dict(config, starting_adapter="old")))
            with self.assertRaisesRegex(ValueError, "fresh LoRA"):
                load_config(file)

    def test_accounting_includes_recovered_updates(self):
        first = dict(reference_forwards=1, kl_rows=2, kl_positions=8, kl_sum=0.04)
        second = dict(first, kl_sum=0.08)
        stats = dict(rows_per_epoch=2, positions_per_epoch=8)
        retention.finish(stats, [first, second], 2)
        self.assertAlmostEqual(stats["mean_kl"], 0.03)
        self.assertEqual(stats["reference_forwards"], 2)
        for edit in (dict(kl_sum=math.nan), dict(reference_forwards=0), dict(kl_positions=7)):
            with self.assertRaises(ValueError):
                retention.finish(stats, [first, dict(second, **edit)], 2)


@unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
class RetentionGradients(unittest.TestCase):
    def test_detached_probability_multiplies_current_label_gradient(self):
        import torch
        from torch.nn import functional as F

        x = torch.tensor([[0.0, 1.0], [3.0, -1.0], [0.0, 0.0]], requires_grad=True)
        labels = torch.tensor([1, 1, 0])
        nll = F.cross_entropy(x, labels, reduction="none")
        v = retention.weighted_nll(nll, "dft")
        self.assertIs(retention.weighted_nll(nll, "ce"), nll)
        v.sum().backward()
        prob = x.detach().softmax(-1)
        expected = (prob - F.one_hot(labels, num_classes=2)) * prob.gather(1, labels[:, None])
        torch.testing.assert_close(x.grad, expected)
        torch.testing.assert_close(v, nll.detach() * prob[range(3), labels])

    def test_full_vocabulary_forward_kl_at_selected_positions(self):
        import torch

        x = torch.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [3.0, 1.0, 0.0]], requires_grad=True)
        teacher = torch.tensor([[0.0, -2.0, 3.0], [1.0, 0.0, 2.0]]).log_softmax(-1)
        row = dict(kl_positions=[0, 2])
        value = retention.penalty(x, teacher, row)
        self.assertFalse(row["_kl"].requires_grad)
        value.backward()
        expected = x.detach()[[0, 2]].softmax(-1) - teacher.exp()
        torch.testing.assert_close(x.grad[[0, 2]], expected / 2)
        self.assertTrue((x.grad[1] == 0).all())
        with self.assertRaises(ValueError):
            retention.penalty(x, teacher.requires_grad_(), row)

    def test_forward_kl_handles_near_identity_and_extreme_logit_ratios(self):
        import torch

        for scores, reference in [
            ([1.00001, 2.0, 1.0], [1.0, 2.0, 1.0]),
            ([10000.0, -10000.0, -20000.0], [-10000.0, 10000.0, 0.0]),
            ([0.0, 1.0, 1.0], [0.0, 1.0, 1.0]),
        ]:
            logits = torch.tensor([scores], requires_grad=True)
            ref = torch.tensor([reference])
            loss = retention.penalty(logits, ref.log_softmax(-1), dict(kl_positions=[0]))
            loss.backward()
            expected = (
                ref.double().softmax(-1)
                * (ref.double().log_softmax(-1) - logits.detach().double().log_softmax(-1))
            ).sum()
            self.assertGreaterEqual(loss.item(), 0.0)
            self.assertAlmostEqual(
                loss.item(), expected.item(), delta=max(2e-12, expected.item() * 1e-5)
            )
            torch.testing.assert_close(logits.grad, logits.detach().softmax(-1) - ref.softmax(-1))

    def test_repair_microbatch_skips_the_frozen_pass(self):
        model = SimpleNamespace()
        self.assertEqual(retention.references(model, [{}, {}], self.fail), [None, None])
