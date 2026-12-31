"""Check CodeForge against a trusted local CodeRepair-PostTraining checkout.

Use a tiny causal network with shared inputs and no pretrained weights. The two
implementations use different batching, so compare within FP32 tolerance.
"""

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from codeforge.training import engine


class TinyLM(nn.Module):
    """Provide the hidden states and output layer used by both trainers."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(37, 11)
        self.lm_head = nn.Linear(11, 37)
        self.device = torch.device("cpu")

    def get_base_model(self):
        return self

    def model(self, input_ids, attention_mask=None, **kwargs):
        # The research batcher pads inputs with Qwen's pad token.
        emb = self.emb(input_ids.masked_fill(input_ids == 151643, 0))
        if attention_mask is not None:
            emb = emb * attention_mask[..., None]
        return SimpleNamespace(last_hidden_state=emb.cumsum(dim=1) / 3)

    def forward(self, input_ids, use_cache=False, logits_to_keep=0):
        hidden = self.model(input_ids).last_hidden_state[:, -logits_to_keep:]
        return SimpleNamespace(logits=self.lm_head(hidden))


def compare_parameters(first, second, *, gradients):
    errors = []
    for a, b in zip(first.parameters(), second.parameters()):
        lhs, rhs = (a.grad, b.grad) if gradients else (a.detach(), b.detach())
        torch.testing.assert_close(lhs, rhs, rtol=1e-5, atol=1e-6)
        errors.append((lhs - rhs).abs().max().item())
    return max(errors)


def example(prefix, target, weights=None, index=None, rejected=None):
    weights = weights or [1.0] * len(target)
    return {
        "ids": prefix + target,
        "labels": [-100] * len(prefix) + target,
        "n": len(target),
        "edit": weights.count(4),
        "first": index,
        "bad": rejected,
        "weights": [0.0] * len(prefix) + weights,
        "total": sum(weights),
    }


def check_sft(seq, supervised):
    original = TinyLM()
    current = copy.deepcopy(original)
    legacy, rows = [], []
    for i in range(8):
        prefix, answer = seq(4 + i), seq(1 + i % 4)
        index = i % len(answer)
        bad = (answer[index] + 5) % 37
        weights = [4 if j == index else 1 for j in range(len(answer))]
        legacy.append(example(prefix, answer, weights, index, bad))
        rows.append(dict(prefix=prefix, target=answer, weights=weights, divergence=(index, bad)))
    opt = torch.optim.SGD(original.parameters(), lr=0.1)
    ref = supervised.grad(original, opt, legacy, 30, 0.02, "cpu")
    total_weight = sum(sum(r["weights"]) for r in rows)
    total = 0.0
    for row in rows:
        scale = len(rows) * sum(row["weights"]) / total_weight
        loss = engine.sft_loss(current, row, 0.02, ce_scale=scale) / len(rows)
        loss.backward()
        total += loss.item()
    torch.testing.assert_close(total, ref["loss"], rtol=1e-5, atol=1e-6)
    return compare_parameters(original, current, gradients=True)


def check_dpo(seq, preference):
    original = TinyLM()
    current = copy.deepcopy(original)
    reference = copy.deepcopy(original)
    with torch.no_grad():
        for p in reference.parameters():
            p.add_(torch.randn_like(p) * 0.08)
    pairs = [(seq(3 + i), seq(2 + i % 6), seq(3 + i % 5)) for i in range(8)]
    legacy = [[example(p, a), example(p, b)] for p, a, b in pairs]
    scores, lengths = preference.logps(original, legacy, "cpu")
    with torch.no_grad():
        frozen, _ = preference.logps(reference, legacy, "cpu")
    losses, _ = preference.objective(scores, frozen, lengths, 0.1, 0.0)
    losses.mean().backward()
    total = 0.0
    for p, a, b in pairs:
        row = dict(prefix=p, target=a, rejected=b)
        with torch.no_grad():
            row["reference"] = engine.pair_margin(reference, row).item()
        loss = engine.dpo_loss(current, row, 0.1) / len(pairs)
        loss.backward()
        total += loss.item()
    torch.testing.assert_close(total, losses.detach().mean().item(), rtol=1e-5, atol=1e-6)
    return compare_parameters(original, current, gradients=True)


def check_grpo(seq, grpo):
    original = TinyLM()
    current = copy.deepcopy(original)
    rewards = torch.tensor(
        [[1] * 6, [1, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 1], [0] * 6], dtype=torch.float32
    )
    advantages, mixed = grpo.advantages(rewards)
    tokens, valid, masks, samples = [], [], [], []
    args = SimpleNamespace(profile="coder-3b", temperature=0.8)
    for i, scores in enumerate(rewards.tolist()):
        prefix = seq(i + 2)
        answers = [seq(1 + (i + j) % 6) for j in range(6)]
        for answer in answers:
            mask = [1] * len(answer) + [0] * (6 - len(answer))
            tokens.append([0] * (5 - len(prefix)) + prefix + answer + [0] * (6 - len(answer)))
            valid.append(mask)
            masks.append([0] * (5 - len(prefix)) + [1] * len(prefix) + mask)
        # Fixed answers and rewards remove decoding and judge variation.
        with (
            patch.object(engine, "sample", return_value=answers),
            patch.object(engine, "reward", side_effect=scores),
        ):
            group, _ = engine.rollout(
                current, None, None, {i: None}, dict(id=i, prefix=prefix), args
            )
        samples.extend(group)
    z = torch.tensor(tokens)
    good = torch.tensor(valid, dtype=torch.bool)
    old = torch.zeros_like(good, dtype=torch.float32)
    # Deliberately large SGD steps exercise clipping on the second update.
    left = torch.optim.SGD(original.parameters(), lr=2.0)
    right = torch.optim.SGD(current.parameters(), lr=2.0)
    for epoch in range(2):
        stats = grpo.update(
            original,
            left,
            dict(original.named_parameters()),
            z,
            5,
            torch.tensor(masks),
            z[:, 5:],
            good,
            advantages,
            mixed,
            old,
            epoch,
            6,
        )
        if epoch == 1 and not stats["clip_fraction"]:
            raise AssertionError("Synthetic updates did not exercise clipping")
    engine.grpo_batch(current, right, samples, args)
    return compare_parameters(original, current, gradients=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        required=True,
        type=Path,
        help="Trusted CodeRepair-PostTraining checkout to import",
    )
    root = parser.parse_args().reference.resolve()
    if not (root / "training" / "preference.py").is_file():
        parser.error("Expected the root of the reference project")
    sys.path.insert(0, str(root))
    from training import grpo, preference, supervised

    if any(
        Path(mod.__file__).resolve().parent != root / "training"
        for mod in (grpo, preference, supervised)
    ):
        raise ValueError("The imported reference did not come from the specified checkout")
    torch.set_num_threads(1)
    seeds = [0, 7, 17, 29, 31, 43, 55, 87, 91, 127, 203, 817]
    results = []
    for seed in seeds:
        torch.manual_seed(seed)
        rng = random.Random(seed)

        def seq(n, rng=rng):
            return [rng.randint(1, 36) for _ in range(n)]

        results.append(
            dict(
                sft_grad=check_sft(seq, supervised),
                dpo_grad=check_dpo(seq, preference),
                grpo_parameters=check_grpo(seq, grpo),
            )
        )
    print(
        json.dumps(
            {
                "seeds": len(seeds),
                "max_absolute_errors": {key: max(r[key] for r in results) for key in results[0]},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
