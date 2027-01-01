"""Measure RPO token penalties on an unchanged coder-3b SFT parent."""

import argparse
import json
import math
import random
from pathlib import Path

from codeforge import coder
from codeforge.io import digest
from codeforge.protocol import file_hash
from codeforge.training import _read_training, token_guard


def totals(batches):
    """Pool token counts, keeping the loss normalized within each pair."""
    result = {}
    for name in token_guard.MODES:
        values = [part[name] for part in batches]
        size = sum(v["pairs"] for v in values)
        result[name] = {
            "active": sum(v["active"] for v in values),
            "positions": sum(v["positions"] for v in values),
            "mean_cost": math.fsum(v["cost"] * v["pairs"] for v in values) / size,
        }
    return result


def compare(values, parent, exact, indices):
    """Compare an optimizer-shaped forward with both reference groupings."""
    import torch

    def measurement(ref):
        gap = (ref - values)[indices] - token_guard.TOLERANCE
        return int((gap > 0).sum()), token_guard.WEIGHT * float(torch.relu(gap).mean())

    return measurement(parent), measurement(exact)


def observe(model, group, matched):
    from codeforge.training import engine

    if len(group) == 1:
        row = group[0]
        chosen = engine.log_probs(model, row["prefix"], row["target"])
        rejected = engine.log_probs(model, row["prefix"], row["rejected"])
        pairs = [(chosen, rejected)]
    else:
        pairs = engine._batched_pairs(model, group)
    for row, (good, _) in zip(group, pairs):
        values = good.detach().cpu()
        ref = values.new_tensor(row["guard_reference"])
        aligned = values.new_tensor(matched[id(row)])
        if not values.shape == ref.shape == aligned.shape:
            raise ValueError("Reference length mismatch")
        for name in token_guard.MODES:
            selected = token_guard.select(row["rejected"], row["target"], name)
            positions = selected["guard_positions"]
            yield name, len(positions), compare(values, ref, aligned, positions)


def calibrate(model, data, args):
    import torch

    from codeforge.training import batching, engine

    with torch.no_grad():
        engine._references(model, data, args.micro_batch_tokens)
    ordered = list(data)
    random.Random(args.seed).shuffle(ordered)
    results = {"global": [], "matched": []}
    for start in range(0, len(data), args.batch):
        batch = ordered[start : start + args.batch]
        copies = [dict(row) for row in batch]
        with torch.no_grad():
            engine._references(model, copies, args.micro_batch_tokens)
        aligned = {id(a): b["guard_reference"] for a, b in zip(batch, copies)}
        for values in results.values():
            values.append(
                {
                    name: dict(pairs=len(batch), active=0, positions=0, cost=0.0)
                    for name in token_guard.MODES
                }
            )
        for group in batching.groups(batch, args.micro_batch_tokens):
            for name, n, measurements in observe(model, group, aligned):
                for mode, (active, cost) in zip(results, measurements):
                    record = results[mode][-1][name]
                    record["active"] += active
                    record["positions"] += n
                    record["cost"] += cost / len(batch)
    return {key: dict(batches=values, summary=totals(values)) for key, values in results.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "adapter", "data", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--micro-batch-tokens", type=int, default=2560)
    p.set_defaults(
        profile="coder-3b",
        device="cuda",
        method="dpo",
        epochs=1,
        rank=16,
        deterministic=True,
        tasks=None,
        lr=4.0e-5,
        beta=0.1,
        rpo_alpha=0.2,
        rpo_anchor="pair",
        rpo_token_guard="all",
        preference_loss="rpo",
        max_length=3650,
        edit_weight=4.0,
        copy_penalty=0.02,
        devices=1,
    )
    args = p.parse_args()
    rows, _ = _read_training(args)
    if args.batch < 1 or len(rows) % args.batch or args.micro_batch_tokens < 1:
        p.error("Expected positive budgets and full optimizer batches")
    if args.out.exists():
        raise FileExistsError(args.out)
    from codeforge.training import engine

    with engine.deterministic_ops(args):
        tok, model = engine.load(args)
        data = [engine.encode(tok, r, args) for r in rows]
        before = [p._version for p in model.parameters() if p.requires_grad]
        with coder.evaluation_precision(model, allow_grad=True):
            report = calibrate(model, data, args)
        if before != [p._version for p in model.parameters() if p.requires_grad]:
            raise RuntimeError("Unexpected in-place parameter update")
    report.update(
        seed=args.seed,
        batch=args.batch,
        micro_batch_tokens=args.micro_batch_tokens,
        parent=file_hash(args.adapter / "adapter_model.safetensors"),
        rows=len(rows),
        data=digest(rows),
        pair_tokens=digest([[v["prefix"], v["target"], v["rejected"]] for v in data]),
        dtype=str(model.dtype),
        device=str(model.device),
        updates=0,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    for mode in ("global", "matched"):
        print(mode, report[mode]["summary"])


if __name__ == "__main__":
    main()
