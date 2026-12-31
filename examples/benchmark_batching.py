"""Compare serial and token-budgeted training on identical local rows and seeds."""

import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path

from codeforge.cli import configure
from codeforge.io import dump, read_jsonl
from codeforge.protocol import file_hash
from codeforge.training import train


def benchmark(args):
    import torch
    from safetensors.torch import load_file

    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Use --device cpu for a small functional check")
    if args.passes < 2 or args.passes % 2 or min(args.batch, args.budget) < 1:
        raise ValueError("Use an even positive pass count and positive batch and token budgets")
    cuda = args.device == "cuda"
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)

    def run(arm, iteration, data):
        path = args.out / f"{arm}-{iteration}"
        cmd = [
            "train",
            "--method",
            args.method,
            "--profile",
            args.profile,
            "--model",
            str(args.model),
            "--device",
            args.device,
            "--batch",
            str(args.batch),
            "--data",
            str(data),
            "--seed",
            str(args.seed),
            "--out",
            str(path),
        ]
        if args.adapter:
            cmd.extend(["--adapter", str(args.adapter)])
        if arm == "grouped":
            cmd.extend(["--micro-batch-tokens", str(args.budget)])
        options = configure().parse_args(cmd)
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        train(options)
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() if cuda else None
        info = json.loads((path / "training.json").read_text(encoding="utf-8"))
        if info["adapter_sha256"] != file_hash(path / "adapter_model.safetensors"):
            raise ValueError("Adapter checksum differs from its training log")
        return info, dict(
            arm=arm,
            iteration=iteration,
            seconds=elapsed,
            peak_allocated_bytes=peak,
            steps=info["steps"],
            groups=sum(x.get("micro_batches", 0) for x in info["history"])
            if arm == "grouped"
            else info["rows"],
            mean_loss=statistics.mean(x["loss"] for x in info["history"]),
        )

    # Warm the one-time lazy imports, CUDA kernels and allocator for both paths.
    warmup = args.out / "warmup.jsonl"
    dump(warmup, read_jsonl(args.data)[: args.batch], lines=True)
    for arm in ("serial", "grouped"):
        run(arm, "warmup", warmup)
    trials, differences = [], []
    metadata = None
    for i in range(args.passes):
        order = ["grouped", "serial"] if i % 2 else ["serial", "grouped"]
        values = {}
        for arm in order:
            info, record = run(arm, i, args.data)
            fixed = {
                k: info.get(k)
                for k in (
                    "method",
                    "rows",
                    "steps",
                    "dependencies",
                    "normalized_rows_sha256",
                    "parent_adapter_sha256",
                    "pair_tokens_sha256",
                    "dtype",
                )
            }
            if metadata is None:
                metadata = fixed
            if metadata != fixed or not math.isfinite(record["mean_loss"]):
                raise ValueError("Changed training inputs or nonfinite objective")
            path = args.out / f"{arm}-{i}" / "adapter_model.safetensors"
            values[arm] = load_file(str(path), device="cpu")
            trials.append(record)
            print(json.dumps(record), flush=True)
        if set(values["serial"]) != set(values["grouped"]):
            raise ValueError("Adapter keys changed")
        delta = 0.0
        for k, tensor in values["serial"].items():
            diff = tensor.float() - values["grouped"][k].float()
            if not torch.isfinite(diff).all():
                raise ValueError("Nonfinite weight difference")
            delta = max(delta, diff.abs().max().item())
        differences.append(delta)
    seconds = {
        arm: statistics.median(r["seconds"] for r in trials if r["arm"] == arm)
        for arm in ("serial", "grouped")
    }
    summary = dict(
        trials=trials,
        max_abs_weight_change=differences,
        settings=metadata,
        batch=args.batch,
        budget=args.budget,
        seed=args.seed,
        median_seconds=seconds,
        speedup=seconds["serial"] / seconds["grouped"],
        device=torch.cuda.get_device_name() if cuda else "cpu",
    )
    dump(args.out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--profile", choices=["default", "plain", "coder-3b"], default="default")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--method", choices=["sft", "dpo"], required=True)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--passes", type=int, default=2)
    print(json.dumps(benchmark(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
