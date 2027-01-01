"""Inspect the next-token distribution where a good and a failed program first differ.

This teacher-forced training diagnostic does not generate programs, verify labels or judge.
"""

import argparse
import inspect
import math
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from codeforge import __version__, coder
from codeforge.generation import load_local
from codeforge.io import digest, dump
from codeforge.protocol import _adapter, file_hash
from codeforge.training import _read_training

CATEGORIES = ("target", "original", "other")


def prepare(rows, tokenizer, options):
    """Use exactly the same response tokens in both contexts."""
    from codeforge.training.engine import encode

    for row in rows:
        if row["kind"] != "repair" or row["rejected"] != row["code"]:
            raise ValueError("Use only repair pairs that reject a copy of the failed program")
        item = encode(tokenizer, row, options)
        pos, neg = item["target"], item["rejected"]
        offset = next((i for i, (a, b) in enumerate(zip(pos, neg)) if a != b), None)
        if offset is None:
            raise ValueError("No differing token")
        yield {
            "shared": offset,
            "target": pos[offset],
            "original": neg[offset],
            "first": item["anchor_prefix"] + pos[:offset],
            "repair": item["prefix"] + pos[:offset],
        }


def classify(logits, target, original):
    if target == original:
        raise ValueError("Expected two distinct token IDs")
    scores = logits.float()
    if scores.ndim != 1 or not scores.isfinite().all():
        raise ValueError("Expected a finite next-token logit vector")
    probabilities = scores.softmax(dim=0)
    pos, neg = probabilities[[target, original]].tolist()
    top = scores.argmax().item()
    return {
        "target": pos,
        "original": neg,
        "other": max(0.0, 1.0 - pos - neg),
        "top": "target" if top == target else "original" if top == original else "other",
        "tied_max": int((scores == scores[top]).sum().item() > 1),
    }


def summarize(observations):
    n = len(observations)
    if not n:
        raise ValueError("No observations")
    result = {
        "pairs": n,
        "different_at_start": sum(x["shared"] == 0 for x in observations),
    }
    for kind in ("first", "repair"):
        rows = [x[kind] for x in observations]
        result[kind] = {
            "mean_probability": {k: math.fsum(r[k] for r in rows) / n for k in CATEGORIES},
            "top_counts": {k: sum(r["top"] == k for r in rows) for k in CATEGORIES},
            "ties": sum(r["tied_max"] for r in rows),
        }
    return result


def measure(model, pairs):
    import torch

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    params = inspect.signature(base.forward).parameters
    kwargs = {}
    for key in ("logits_to_keep", "num_logits_to_keep"):
        if key in params:
            kwargs[key] = 1
            break
    limit = getattr(base.config, "max_position_embeddings", None)
    for pair in pairs:
        record = {"shared": pair["shared"]}
        for kind in ("first", "repair"):
            if limit and len(pair[kind]) > limit:
                raise ValueError("Prefix exceeds model context")
            tokens = torch.tensor([pair[kind]], device=model.device)
            scores = model(input_ids=tokens, use_cache=False, **kwargs).logits[0, -1]
            record[kind] = classify(scores, pair["target"], pair["original"])
        yield record


def probe(args):
    import torch
    from peft import PeftModel

    if args.out.exists() or args.out.is_symlink():
        raise ValueError("Output already exists")
    options = SimpleNamespace(
        method="dpo",
        profile=args.profile,
        rpo_anchor="problem",
        max_length=args.max_length,
        tasks=None,
    )
    sources = []
    for path in args.data:
        options.data = path
        rows, _ = _read_training(options)
        if not all(x["kind"] == "repair" and x["code"] == x["rejected"] for x in rows):
            raise ValueError("Use only repair pairs that reject a copy of the failed program")
        sources.append(rows)
    cuda = args.device == "cuda"
    if cuda and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise ValueError("This CUDA diagnostic requires BF16")
    dtype = torch.bfloat16 if cuda else torch.float32
    adapter = _adapter(args.adapter)
    files = {
        p.name: file_hash(p)
        for p in sorted(args.model.iterdir())
        if p.is_file()
        and p.suffix in (".json", ".safetensors", ".txt", ".model", ".jinja", ".tiktoken")
    }
    tok, model = load_local(
        args.model,
        args.device,
        dtype,
        plain=args.profile == "plain",
        direct=args.profile == "qwen35-direct",
    )
    if args.profile == "coder-3b":
        coder.check_model(tok, model)
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter), local_files_only=True)
    model.eval()
    scope = nullcontext()
    if args.profile == "coder-3b" and cuda and args.adapter:
        scope = coder.evaluation_precision(model)
    results = []
    with torch.inference_mode(), scope:
        for rows in sources:
            pairs = list(prepare(rows, tok, options))
            observations = list(measure(model, pairs))
            stats = summarize(observations)
            stats["rows_sha256"] = digest(rows)
            stats["prefixes_and_labels_sha256"] = digest(pairs)
            if args.details:
                stats["observations"] = observations
            results.append(stats)
    report = dict(
        version=__version__,
        profile=args.profile,
        dtype=str(dtype),
        device=args.device,
        adapter=adapter,
        base_files_sha256=digest(files),
        software={p: version(p) for p in ("torch", "transformers", "peft")},
        sets=results,
    )
    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    dump(args.out, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument(
        "--data", type=Path, action="append", required=True, help="Repair DPO JSONL"
    )
    parser.add_argument("--profile", choices=coder.PROFILES, default="default")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-length", type=int, default=3650)
    parser.add_argument(
        "--details", action="store_true", help="Include private per-row probabilities"
    )
    parser.add_argument("--out", type=Path, required=True)
    return probe(parser.parse_args(argv))


if __name__ == "__main__":
    main()
