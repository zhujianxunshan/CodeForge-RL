"""Calculate the supervised or rollout token budget without loading model weights."""

import hashlib
import math
from collections import Counter, defaultdict
from types import SimpleNamespace

from codeforge import coder
from codeforge.generation import load_tokenizer
from codeforge.io import digest


def _distribution(values):
    values = sorted(values)
    return {
        "rows": len(values),
        "total": sum(values),
        "p50": values[math.ceil(len(values) * 0.5) - 1],
        "p95": values[math.ceil(len(values) * 0.95) - 1],
        "max": values[-1],
    }


def load_encoding(args):
    """Load the shared tokenizer and context limit once per experiment preview."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    tok = load_tokenizer(args.model, plain=args.profile == "plain")
    if args.profile == "coder-3b":
        coder.check_model(tok, SimpleNamespace(config=config))
    if args.profile == "qwen35-direct":
        config = coder.check_direct_config(config)
    return tok, getattr(config, "max_position_embeddings", None)


def plan(args, rows, *, encoding=None):
    from . import sft_prompts
    from .engine import encode, record_encoding

    tok, context = encoding if encoding is not None else load_encoding(args)
    if context:
        args.max_length = min(args.max_length, context)
    normalized = digest(rows)
    encoded = hashlib.sha256()
    if args.method == "sft":
        rows = sft_prompts(rows, args.sft_context)
    lengths = defaultdict(list)
    oversized = 0
    for i, row in enumerate(rows, 1):
        try:
            item = encode(tok, row, args)
        except ValueError as exc:
            raise ValueError(f"Training row {i} — {exc}") from exc
        record_encoding(encoded, item)
        prefix = len(item["prefix"])
        lengths["prefix"].append(prefix)
        if args.method == "grpo":
            longest = prefix + args.max_new_tokens
        else:
            target = len(item["target"])
            lengths["target"].append(target)
            longest = prefix + target
            branches = 1
            for name in ("rejected", "rejected_alt"):
                if name in item:
                    negative = len(item[name])
                    lengths[name].append(negative)
                    longest = max(longest, prefix + negative)
                    branches += 1
            if args.micro_batch_tokens:
                oversized += int(branches * (longest - 1) > args.micro_batch_tokens)
            if "kl_positions" in item:
                lengths["kl_positions"].append(len(item["kl_positions"]))
            if "guard_positions" in item:
                lengths["guard_positions"].append(len(item["guard_positions"]))
            if "anchor_prefix" in item:
                extra = len(item["anchor_prefix"])
                lengths["extra_prefix"].append(extra)
                extra_target = len(item.get("anchor_target", item["target"]))
                lengths["extra_target"].append(extra_target)
                longest = max(longest, extra + extra_target)
        lengths["longest_sequence"].append(longest)
    batches = math.ceil(len(rows) / args.batch) * args.epochs
    result = {
        "dry_run": True,
        "method": args.method,
        "profile": args.profile,
        "tasks": len({row["id"] for row in rows}),
        "rows": len(rows),
        "kinds": dict(Counter(row["kind"] for row in rows)),
        "normalized_rows_sha256": normalized,
        "encoded_rows_sha256": encoded.hexdigest(),
        "max_length": args.max_length,
        "epochs": args.epochs,
        "batch": args.batch,
        "batches": batches,
        "last_batch": len(rows) % args.batch or args.batch,
        "tokens_per_epoch": {key: _distribution(items) for key, items in lengths.items()},
    }
    if getattr(args, "rpo_replay", None) is not None:
        labels = [row["_rpo_replay"] for row in rows]
        result["replay_supervision"] = {
            "rows": len(labels),
            "tasks": len({r["id"] for r in labels}),
            "kinds": dict(Counter(r["kind"] for r in labels)),
            "normalized_rows_sha256": digest(labels),
        }
    if getattr(args, "sft_loss", None) is not None:
        result["sft_loss"] = args.sft_loss
    if getattr(args, "first_kl", None) is not None:
        result["first_kl"] = {
            "weight": args.first_kl,
            "mode": args.first_kl_mode,
            "tokens": args.first_kl_tokens,
            "rows_per_epoch": len(lengths["kl_positions"]),
            "positions_per_epoch": sum(lengths["kl_positions"]),
        }
    if getattr(args, "rpo_token_guard", None):
        result["rpo_token_guard"] = args.rpo_token_guard
    if getattr(args, "paired_negatives", None):
        result["paired_negatives"] = args.paired_negatives
    if getattr(args, "reference_batching", None):
        result["reference_batching"] = args.reference_batching
    if getattr(args, "deterministic", False):
        result["deterministic"] = True
    if args.method == "grpo":
        result["planned_completions"] = len(rows) * args.samples * args.epochs
        result["max_generated_tokens"] = result["planned_completions"] * args.max_new_tokens
    else:
        result["optimizer_steps"] = batches
        if args.micro_batch_tokens:
            result["micro_batch_tokens"] = args.micro_batch_tokens
            result["main_rows_over_group_budget"] = oversized
    return result
