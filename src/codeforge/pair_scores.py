"""Measure preference fit on fixed Python answers with the trainer's tokenizer and loss mask."""

import json
import math
from collections import Counter, defaultdict
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from . import __version__, coder, training
from .batch_inference import _base_digest
from .config import _unique
from .generation import load_local
from .io import digest, dump
from .protocol import _adapter, _adapter_hashes

FIELDS = ["chosen_tokens", "rejected_tokens", "chosen_logp", "rejected_logp"]


def arguments(parser):
    parser.add_argument("--model", type=Path, required=True, help="Local causal model directory")
    parser.add_argument("--adapter", type=Path, help="Optional local PEFT adapter")
    parser.add_argument("--data", type=Path, required=True, help="One split of prepared DPO pairs")
    parser.add_argument("--split", choices=("train", "dev", "test"), default="train")
    parser.add_argument(
        "--tasks", type=Path, help="Optional local catalog for checking task identity"
    )
    parser.add_argument("--profile", choices=coder.PROFILES, default="default")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-length", type=int, help="Limit for each prompt and answer together")
    parser.add_argument("--micro-batch-tokens", type=int, help="Optional padded token budget")
    parser.add_argument("--reference", type=Path, help="Earlier scores.json on these exact inputs")
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview tokens without model weights"
    )
    parser.add_argument("--out", type=Path, required=True, help="New directory for numeric results")


def _values(entry):
    n, m, a, b = entry
    return {
        "chosen_per_token": a / n,
        "rejected_per_token": b / m,
        "margin_per_token": a / n - b / m,
        "margin_sum": a - b,
        "chosen_higher_per_token": int(a / n > b / m),
        "chosen_higher_sum": int(a > b),
    }


def _mean(rows):
    return {k: math.fsum(r[k] for r in rows) / len(rows) for k in rows[0]}


def summarize(tasks, scores, reference=None):
    """Return pair means and equal-weight task means. Higher log probability is better."""
    if (
        not scores
        or len(tasks) != len(scores)
        or (reference is not None and len(reference) != len(scores))
    ):
        raise ValueError("Expected one score for every pair")
    current, shifts = [], []
    for i, entry in enumerate(scores):
        now = _values(entry)
        current.append(now)
        if reference is None:
            continue
        if entry[:2] != reference[i][:2]:
            raise ValueError("Response lengths changed")
        previous = _values(reference[i])
        delta = {k: now[k] - previous[k] for k in now}
        gain = delta["margin_per_token"] > 0
        up = delta["chosen_per_token"] > 0
        down = delta["chosen_per_token"] < 0
        delta.update(
            margin_up=int(gain),
            chosen_up=int(up),
            chosen_down=int(down),
            rejected_down=int(delta["rejected_per_token"] < 0),
            margin_up_chosen_down=int(gain and down),
        )
        shifts.append(delta)

    def stats(values):
        groups = defaultdict(list)
        for key, row in zip(tasks, values):
            groups[key].append(row)
        return {
            "pair_mean": _mean(values),
            "task_mean": _mean([_mean(rows) for rows in groups.values()]),
        }

    result = {
        "tasks": len(set(tasks)),
        "pairs": len(scores),
        "chosen_tokens": sum(r[0] for r in scores),
        "rejected_tokens": sum(r[1] for r in scores),
        "scores": stats(current),
    }
    if shifts:
        result["change"] = stats(shifts)
    return result


def _validate(scores, lengths):
    if not isinstance(scores, list) or len(scores) != len(lengths):
        raise ValueError("Incomplete preference scores")
    for row, pair in zip(scores, lengths):
        if (
            not isinstance(row, list)
            or len(row) != 4
            or row[:2] != pair
            or not all(type(x) is int and x > 0 for x in row[:2])
            or not all(type(x) in (int, float) and -1e90 < x <= 0 for x in row[2:])
        ):
            raise ValueError("Invalid answer lengths or log probabilities")


def reference(path, settings, lengths):
    payload = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if (
        not isinstance(payload, dict)
        or set(payload) != {"fields", "settings", "adapter", "scores", "sha256"}
        or payload["fields"] != FIELDS
        or not _adapter_hashes(payload["adapter"])
        or digest({k: v for k, v in payload.items() if k != "sha256"}) != payload["sha256"]
    ):
        raise ValueError("Invalid preference score file or checksum")
    if digest(settings) != digest(payload["settings"]):
        raise ValueError("Reference requires identical base, data, tokens and scoring settings")
    _validate(payload["scores"], lengths)
    return payload


def _score(model, data, lengths, budget):
    from .training import batching, engine

    groups = batching.groups(data, budget) if budget is not None else ([r] for r in data)
    collected = [None] * len(data)
    for group in groups:
        if len(group) == 1:
            item = group[0]
            logps = [
                tuple(
                    engine.log_probs(model, item["prefix"], item[k]) for k in ("target", "rejected")
                )
            ]
        else:
            logps = engine._batched_pairs(model, group)
        for item, (chosen, rejected) in zip(group, logps):
            pos = item["position"]
            collected[pos] = [*lengths[pos], chosen.sum().item(), rejected.sum().item()]
    _validate(collected, lengths)
    return collected


def _measure(args, rows):
    import torch
    from peft import PeftModel

    from .training import engine

    cuda = torch.cuda.is_available()
    device = ("cuda" if cuda else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not cuda:
        raise RuntimeError("CUDA is unavailable")
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float32
    profile = args.profile == "coder-3b"
    if profile and device == "cuda" and not bf16:
        raise ValueError("coder-3b on CUDA requires BF16 support")
    weights = _adapter(args.adapter)
    model_digest = _base_digest(args)
    tok, model = load_local(
        args.model,
        device,
        dtype,
        plain=args.profile == "plain",
        direct=args.profile == "qwen35-direct",
    )
    if profile:
        coder.check_model(tok, model)
    context = getattr(model.config, "max_position_embeddings", None)
    if context:
        args.max_length = min(args.max_length, context)
    if weights:
        model = PeftModel.from_pretrained(model, str(args.adapter), local_files_only=True)
    model.eval()
    data = [dict(engine.encode(tok, row, args), position=i) for i, row in enumerate(rows)]
    lengths = [[len(row["target"]), len(row["rejected"])] for row in data]
    settings = {
        "version": __version__,
        "base": model_digest,
        "inputs": digest(rows),
        "tokens": digest([[r["prefix"], r["target"], r["rejected"]] for r in data]),
        "profile": args.profile,
        "split": args.split,
        "max_length": args.max_length,
        "micro_batch_tokens": args.micro_batch_tokens,
        "device": device,
        "dtype": str(dtype),
        "dependencies": {p: version(p) for p in ("torch", "transformers", "peft")},
    }
    before = reference(args.reference, settings, lengths) if args.reference else None
    precision = coder.evaluation_precision(model) if profile and weights and bf16 else nullcontext()
    with torch.inference_mode(), precision:
        values = _score(model, data, lengths, args.micro_batch_tokens)
    if _adapter(args.adapter) != weights:
        raise ValueError("Adapter changed while scoring")
    record = {"settings": settings, "adapter": weights, "fields": FIELDS, "scores": values}
    record["sha256"] = digest(record)
    summary = summarize(
        [r["id"] for r in rows], values, before["scores"] if before is not None else None
    )
    summary.update(
        split=args.split,
        kinds=dict(Counter(r["kind"] for r in rows)),
        scores_sha256=record["sha256"],
        reference_sha256=before["sha256"] if before else None,
    )
    return record, summary


def run(args):
    """No gradient, generation, judge, optimizer or changes to supplied model files."""
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {args.out}")
    if not args.model.is_dir() or (args.adapter and not args.adapter.is_dir()):
        raise ValueError("Use local model and adapter directories")
    args.method = "dpo"
    args.max_length = (
        args.max_length
        if args.max_length is not None
        else (3650 if args.profile == "coder-3b" else 4096)
    )
    if args.max_length < 1 or (args.micro_batch_tokens is not None and args.micro_batch_tokens < 1):
        raise ValueError("Use positive length and token budgets")
    rows, _ = training._read_training(args, score_split=args.split)
    try:
        if args.dry_run:
            from .training import preview

            args.batch = args.epochs = 1
            info = preview.plan(args, rows)
            for key in ("epochs", "batches", "batch", "last_batch", "optimizer_steps", "method"):
                info.pop(key)
            return dict(info, split=args.split, pairs=len(rows))
        payload, summary = _measure(args, rows)
    except ImportError as exc:
        raise RuntimeError("Install 'codeforge-rl[train]' to score preferences") from exc
    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".cf-scores-") as folder:
        tmp = Path(folder) / "ready"
        tmp.mkdir(mode=0o700)
        dump(tmp / "scores.json", payload)
        dump(tmp / "summary.json", summary)
        if args.out.exists() or args.out.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {args.out}")
        tmp.rename(args.out)
    return summary
