"""Small local LoRA trainers. The base CLI needs no ML dependencies."""

import math
from pathlib import Path


def add_arguments(parser):
    parser.add_argument(
        "--profile",
        choices=("default", "coder-3b"),
        default="default",
        help="Use the original Qwen2.5-Coder-3B prompts and optimization settings",
    )
    parser.add_argument("--method", required=True, choices=["sft", "dpo", "grpo"])
    parser.add_argument("--model", type=Path, required=True, help="Local HF chat model directory")
    parser.add_argument("--adapter", type=Path, help="Continue a local LoRA adapter")
    parser.add_argument("--data", type=Path, required=True, help="Training JSONL from build-data")
    parser.add_argument("--out", type=Path, required=True, help="New PEFT adapter directory")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank for a new adapter")
    parser.add_argument("--seed", type=int, help="Default 17, or 43 for coder-3b DPO")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--batch", type=int, help="Rows per optimizer batch (default 1, profile-specific)"
    )
    parser.add_argument("--lr", type=float, help="Default SFT 1e-4, DPO 4e-5, GRPO 5e-6")
    parser.add_argument(
        "--max-length", type=int, help="Prompt and answer token limit (default 4096)"
    )
    parser.add_argument("--edit-weight", type=float, default=4.0, help="SFT repair edit weight")
    parser.add_argument(
        "--copy-penalty", type=float, default=0.02, help="SFT first-divergence penalty"
    )
    parser.add_argument("--beta", type=float, default=0.1, help="DPO scale")
    group = parser.add_argument_group("GRPO")
    group.add_argument("--tasks", type=Path, help="Original tasks JSONL for isolated judging")
    group.add_argument("--samples", type=int, default=6, help="Rollouts per prompt")
    group.add_argument("--max-new-tokens", type=int, default=768)
    group.add_argument("--temperature", type=float, default=0.8)
    group.add_argument("--image", default="python:3.12-alpine", help="Local Docker judge image")
    group.add_argument("--timeout", type=float, default=3.0, help="Seconds per test case")


def _read_training(args):
    from codeforge.io import case_digest, identities, load_tasks, read_jsonl

    if args.method == "grpo" and not args.tasks:
        raise ValueError("GRPO requires --tasks and an isolated Docker judge")
    tasks = {r["id"]: r for r in load_tasks(args.tasks)} if args.tasks else {}
    rows = list(read_jsonl(args.data))
    if not rows:
        raise ValueError("Training data is empty")
    for i, row in enumerate(rows, 1):
        where = f"Training row {i}"
        if row.get("split") != "train":
            raise ValueError(f"{where} must have split=train")
        required = ["id", "problem"]
        if args.method != "grpo":
            required.append("target")
        if args.method == "dpo":
            row.setdefault("kind", "first")
            if row["kind"] != "first":
                raise ValueError(f"{where} must use kind=first for DPO")
            required.append("rejected")
        else:
            row.setdefault("kind", "repair")
            if row["kind"] == "repair":
                required.extend(["code", "feedback"])
            elif row["kind"] != "first":
                raise ValueError(f"{where} has an unsupported prompt kind")
        for key in required:
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{where} requires a non-empty {key}")
        if args.method == "dpo" and row["target"].strip() == row["rejected"].strip():
            raise ValueError(f"{where} has identical DPO answers")
        if args.tasks:
            task = tasks.get(row["id"])
            if not task or task["split"] != "train" or task["problem"] != row["problem"]:
                raise ValueError(f"{where} does not match a training task")
            if row.get("cases_sha256") and row["cases_sha256"] != case_digest(task):
                raise ValueError(f"{where} does not match the training test cases")
    identities(rows)
    return rows, tasks


def defaults(args):
    profile = args.profile == "coder-3b"
    if args.batch is None:
        args.batch = {"sft": 32, "grpo": 6, "dpo": 16}[args.method] if profile else 1
    if args.seed is None:
        args.seed = 43 if profile and args.method == "dpo" else 17
    if args.max_length is None:
        args.max_length = 3650 if profile else 4096
    if args.lr is None:
        args.lr = {"sft": 1e-4, "dpo": 4e-5, "grpo": 5e-6}[args.method]


def train(args):
    defaults(args)
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite {args.out}")
    if not args.model.is_dir() or (args.adapter and not args.adapter.is_dir()):
        raise ValueError("--model and optional --adapter must be local directories")
    for key in (
        "lr",
        "rank",
        "batch",
        "epochs",
        "max_length",
        "max_new_tokens",
        "temperature",
        "edit_weight",
        "beta",
        "timeout",
    ):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"--{key.replace('_', '-')} must be positive and finite")
    if args.samples < 2 or not math.isfinite(args.copy_penalty) or args.copy_penalty < 0:
        raise ValueError("Use --samples >= 2 and a finite, nonnegative --copy-penalty")
    rows, tasks = _read_training(args)
    if args.profile == "coder-3b":
        if args.rank != 16 or args.epochs != 1:
            raise ValueError("coder-3b requires rank 16 and one epoch")
        if args.method != "dpo" and any(row["kind"] != "repair" for row in rows):
            raise ValueError("coder-3b SFT and GRPO use repair states")
        if len(rows) % args.batch:
            raise ValueError("coder-3b expects full optimizer batches")
    try:
        from .engine import run
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional training dependencies with pip install '.[train]'"
        ) from exc
    return run(args, rows, tasks)
