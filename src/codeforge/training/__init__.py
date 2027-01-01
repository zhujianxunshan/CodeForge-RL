"""Small local LoRA trainers. The base CLI needs no ML dependencies."""

import math
from copy import copy
from pathlib import Path

from .. import coder
from . import retention, token_guard

SFT_CONTEXTS = ("repair", "problem", "balanced")
PREFERENCE_LOSSES = ("dpo", "rpo", "simpo", "dpop")


def preference_settings(
    loss,
    alpha=None,
    gamma=None,
    anchor=None,
    dpop_lambda=None,
    guard=None,
    reference_batching=None,
    epochs=1,
    paired_negatives=None,
    replay=None,
):
    """Validate objective-specific settings for both config and direct CLI runs."""
    if replay is not None and (
        loss != "rpo" or anchor is not None or guard is not None or alpha == 0
    ):
        raise ValueError(
            "rpo_replay needs RPO with positive alpha and no rpo_anchor or token guard"
        )
    if paired_negatives is not None and (
        paired_negatives not in ("mean", "joint")
        or loss not in ("dpo", "rpo")
        or guard is not None
        or anchor == "problem"
    ):
        raise ValueError(
            "paired_negatives requires mean or joint with DPO or pair RPO and no token guard"
        )
    if reference_batching is not None:
        if reference_batching not in ("global", "optimizer") or loss == "simpo":
            raise ValueError("reference_batching needs global or optimizer for DPO, RPO or DPOP")
        if reference_batching == "optimizer" and epochs != 1:
            raise ValueError("Optimizer reference_batching requires a single epoch")
    if loss not in PREFERENCE_LOSSES:
        raise ValueError("Unknown preference loss")
    if guard is not None and (
        loss != "rpo" or guard not in token_guard.MODES or anchor == "problem" or alpha == 0
    ):
        raise ValueError(
            "rpo_token_guard requires edits, shifted or all, with pair RPO and positive alpha"
        )
    if anchor is not None:
        if loss != "rpo" or anchor not in ("pair", "problem"):
            raise ValueError("rpo_anchor requires RPO and either pair or problem")
        if anchor == "problem" and alpha == 0:
            raise ValueError("A problem-only RPO anchor needs nonzero rpo_alpha")
    for key, value, required in (
        ("rpo_alpha", alpha, "rpo"),
        ("simpo_gamma", gamma, "simpo"),
        ("dpop_lambda", dpop_lambda, "dpop"),
    ):
        if value is None:
            continue
        if loss != required:
            raise ValueError(f"{key} requires preference_loss={required}")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")


def sft_prompts(rows, context):
    """Compare prompts on one fixed pool of repairs. Never relabel the source records."""
    if context is None:
        return rows
    if context not in SFT_CONTEXTS or any(r["kind"] != "repair" for r in rows):
        raise ValueError("SFT context comparisons need only repair records")
    if context == "repair":
        return rows
    if context == "balanced":
        from codeforge.io import digest

        # Group by task, sort records within tasks, then alternate across the whole list.
        # Both overall and within-task counts differ by at most one, independent of seed.
        order = sorted(range(len(rows)), key=lambda i: (digest(rows[i]["id"]), digest(rows[i])))
        problem_only = set(order[::2])
    else:
        problem_only = set(range(len(rows)))
    return [
        {**{k: row[k] for k in ("id", "split", "problem", "target")}, "kind": "first"}
        if i in problem_only
        else row
        for i, row in enumerate(rows)
    ]


def add_arguments(parser):
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check token lengths and training budgets without loading model weights or writing an adapter",
    )
    parser.add_argument(
        "--profile",
        choices=coder.PROFILES,
        default="default",
        help="Prompt and training profile. Use plain for a model without a chat template",
    )
    parser.add_argument("--method", required=True, choices=["sft", "dpo", "grpo"])
    parser.add_argument(
        "--model", type=Path, required=True, help="Local Transformers causal model directory"
    )
    parser.add_argument("--adapter", type=Path, help="Continue a local LoRA adapter")
    parser.add_argument(
        "--data", type=Path, required=True, help="Training JSONL from build-data or import-training"
    )
    parser.add_argument("--out", type=Path, required=True, help="New PEFT adapter directory")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument(
        "--devices",
        type=int,
        default=1,
        help="Local SFT or preference replicas. Batch is global across devices",
    )
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank for a new adapter")
    parser.add_argument("--seed", type=int, help="Default 17, or 43 for coder-3b DPO")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Require deterministic PyTorch operations. On CUDA set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launch",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--batch", type=int, help="Rows per optimizer batch (default 1, profile-specific)"
    )
    parser.add_argument(
        "--micro-batch-tokens",
        type=int,
        help="Group SFT or pair rows within an optimizer batch up to this padded token budget",
    )
    parser.add_argument("--lr", type=float, help="Default SFT 1e-4, DPO 4e-5, GRPO 5e-6")
    parser.add_argument(
        "--max-length", type=int, help="Prompt and answer token limit (default 4096)"
    )
    parser.add_argument(
        "--sft-loss",
        choices=retention.LOSSES,
        help="Cross-entropy (ce, default) or dynamic fine-tuning (dft)",
    )
    parser.add_argument(
        "--first-kl",
        type=float,
        help="SFT weight for matching frozen base distributions on first answers",
    )
    parser.add_argument(
        "--first-kl-tokens", type=int, help="Positions per first answer for KL (default 16)"
    )
    parser.add_argument(
        "--first-kl-mode",
        choices=retention.POSITIONS,
        help="KL positions at the start (prefix, default) or spaced across the answer (uniform)",
    )
    parser.add_argument(
        "--edit-weight", type=float, help="SFT edit weight (4 or 1 with --sft-context)"
    )
    parser.add_argument(
        "--sft-context",
        choices=SFT_CONTEXTS,
        help="Ablate the prompt on fixed repair targets with uniform cross-entropy",
    )
    parser.add_argument(
        "--copy-penalty", type=float, help="SFT copy penalty (0.02 or 0 with --sft-context)"
    )
    parser.add_argument(
        "--preference-loss", choices=PREFERENCE_LOSSES, help="Pair loss for --method dpo"
    )
    parser.add_argument(
        "--paired-negatives",
        choices=("mean", "joint"),
        help="Use two incorrect programs per target. Average the two losses or contrast both together",
    )
    parser.add_argument(
        "--reference-batching",
        choices=("global", "optimizer"),
        help="Score the frozen parent globally (default), or match each optimizer batch in a one-epoch fit",
    )
    parser.add_argument("--beta", type=float, help="Scale (DPO/RPO/DPOP 0.1, SimPO 2)")
    parser.add_argument(
        "--rpo-anchor",
        choices=("pair", "problem"),
        help="Condition the RPO chosen-answer term on the pair prompt or just the problem",
    )
    parser.add_argument(
        "--rpo-replay",
        type=Path,
        help="Replace the RPO supervised term with one aligned, train-only SFT row per preference row",
    )
    parser.add_argument(
        "--rpo-token-guard",
        choices=token_guard.MODES,
        help="Experimental pair RPO penalty at edit starts, shifted positions or all chosen tokens",
    )
    parser.add_argument("--rpo-alpha", type=float, help="RPO chosen answer NLL weight (0.2)")
    parser.add_argument("--simpo-gamma", type=float, help="SimPO margin after scaling (1)")
    parser.add_argument(
        "--dpop-lambda", type=float, help="DPO-Positive penalty inside the margin (5)"
    )
    group = parser.add_argument_group("GRPO")
    group.add_argument("--tasks", type=Path, help="Original tasks JSONL for isolated judging")
    group.add_argument(
        "--reward-dir",
        type=Path,
        help="New directory to exchange GRPO batches with a separate judge",
    )
    group.add_argument(
        "--reward-wait",
        type=float,
        help="Seconds to wait per batch with --reward-dir (default 1800)",
    )
    group.add_argument("--samples", type=int, default=6, help="Rollouts per prompt")
    group.add_argument("--max-new-tokens", type=int, default=768)
    group.add_argument("--temperature", type=float, default=0.8)
    group.add_argument("--image", default="python:3.12-alpine", help="Local Docker judge image")
    group.add_argument("--timeout", type=float, default=3.0, help="Seconds per test case")


def _read_training(args, *, score_split=None):
    from codeforge.io import case_digest, identities, load_tasks, read_jsonl

    exchange = getattr(args, "reward_dir", None)
    if exchange is not None:
        if args.method != "grpo" or args.tasks is not None:
            raise ValueError("Use --reward-dir only for GRPO on a trainer without --tasks")
        if args.reward_wait is None:
            args.reward_wait = 1800
        if not math.isfinite(args.reward_wait) or args.reward_wait <= 0:
            raise ValueError("--reward-wait must be positive and finite")
        if exchange.resolve() == args.out.resolve() or exchange.resolve().is_relative_to(
            args.out.resolve()
        ):
            raise ValueError("Keep reward files outside the exported adapter directory")
        if exchange.exists() or exchange.is_symlink():
            raise FileExistsError("Use a new --reward-dir for each run")
    elif getattr(args, "reward_wait", None) is not None:
        raise ValueError("--reward-wait requires --reward-dir")
    elif args.method == "grpo" and not args.tasks:
        raise ValueError("GRPO requires --tasks or --reward-dir and an isolated Docker judge")
    tasks = {r["id"]: r for r in load_tasks(args.tasks)} if args.tasks else {}
    rows = list(read_jsonl(args.data))
    split = "train" if score_split is None else score_split
    purpose = "Training" if score_split is None else "Scoring"
    if not rows:
        raise ValueError(f"{purpose} data is empty")
    paired = getattr(args, "paired_negatives", None) is not None
    if paired and (args.method != "dpo" or score_split is not None):
        raise ValueError("Use paired negatives only for DPO or RPO training")
    for i, row in enumerate(rows, 1):
        where = f"{purpose} row {i}"
        if "_rpo_replay" in row:
            raise ValueError(f"{where} contains the reserved _rpo_replay key")
        if not paired and "rejected_alt" in row:
            raise ValueError(
                f"{where} has rejected_alt. Train with --paired-negatives mean or joint"
            )
        if row.get("split") != split:
            raise ValueError(f"{where} must have split={split}")
        required = ["id", "problem"]
        if args.method != "grpo":
            required.append("target")
        if args.method == "dpo":
            row.setdefault("kind", "first")
            required.append("rejected")
            if paired:
                required.append("rejected_alt")
        else:
            row.setdefault("kind", "repair")
        if row["kind"] == "repair":
            required.extend(["code", "feedback"])
            if row.get("public_ok", False) is not False:
                raise ValueError(f"{where} cannot repair a public pass")
        elif row["kind"] != "first":
            raise ValueError(f"{where} has an unsupported prompt kind")
        for key in required:
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{where} requires a non-empty {key}")
        if args.method == "dpo" and row["target"].strip() == row["rejected"].strip():
            raise ValueError(f"{where} has identical DPO answers")
        if paired and row["rejected_alt"].strip() in (
            row["target"].strip(),
            row["rejected"].strip(),
        ):
            raise ValueError(f"{where} needs three distinct programs")
        if exchange is not None and not row.get("cases_sha256"):
            raise ValueError(f"{where} requires cases_sha256 for a separate judge")
        if args.tasks:
            task = tasks.get(row["id"])
            if not task or task["split"] != split or task["problem"] != row["problem"]:
                name = "training task" if score_split is None else f"{split} task"
                raise ValueError(f"{where} does not match a {name}")
            if row.get("cases_sha256") and row["cases_sha256"] != case_digest(task):
                raise ValueError(f"{where} does not match the {purpose.lower()} test cases")
    replay = getattr(args, "rpo_replay", None)
    if replay is not None:
        if (
            score_split is not None
            or args.method != "dpo"
            or getattr(args, "preference_loss", None) != "rpo"
        ):
            raise ValueError("Replay rows are for RPO training only")
        extra = copy(args)
        extra.method, extra.data, extra.rpo_replay = "sft", replay, None
        extra.paired_negatives, extra.rpo_anchor = None, None
        labels, _ = _read_training(extra)
        if len(labels) != len(rows):
            raise ValueError("rpo_replay needs exactly one SFT row per preference row")
        for row, label in zip(rows, labels):
            if "rejected" in label:
                raise ValueError("rpo_replay expects SFT rows without rejected answers")
            row["_rpo_replay"] = label
        identities([*rows, *labels])
    else:
        identities(rows)
    if getattr(args, "rpo_anchor", None) == "problem" and not any(
        r["kind"] == "repair" for r in rows
    ):
        raise ValueError("Problem-only RPO supervision requires at least one repair prompt")
    if getattr(args, "sft_context", None) is not None:
        if args.method != "sft" or any(r["kind"] != "repair" for r in rows):
            raise ValueError("--sft-context requires SFT on repair records only")
        if args.edit_weight != 1 or args.copy_penalty != 0:
            raise ValueError("Use --edit-weight 1 --copy-penalty 0 for matched SFT contexts")
    if getattr(args, "first_kl", None) is not None and not any(
        row["kind"] == "first" for row in rows
    ):
        raise ValueError("First-answer KL needs at least one first-answer training row")
    return rows, tasks


def defaults(args):
    retention.settings(
        args.method,
        getattr(args, "sft_loss", None),
        getattr(args, "first_kl", None),
        getattr(args, "first_kl_tokens", None),
        getattr(args, "first_kl_mode", None),
        adapter=getattr(args, "adapter", None),
        context=getattr(args, "sft_context", None),
    )
    if getattr(args, "first_kl", None) is not None:
        args.first_kl_mode = getattr(args, "first_kl_mode", None) or "prefix"
        args.first_kl_tokens = getattr(args, "first_kl_tokens", None) or retention.DEFAULT_COUNT
    profile = args.profile == "coder-3b"
    args.micro_batch_tokens = getattr(args, "micro_batch_tokens", None)
    if args.micro_batch_tokens is not None and (
        args.method == "grpo"
        or type(args.micro_batch_tokens) is not int
        or args.micro_batch_tokens < 1
    ):
        raise ValueError("--micro-batch-tokens needs a positive budget and SFT or DPO")
    if args.method == "dpo":
        args.preference_loss = getattr(args, "preference_loss", None) or "dpo"
        preference_settings(
            args.preference_loss,
            getattr(args, "rpo_alpha", None),
            getattr(args, "simpo_gamma", None),
            getattr(args, "rpo_anchor", None),
            getattr(args, "dpop_lambda", None),
            getattr(args, "rpo_token_guard", None),
            getattr(args, "reference_batching", None),
            getattr(args, "epochs", 1),
            getattr(args, "paired_negatives", None),
            getattr(args, "rpo_replay", None),
        )
        if args.preference_loss == "rpo" and getattr(args, "rpo_alpha", None) is None:
            args.rpo_alpha = 0.2
        if args.preference_loss == "simpo" and getattr(args, "simpo_gamma", None) is None:
            args.simpo_gamma = 1.0
        if args.preference_loss == "dpop" and getattr(args, "dpop_lambda", None) is None:
            args.dpop_lambda = 5.0
    elif any(
        getattr(args, k, None) is not None
        for k in (
            "preference_loss",
            "rpo_alpha",
            "simpo_gamma",
            "rpo_anchor",
            "rpo_replay",
            "dpop_lambda",
            "rpo_token_guard",
            "reference_batching",
            "paired_negatives",
        )
    ):
        raise ValueError("Preference options require --method dpo")
    if getattr(args, "beta", None) is None:
        args.beta = 2.0 if getattr(args, "preference_loss", None) == "simpo" else 0.1
    if getattr(args, "edit_weight", None) is None:
        args.edit_weight = 1.0 if getattr(args, "sft_context", None) else 4.0
    if getattr(args, "copy_penalty", None) is None:
        args.copy_penalty = 0.0 if getattr(args, "sft_context", None) else 0.02
    if args.batch is None:
        args.batch = {"sft": 32, "grpo": 6, "dpo": 16}[args.method] if profile else 1
    args.devices = getattr(args, "devices", 1)
    if (
        type(args.devices) is not int
        or args.devices < 1
        or (args.devices > 1 and (args.method == "grpo" or args.batch < args.devices))
    ):
        raise ValueError("Use positive --devices up to the global batch size for SFT or DPO")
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
        if args.method == "grpo" and any(row["kind"] != "repair" for row in rows):
            raise ValueError("coder-3b GRPO uses repair states")
        if len(rows) % args.batch:
            raise ValueError("coder-3b expects full optimizer batches")
    try:
        from .engine import run
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional training dependencies with pip install '.[train]'"
        ) from exc
    if getattr(args, "dry_run", False):
        from .preview import plan

        return plan(args, rows)
    if args.devices > 1:
        from .parallel import launch

        return launch(args, rows, tasks)
    return run(args, rows, tasks)
