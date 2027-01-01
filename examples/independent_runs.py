"""Validate a matched group of experiment configs, then train independent adapters."""

import json
import tempfile
from pathlib import Path

from codeforge.experiment import experiment
from codeforge.io import dump


def training_arguments(parser, batch):
    parser.add_argument(
        "--profile", choices=("default", "plain", "fenced", "coder-3b"), default="default"
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--batch", type=int, default=batch, help="Global training rows per update")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[17],
        help="Run each condition once per training seed",
    )
    parser.add_argument("--devices", type=int, default=1, help="Local worker count for each fit")
    parser.add_argument(
        "--micro-batch-tokens", type=int, help="Padded token budget per worker group"
    )
    parser.add_argument("--checkpoint-every", type=int, help="Save optimizer state every N updates")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Require deterministic operations in every training stage",
    )
    parser.add_argument(
        "--check-tokens", action="store_true", help="Tokenize every plan during a dry run"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--resume", action="store_true")


def stage_options(args):
    settings = {}
    if args.devices != 1:
        settings["devices"] = args.devices
    if getattr(args, "deterministic", False):
        settings["deterministic"] = True
    for key in ("micro_batch_tokens", "checkpoint_every"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    return settings


def train_many(args, configs, check_training):
    if args.check_tokens and not args.dry_run:
        raise ValueError("--check-tokens requires --dry-run")
    budgets = {}
    task_counts = {}
    if not configs:
        raise ValueError("No training configurations")
    # Reject malformed input before training the first arm. Dry runs leave no files.
    with tempfile.TemporaryDirectory() as tmp:
        fingerprints = {}
        for name, config in configs.items():
            path = Path(tmp) / (name + ".json")
            dump(path, config)
            try:
                plan = experiment(path, dry_run=True, until="train", check_tokens=args.check_tokens)
            except ValueError as exc:
                raise ValueError(f"Run {name} — {exc}") from exc
            if args.check_tokens:
                budgets[name] = plan["token_budgets"]
            fingerprints[name] = plan["fingerprint"]
            task_counts[name] = plan["tasks"]["train"]
    if args.dry_run:
        return {
            "training_runs": list(configs),
            **(
                {"training_tasks": next(iter(task_counts.values()))}
                if len(set(task_counts.values())) == 1
                else {"training_tasks_by_run": task_counts}
            ),
            **({"token_budgets": budgets} if args.check_tokens else {}),
        }
    root = args.out
    if args.resume:
        prior = json.loads((root / "plan.json").read_text(encoding="utf-8"))
        if prior != fingerprints:
            raise ValueError("Cannot resume after changing the inputs, seeds or settings")
    else:
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        dump(root / "plan.json", fingerprints)
    for name, config in configs.items():
        path = root / (name + ".json")
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != config:
                raise ValueError(f"Unexpected change to {path}")
        else:
            dump(path, config)
        resume = args.resume and (root / name / "run.json").is_file()
        experiment(path, resume=resume, until="train")
        recorded = json.loads((root / name / "run.json").read_text(encoding="utf-8"))
        if recorded["fingerprint"] != fingerprints[name]:
            raise ValueError(f"Training inputs changed during {name}")
    return check_training(root, configs)
