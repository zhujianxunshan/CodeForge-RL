"""Train three independent SFT prompt variants on one file of successful repairs."""

import argparse
import json
from pathlib import Path

from independent_runs import train_many

from codeforge.protocol import file_hash
from codeforge.training import SFT_CONTEXTS


def plans(args):
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Training seeds must be distinct")
    common = dict(
        version=1,
        mode="live",
        model=str(args.model.resolve()),
        device=args.device,
        profile=args.profile,
    )
    if args.tasks:
        common["tasks"] = str(args.tasks.resolve())
    for seed in args.seeds:
        for arm in SFT_CONTEXTS:
            name = arm + str(seed)
            stage = dict(
                method="sft",
                data=str(args.data.resolve()),
                seed=seed,
                sft_context=arm,
                batch=args.batch,
                lr=1e-4,
                edit_weight=1,
                copy_penalty=0,
            )
            yield name, dict(common, output=str((args.out / name).resolve()), stages=[stage])


def check_training(folder, settings):
    """Compare the actual logged training targets, objective and optimizer schedule."""
    shared = None
    assignments = {}
    result = {}
    for name, cfg in settings.items():
        adapter = folder / name / "train-sft/adapter"
        log = json.loads((adapter / "training.json").read_text(encoding="utf-8"))
        options = log["options"]
        arm = cfg["stages"][0]["sft_context"]
        n = log["rows"]
        first = {"repair": 0, "problem": n, "balanced": (n + 1) // 2}[arm]
        kinds = {k: v for k, v in (("first", first), ("repair", n - first)) if v}
        key = (
            log["normalized_rows_sha256"],
            log["target_sha256"],
            log["target_tokens_sha256"],
            log["supervised_tokens"],
            log["rows"],
            log["steps"],
            log["dtype"],
            log["dependencies"],
            [step["lr"] for step in log["history"]],
            {k: v for k, v in options.items() if k not in ("sft_context", "seed")},
        )
        if shared is None:
            shared = key
        if (
            key != shared
            or log["method"] != "sft"
            or log["parent_adapter_sha256"] is not None
            or log["kinds"] != {"repair": log["rows"]}
            or log["prompt_kinds"] != kinds
            or log["steps"] != len(log["history"])
            or options["batch"] != cfg["stages"][0]["batch"]
            or options["sft_context"] != arm
            or options["seed"] != cfg["stages"][0]["seed"]
            or options["edit_weight"] != 1
            or options["copy_penalty"] != 0
            or log["adapter_sha256"] != file_hash(adapter / "adapter_model.safetensors")
            or assignments.setdefault(arm, log["prompt_assignment_sha256"])
            != log["prompt_assignment_sha256"]
        ):
            raise ValueError(f"Inconsistent training evidence for {name}")
        result[name] = {
            k: log[k] for k in ("prompt_kinds", "input_tokens", "supervised_tokens", "steps")
        }
    return result


def run(args):
    configs = dict(plans(args))
    return train_many(args, configs, check_training)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="Local base model")
    p.add_argument("--data", type=Path, required=True, help="Repair-only SFT file")
    p.add_argument("--tasks", type=Path, help="Optional local training catalog for input checks")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", choices=("default", "plain", "coder-3b"), default="default")
    p.add_argument("--batch", type=int, default=32, help="Training rows per optimizer update")
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--seeds", type=int, nargs="+", default=[17], help="Three runs for every seed")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--resume", action="store_true")
    print(json.dumps(run(p.parse_args()), indent=2))


if __name__ == "__main__":
    main()
