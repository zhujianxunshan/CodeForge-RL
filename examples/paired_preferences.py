"""Compare three objectives or three prompt assignments from one frozen LoRA parent."""

import argparse
import json
from pathlib import Path

from independent_runs import train_many

from codeforge.io import digest, read_jsonl
from codeforge.protocol import file_hash


def datasets(args):
    if bool(args.mixed_data) != bool(args.public_data):
        raise ValueError("Pass both --mixed-data and --public-data for a context comparison")
    if args.anchor_study and not args.mixed_data:
        raise ValueError("The anchor study requires all three prompt files")
    if not args.mixed_data:
        return {name: args.data for name in ("dpo", "rpo", "simpo")}
    sources = {"dpo": args.data, "mixed": args.mixed_data, "public": args.public_data}
    shared, observed = None, {}
    for arm, path in sources.items():
        rows = read_jsonl(path)
        key = digest(
            [
                [r.get(k) for k in ("id", "split", "problem", "target", "rejected", "cases_sha256")]
                for r in rows
            ]
        )
        if shared is not None and shared != key:
            raise ValueError("All arms must use identical tasks and ordered answer pairs")
        shared = key
        observed[arm] = {}
        for i, row in enumerate(rows):
            if row.get("kind", "first") == "repair":
                if row.get("code") != row.get("rejected") or not row.get("feedback"):
                    raise ValueError(
                        "The repair prompt must contain the rejected program and feedback"
                    )
                observed[arm][i] = row["feedback"]
    mixed, public = observed["mixed"], observed["public"]
    if (
        observed["dpo"]
        or not mixed
        or len(mixed) != len(public) // 2
        or not mixed.items() <= public.items()
    ):
        raise ValueError("Build first, mixed and public contexts on at least two eligible pairs")
    if args.anchor_study:
        return {"solver": args.data, "mixed": args.mixed_data, "anchor": args.mixed_data}
    return sources


def plans(args):
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Training seeds must be distinct")
    sources = datasets(args)
    common = dict(
        version=1,
        mode="live",
        model=str(args.model.resolve()),
        starting_adapter=str(args.adapter.resolve()),
        profile=args.profile,
        device=args.device,
    )
    if args.tasks:
        common["tasks"] = str(args.tasks.resolve())
    for seed in args.seeds:
        for arm, path in sources.items():
            loss = arm if arm in ("simpo", "rpo") else "dpo"
            if args.anchor_study:
                loss = "rpo"
            stage = dict(
                method="dpo",
                preference_loss=loss,
                data=str(path.resolve()),
                seed=seed,
                batch=args.batch,
                beta=2.0 if loss == "simpo" else 0.1,
                lr=4e-5,
            )
            if args.micro_batch_tokens is not None:
                stage["micro_batch_tokens"] = args.micro_batch_tokens
            if loss == "rpo":
                stage["rpo_anchor"] = "problem" if arm == "anchor" else "pair"
                stage["rpo_alpha"] = 0.2
            elif loss == "simpo":
                stage["simpo_gamma"] = 1.0
            name = arm + str(seed)
            yield name, dict(common, output=str((args.out / name).resolve()), stages=[stage])


def check_training(root, configs):
    """Check parent and optimizer settings, as well as the tokenized comparisons."""
    shared, prompts, result = set(), {}, {}
    supervision = {}
    for name, cfg in configs.items():
        folder = root / name / "train-dpo/adapter"
        log = json.loads((folder / "training.json").read_text(encoding="utf-8"))
        stage = cfg["stages"][0]
        parent = Path(cfg["starting_adapter"]) / "adapter_model.safetensors"
        options = log["options"]
        shared.add(
            (
                log["parent_adapter_sha256"],
                log["response_pairs_sha256"],
                log["rows"],
                log["steps"],
                options["rank"],
                tuple(step["lr"] for step in log["history"]),
            )
        )
        if (
            log["method"] != "dpo"
            or any(options[k] != v for k, v in stage.items() if k not in ("method", "data"))
            or log["parent_adapter_sha256"] != file_hash(parent)
            or log["adapter_sha256"] != file_hash(folder / "adapter_model.safetensors")
            or prompts.setdefault(stage["data"], log["pair_tokens_sha256"])
            != log["pair_tokens_sha256"]
            or len(shared) != 1
        ):
            raise ValueError(f"Inconsistent training evidence for {name}")
        if stage["preference_loss"] == "rpo":
            extra = log["problem_supervision"]
            if extra["rows"] != (
                log["kinds"].get("repair", 0) if stage["rpo_anchor"] == "problem" else 0
            ):
                raise ValueError(f"Unexpected RPO supervision count for {name}")
            supervision[name] = log["chosen_prompt_sha256"]
        result[name] = {key: log[key] for key in ("preference_tokens", "kinds", "steps", "rows")}
        if stage["preference_loss"] == "rpo":
            result[name]["problem_supervision"] = extra
    for name, value in supervision.items():
        if name.startswith("anchor"):
            seed = name[len("anchor") :]
            if value != supervision["solver" + seed] or value == supervision["mixed" + seed]:
                raise ValueError("The chosen-answer contexts do not match the study design")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True, help="Shared local SFT adapter")
    p.add_argument("--data", type=Path, required=True, help="Original preference file")
    p.add_argument("--mixed-data", type=Path, help="Half of eligible pairs use repair prompts")
    p.add_argument("--public-data", type=Path, help="All eligible pairs use repair prompts")
    p.add_argument("--tasks", type=Path, help="Optional local training catalog for validation")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", choices=("default", "plain", "coder-3b"), default="default")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument(
        "--micro-batch-tokens", type=int, help="Padded token budget within each optimizer batch"
    )
    p.add_argument(
        "--anchor-study",
        action="store_true",
        help="Compare three RPO contexts, including problem-only chosen supervision",
    )
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = p.parse_args()
    print(json.dumps(train_many(args, dict(plans(args)), check_training), indent=2))


if __name__ == "__main__":
    main()
