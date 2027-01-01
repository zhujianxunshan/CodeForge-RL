"""Fit two SFT controls, then continue with RPO while sharing the broad parent."""

import argparse
import json
from pathlib import Path

from independent_runs import stage_options, train_many, training_arguments

from codeforge.io import digest, identities, read_jsonl
from codeforge.protocol import file_hash


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs(folder):
    log = _load(folder / "audit.json")
    keys = {"narrow", "broad", "original"}
    if log["pair_replacements"]:
        keys.add("spread")
    if keys != set(log["outputs"]):
        raise ValueError("Expected the files from balance_task_coverage.py")
    data = {}
    for k in sorted(keys):
        rows = read_jsonl(folder / (k + ".jsonl"))
        record = log["outputs"][k]
        if digest(rows) != record["sha256"] or len(rows) != record["rows"]:
            raise ValueError(f"Changed {k} examples")
        data[k] = rows
    identities([r for rows in data.values() for r in rows])
    if any(r["split"] != "train" for rows in data.values() for r in rows):
        raise ValueError("Use only training rows")
    old, new = data["narrow"], data["broad"]
    n = len(old) - log["additional_slots"]
    cut = n + log["retained_seen"]
    if (
        len(old) != len(new)
        or not 0 < n < cut < len(old)
        or old[:cut] != new[:cut]
        or any(r["kind"] != "repair" for r in old[:n])
        or any(r["kind"] != "first" for r in old[n:] + new[n:])
    ):
        raise ValueError("Mismatched SFT budgets or shared references")
    seen = {r["id"] for r in old[:n] + data["original"]}
    if (
        {r["id"] for r in old} - seen
        or any(r["id"] in seen for r in new[cut:])
        or len({r["id"] for r in new[n:]}) != len(new) - n
        or len(new) - cut != log["new_tasks"]
    ):
        raise ValueError("Task coverage differs from the declared comparison")
    if log["by_source"] and any(
        x["id"].split("/")[0] != y["id"].split("/")[0] for x, y in zip(old, new)
    ):
        raise ValueError("Unmatched source")
    if "spread" in data:
        base, spread = data["original"], data["spread"]
        changed = [r for original, r in zip(base, spread) if original != r]
        allowed = {r["id"]: r for r in new[cut:]}
        if (
            len(base) != len(spread)
            or len(changed) != log["pair_replacements"]
            or len({r["id"] for r in changed}) != len(changed)
            or {r["id"] for r in base} - {r["id"] for r in spread}
            or any(
                r["id"] not in allowed
                or r != dict(allowed[r["id"]], rejected=r.get("rejected"))
                or not r.get("rejected")
                for r in changed
            )
        ):
            raise ValueError("Invalid replacement or dropped original task")
    return log


def parent_dir(root, arm, seed):
    if arm == "spread":
        arm = "broad"
    return root / (arm + str(seed)) / "train-sft" / "adapter"


def plans(args):
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Use distinct training seeds")
    files = inputs(args.data)["outputs"]
    arms = ["narrow", "broad"]
    if args.parents and "spread" in files:
        arms.append("spread")
    for seed in args.seeds:
        for arm in arms:
            name = arm + str(seed)
            cfg = dict(
                version=1,
                mode="live",
                model=str(args.model.resolve()),
                profile=args.profile,
                device=args.device,
                output=str((args.out / name).resolve()),
            )
            if args.tasks:
                cfg["tasks"] = str(args.tasks.resolve())
            if args.parents:
                parent = parent_dir(args.parents, arm, seed)
                key = "broad" if arm == "spread" else arm
                training = _load(parent / "training.json")
                if (
                    training["method"] != "sft"
                    or training["options"]["seed"] != seed
                    or training["normalized_rows_sha256"] != files[key]["sha256"]
                    or file_hash(parent / "adapter_model.safetensors") != training["adapter_sha256"]
                ):
                    raise ValueError("Wrong SFT parent, data, seed or weights")
                cfg["starting_adapter"] = str(parent.resolve())
                group = "spread" if arm == "spread" else "original"
                step = dict(
                    method="dpo",
                    lr=4e-5,
                    preference_loss="rpo",
                    beta=0.1,
                    rpo_alpha=0.2,
                    rpo_anchor="pair",
                )
                batch = 16 if args.batch is None else args.batch
            else:
                group = arm
                step = dict(method="sft", lr=1e-4, rank=16, edit_weight=4, copy_penalty=0.02)
                batch = 32 if args.batch is None else args.batch
            if batch < 1 or files[group]["rows"] % batch:
                raise ValueError(f"Use a complete batch size for {group}")
            data = str((args.data / (group + ".jsonl")).resolve())
            cfg["stages"] = [dict(step, data=data, seed=seed, batch=batch, **stage_options(args))]
            yield name, cfg


def check_training(root, configs):
    reference = {}
    tokens = {}
    results = {}
    for name, cfg in configs.items():
        (step,) = cfg["stages"]
        method = step["method"]
        adapter = root / name / ("train-" + method) / "adapter"
        record = _load(adapter / "training.json")
        parent = cfg.get("starting_adapter")
        expected = file_hash(Path(parent) / "adapter_model.safetensors") if parent else None
        options = record["options"]
        control = (
            record["dependencies"],
            record["dtype"],
            record["rows"],
            record["steps"],
            [r["lr"] for r in record["history"]],
            {k: v for k, v in options.items() if k != "seed"},
        )
        source = step["data"]
        signature = record["target_tokens_sha256" if method == "sft" else "pair_tokens_sha256"]
        if (
            record["method"] != method
            or record["parent_adapter_sha256"] != expected
            or record["adapter_sha256"] != file_hash(adapter / "adapter_model.safetensors")
            or record["normalized_rows_sha256"] != digest(read_jsonl(source))
            or any(options.get(k) != v for k, v in step.items() if k not in ("data", "method"))
            or record["steps"] != len(record["history"])
            or tokens.setdefault(source, signature) != signature
            or reference.setdefault(method, control) != control
        ):
            raise ValueError(f"Training evidence differs for {name}")
        results[name] = {
            k: record[k] for k in ("adapter_sha256", "parent_adapter_sha256", "rows", "steps")
        }
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "model", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--tasks", type=Path)
    p.add_argument("--parents", type=Path, help="Previous SFT output directory. Enables RPO.")
    training_arguments(p, None)
    args = p.parse_args()
    print(json.dumps(train_many(args, dict(plans(args)), check_training), indent=2))


if __name__ == "__main__":
    main()
