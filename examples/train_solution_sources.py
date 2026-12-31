"""Fit SFT and RPO on three aligned sets of verified programs."""

import argparse
import json
from pathlib import Path

from independent_runs import stage_options, train_many, training_arguments

from codeforge.io import digest, identities, read_jsonl
from codeforge.protocol import file_hash

ARMS = ("repair", "relabel", "fresh")


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_inputs(folder, pairs):
    """Verify both the data artifacts and the per-position controls."""
    audit = _load(folder / "audit.json")
    if not isinstance(audit, dict) or not isinstance(audit.get("digests"), dict):
        raise ValueError("Expected the audit from match_solution_sources.py")
    pref = read_jsonl(pairs)
    if (
        not pref
        or digest(pref) != audit.get("preference_sha256")
        or len(pref) != audit.get("preference_rows")
        or any(x.get("kind") != "first" for x in pref)
    ):
        raise ValueError("Use the problem-only preference file reserved during matching")
    files = {}
    for arm in ARMS:
        rows = read_jsonl(folder / (arm + ".jsonl"))
        if len(rows) != audit.get("rows") or digest(rows) != audit["digests"].get(arm):
            raise ValueError(f"Unexpected change to {arm} inputs")
        files[arm] = rows
    identities(pref + sum(files.values(), []))
    changes = 0
    for a, b, c in zip(*(files[k] for k in ARMS)):
        if a.get("kind") != "repair":
            raise ValueError("The repair control needs original repair prompts")
        if a == b == c:
            continue
        first = {k: v for k, v in a.items() if k not in ("code", "feedback")}
        first["kind"] = "first"
        if first != b or b == c or dict(c, target=b.get("target")) != b:
            raise ValueError("The two mixed pools must use identical prompts")
        changes += 1
    if not changes or changes != audit.get("matched_rows"):
        raise ValueError("Unexpected number of matched positions")
    return audit


def plans(args):
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Use distinct training seeds")
    if args.pair_batch < 1:
        raise ValueError("Use a positive preference batch size")
    checked_inputs(args.data, args.pairs)
    for seed in args.seeds:
        for arm in ARMS:
            name = arm + str(seed)
            config = dict(
                version=1,
                mode="live",
                model=str(args.model.resolve()),
                profile=args.profile,
                device=args.device,
                output=str((args.out / name).resolve()),
                stages=[
                    dict(
                        method="sft",
                        data=str((args.data / (arm + ".jsonl")).resolve()),
                        seed=seed,
                        batch=args.batch,
                        lr=1e-4,
                        rank=16,
                        edit_weight=4,
                        copy_penalty=0.02,
                        **stage_options(args),
                    ),
                    dict(
                        method="dpo",
                        data=str(args.pairs.resolve()),
                        seed=seed,
                        batch=args.pair_batch,
                        lr=4e-5,
                        preference_loss="rpo",
                        beta=0.1,
                        rpo_alpha=0.2,
                        rpo_anchor="pair",
                        **stage_options(args),
                    ),
                ],
            )
            if args.tasks:
                config["tasks"] = str(args.tasks.resolve())
            yield name, config


def check_training(root, configs):
    reference = {}
    answer_digest = {}
    prompt_tokens = {}
    result = {}
    for name, cfg in configs.items():
        parent = None
        result[name] = {}
        for step in cfg["stages"]:
            method = step["method"]
            path = root / name / ("train-" + method) / "adapter"
            record = _load(path / "training.json")
            seed = step["seed"]
            options = record["options"]
            signature = (
                record["dependencies"],
                record["dtype"],
                record["rows"],
                record["steps"],
                [r["lr"] for r in record["history"]],
                record.get("pair_tokens_sha256"),
                {k: v for k, v in options.items() if k != "seed"},
            )
            if (
                record["method"] != method
                or record["parent_adapter_sha256"] != parent
                or file_hash(path / "adapter_model.safetensors") != record["adapter_sha256"]
                or record["normalized_rows_sha256"] != digest(read_jsonl(step["data"]))
                or any(options.get(k) != v for k, v in step.items() if k not in ("data", "method"))
                or record["steps"] != len(record["history"])
                or reference.setdefault(method, signature) != signature
            ):
                raise ValueError(f"Inconsistent {method} training evidence for {name}")
            if method == "sft":
                if name in ("repair" + str(seed), "relabel" + str(seed)):
                    answer = record["target_tokens_sha256"]
                    if answer_digest.setdefault(seed, answer) != answer:
                        raise ValueError("Removing error context changed a target")
                if name in ("relabel" + str(seed), "fresh" + str(seed)):
                    tokens = record["input_tokens"]
                    if prompt_tokens.setdefault(seed, tokens) != tokens:
                        raise ValueError("The mixed conditions used different prompt token counts")
            elif not record.get("pair_tokens_sha256"):
                raise ValueError("Missing preference token fingerprint")
            parent = record["adapter_sha256"]
            result[name][method] = {
                "steps": record["steps"],
                "rows": record["rows"],
                "adapter_sha256": parent,
            }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="Local base model")
    p.add_argument("--data", type=Path, required=True, help="Output of match_solution_sources.py")
    p.add_argument("--pairs", type=Path, required=True, help="Reserved verified first-answer pairs")
    p.add_argument("--pair-batch", type=int, default=16)
    p.add_argument("--tasks", type=Path, help="Optional training catalog for input checks")
    p.add_argument("--out", type=Path, required=True)
    training_arguments(p, 32)
    args = p.parse_args()
    print(json.dumps(train_many(args, dict(plans(args)), check_training), indent=2))


if __name__ == "__main__":
    main()
