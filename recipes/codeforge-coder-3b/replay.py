"""Move only allowlisted records between the inference machine and trusted judge."""

import argparse
import hashlib
import itertools
import json
import math
import re
from pathlib import Path

from codeforge.io import (
    RETRY_STRATEGIES,
    case_digest,
    check_trials,
    digest,
    dump,
    load_tasks,
    read_jsonl,
    validate,
)
from codeforge.pipeline import eligible
from codeforge.protocol import feedback_fingerprint, manifest, sidecar


def problems(catalog):
    """Do not send expected answers, tests or arbitrary source metadata to the model."""
    return [{k: t[k] for k in ("id", "split", "problem")} for t in catalog]


def checked_first(catalog, rows, trials):
    """Every catalog task must have one frozen verdict per trial before a replay."""
    tasks = {r["id"]: r for r in catalog}
    hashes = {k: case_digest(v) for k, v in tasks.items()}
    if len(rows) != len(tasks) * trials:
        raise ValueError("Expected a complete grid of first attempts")
    for r in validate(rows):
        t = tasks.get(r["id"])
        if (
            not t
            or r["trial"] >= trials
            or r.get("repair") is not None
            or r.get("cases_sha256") != hashes[r["id"]]
            or r["problem"] != t["problem"]
            or r["split"] != t["split"]
        ):
            raise ValueError("Mismatched task, cases, trial or pre-existing repair")
    return rows


def failures(catalog, rows, trials):
    result = []
    for row in checked_first(catalog, rows, trials):
        first = row["first"]
        if eligible(first):
            if not first["feedback"].strip():
                raise ValueError("An observable failure must have public feedback")
            result.append(
                dict(
                    id=row["id"],
                    split=row["split"],
                    problem=row["problem"],
                    trial=row["trial"],
                    code=first["code"],
                    feedback=first["feedback"],
                )
            )
    return result


def check_part(records, expected, trial, stage, budget):
    keys = set()
    for r in records:
        if (
            not isinstance(r.get("id"), str)
            or type(r.get("trial")) is not int
            or r["trial"] != trial
            or r["id"] in keys
            or not isinstance(r.get(stage), str)
            or type(r.get("tokens_out")) is not int
            or not 1 <= r["tokens_out"] <= budget
            or r.get("stop") not in {"fence", "eos", "invalid", "length"}
            or (r["stop"] in ("invalid", "length")) != (not r[stage].strip())
            or (r["stop"] == "length" and r["tokens_out"] != budget)
        ):
            raise ValueError(f"Invalid {stage} prediction in trial {trial}")
        keys.add(r["id"])
    if keys != expected:
        raise ValueError(f"Missing or surplus {stage} prediction in trial {trial}")


def combine(directory, inputs, stage):
    config = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if (
        config["stage"] != stage
        or config["input_sha256"] != digest(inputs)
        or type(config["trials"]) is not int
        or not 1 <= config["trials"] <= 100
    ):
        raise ValueError("Prediction metadata disagrees with supplied inputs")
    if stage == "first":
        check_trials([dict(r, trial=0) for r in inputs])
    else:
        check_trials(inputs)
        if any(r["trial"] >= config["trials"] for r in inputs):
            raise ValueError("Repair trial exceeds configured count")
    result = []
    for i in range(config["trials"]):
        expected = {r["id"] for r in inputs if stage == "first" or r["trial"] == i}
        path = directory / f"{i:02}.jsonl"
        marker = path.with_suffix(".sha256")
        # Older runs predate the per-trial digests. Current exports must include them.
        require_marker = "base_files_sha256" in config or marker.exists()
        if require_marker and (
            not marker.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest()
            != marker.read_text(encoding="ascii").strip()
        ):
            raise ValueError(f"Missing or mismatched checksum in trial {i}")
        records = read_jsonl(path)
        check_part(records, expected, i, stage, config["budget"])
        result.extend(
            {k: r[k] for k in ("id", "trial", stage, "tokens_out", "stop")} for r in records
        )
    if "strategy" in config:
        if stage != "repair" or config["strategy"] not in RETRY_STRATEGIES:
            raise ValueError("Unexpected batched retry strategy")
        for row in result:
            row["retry_strategy"] = config["strategy"]
    return result


def decoding_protocol(config, inputs):
    """Recover effective settings for new batched runs. Older exports remain unverified."""
    if "codeforge_version" not in config:
        return None
    required = {
        "stage",
        "trials",
        "temperature",
        "schedule",
        "effective_seed",
        "seed",
        "batch",
        "budget",
        "token_budget",
        "device",
        "dtype",
        "base_files_sha256",
        "dependencies",
    }
    if (
        not required.issubset(config)
        or not isinstance(config["dependencies"], dict)
        or not {"torch", "transformers"}.issubset(config["dependencies"])
        or config["stage"] not in ("first", "repair")
        or type(config["seed"]) is not int
        or type(config["effective_seed"]) is not int
        or type(config["temperature"]) not in (float, int)
    ):
        raise ValueError("Incomplete batched prediction settings")
    first = config["stage"] == "first"
    greedy = not first or config["trials"] == 1
    paired = "strategy" in config or "plan_sha256" in config
    if paired:
        if (
            first
            or config.get("strategy") not in RETRY_STRATEGIES
            or not isinstance(config.get("plan_sha256"), str)
            or not re.fullmatch("[a-f0-9]{64}", config["plan_sha256"])
            or not 0 <= config["temperature"] < 1e100
            or not math.isfinite(config["temperature"])
            or config["schedule"] != ("sample" if config["temperature"] else "greedy")
            or config["effective_seed"] != config["seed"]
        ):
            raise ValueError("Unexpected controlled retry schedule")
    elif (
        config.get("temperature") != (0.0 if greedy else 0.75)
        or config.get("schedule") != ("greedy" if greedy else "greedy-then-sample")
        or config.get("effective_seed") != (config.get("seed") if first else 95171)
    ):
        raise ValueError("Unexpected batched decoding schedule")
    batch = {
        k: config[k]
        for k in (
            "trials",
            "batch",
            "token_budget",
            "device",
            "dtype",
            "base_files_sha256",
            "schedule",
        )
    }
    batch.update({k: config["dependencies"][k] for k in ("torch", "transformers")})
    if paired:
        batch["plan_sha256"] = config["plan_sha256"]
    if "teacher" in config:
        if (
            config["teacher"] != "coder-7b-teacher"
            or not first
            or config.get("adapter_sha256") is not None
        ):
            raise ValueError("Invalid teacher prediction settings")
        from predict import check_teacher_requests

        check_teacher_requests(inputs, False, False)
    if "reference" in config:
        if (
            config["reference"] != "coder-7b-reference"
            or "teacher" in config
            or paired
            or config.get("adapter_config_sha256", "") is not None
            or config.get("adapter_sha256", "") is not None
            or config.get("input_sha256") != digest(inputs)
        ):
            raise ValueError("Invalid 7B reference settings")
        from predict import check_reference_requests

        check_reference_requests(inputs, repair=not first, trials=config["trials"])
    decode = dict(
        profile=config.get("reference", config.get("teacher", "coder-3b")),
        temperature=config["temperature"],
        seed=config["effective_seed"],
        max_new_tokens=config["budget"],
        version=config["codeforge_version"],
        batch=batch,
    )
    # An explicit null denotes the bare base. Preserve unknown identity on older inputs.
    fields = ("adapter_config_sha256", "adapter_sha256")
    if any(k in config for k in fields):
        if not all(k in config for k in fields):
            raise ValueError("Incomplete batched adapter fingerprints")
        hashes = dict(config=config[fields[0]], weights=config[fields[1]])
        if all(v is None for v in hashes.values()):
            decode["lora"] = None
        elif all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values()):
            decode["lora"] = hashes
        else:
            raise ValueError("Invalid batched adapter fingerprints")
    return dict(
        first_decode=decode if first else None,
        first_judge=None,
        retry_decode=None if first else decode,
        retry_judge=None,
        strategy="none" if first else config.get("strategy", "repair"),
        conditioned_on=None if first else feedback_fingerprint(inputs),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("problems", "failures", "combine"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        if name == "combine":
            p.add_argument("--predictions", type=Path, required=True)
            p.add_argument("--inputs", type=Path, required=True, help="The exact GPU input JSONL")
            p.add_argument("--stage", choices=("first", "repair"), required=True)
        else:
            p.add_argument("--tasks", type=Path, required=True)
            if name == "failures":
                p.add_argument("--first", type=Path, nargs="+", required=True)
                p.add_argument("--trials", type=int, default=9)
    args = parser.parse_args()
    protocol = None
    if args.action == "problems":
        rows = problems(load_tasks(args.tasks))
    elif args.action == "failures":
        records = list(itertools.chain.from_iterable(read_jsonl(f) for f in args.first))
        rows = failures(load_tasks(args.tasks), records, args.trials)
    else:
        inputs = read_jsonl(args.inputs)
        rows = combine(args.predictions, inputs, args.stage)
        config = json.loads((args.predictions / "run.json").read_text(encoding="utf-8"))
        protocol = decoding_protocol(config, inputs)
        if sidecar(args.out).exists():
            raise FileExistsError(sidecar(args.out))
    dump(args.out, rows, lines=True)
    if protocol:
        dump(sidecar(args.out), manifest(args.out, protocol))
    print(json.dumps({"rows": len(rows), "input_digest": digest(rows)}))


if __name__ == "__main__":
    main()
