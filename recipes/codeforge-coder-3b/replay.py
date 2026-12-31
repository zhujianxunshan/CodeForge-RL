"""Move only allowlisted records between the inference machine and trusted judge."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from codeforge.io import case_digest, check_trials, digest, dump, load_tasks, read_jsonl, validate
from codeforge.pipeline import eligible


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
    return result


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
    if args.action == "problems":
        rows = problems(load_tasks(args.tasks))
    elif args.action == "failures":
        records = list(itertools.chain.from_iterable(read_jsonl(f) for f in args.first))
        rows = failures(load_tasks(args.tasks), records, args.trials)
    else:
        rows = combine(args.predictions, read_jsonl(args.inputs), args.stage)
    dump(args.out, rows, lines=True)
    print(json.dumps({"rows": len(rows), "input_digest": digest(rows)}))


if __name__ == "__main__":
    main()
