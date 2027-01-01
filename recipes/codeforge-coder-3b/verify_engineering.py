"""Verify repeatability and multi-GPU inference records without downloading models."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SFT = (
    "earlier",
    "original",
    "default_a",
    "default_b",
    "deterministic_a",
    "deterministic_b",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(s):
    return isinstance(s, str) and bool(re.fullmatch("[a-f0-9]{64}", s))


def finite(n):
    return type(n) in (int, float) and 0 <= n < math.inf


def verify_pair(left, right, comparison, *, wrapper):
    """Recompute loss divergence and check that hashes agree with the reported equality flags."""
    a, b = left["loss"], right["loss"]
    check(len(a) == len(b) > 0 and all(finite(x) for x in a + b), "Bad loss trace")
    deltas = [abs(x - y) for x, y in zip(a, b)]
    first = next((i for i, delta in enumerate(deltas, 1) if delta), None)
    maximum = "max_abs_loss_change" if wrapper else "max_loss_difference"
    equal = "equal_files" if wrapper else "same_bytes"
    changed = "unequal_elements" if wrapper else "different_elements"
    count = comparison[changed]
    same = left["weights"] == right["weights"]
    check(
        comparison["first_loss_difference"] == first and comparison[maximum] == max(deltas),
        "Trace does not support the reported loss difference",
    )
    check(
        comparison[equal] is same
        and type(count) is int
        and 0 <= count <= 3686400
        and (not same or count == 0)
        and all(
            finite(comparison[k]) and (comparison[k] == 0) == (count == 0)
            for k in ("max_absolute", "relative_l2")
        ),
        "Inconsistent adapter evidence",
    )
    return {"identical_files": same, "first_loss_difference": first}


def training(root):
    base = root / "results/generic"
    reruns = read(base / "repeatability-check.json")
    public = read(base / "strictcli-check.json")
    earlier = read(root / "protocols/study-snapshots.json")["runs"]["p3sft17"]
    targets = root / "results/targets"
    sft = read(targets / "sft/training-counts.json")["p5srepair17"]
    rpo = read(targets / "rpo/training-counts.json")["p5rrepair17"]
    losses = read(targets / "sft/history.json")["history"]["p5srepair17"]
    runs = dict(reruns["timings_and_losses"])
    check(
        reruns["protocol_sha256"] == sha(base / "repeatability.md")
        and public["plan"] == sha(base / "strictcli.md")
        and public["revision"] in (base / "strictcli.md").read_text(encoding="utf-8")
        and reruns["training_digest"] == sft["data"]
        and reruns["training_rows"] == sft["rows"] == 1824
        and reruns["trainable"] == sft["trainable"] == 3686400
        and earlier["input_sha256"] == sft["input_sha256"]
        and set(runs) == set(SFT)
        and runs["original"]["loss"] == [row[0] for row in losses],
        "SFT study inputs changed",
    )
    for name, record in (("earlier", earlier), ("original", sft)):
        check(
            all(runs[name][key] == record[key] for key in ("weights", "steps", "seconds")),
            "Original SFT records changed",
        )
    for record in runs.values():
        check(
            len(record["loss"]) == record["steps"] == 57
            and digest(record["weights"])
            and type(record["seconds"]) is int
            and record["seconds"] > 0,
            "Invalid SFT measurements",
        )
    cli = public["fits"]
    check(set(cli) == {"sft", "rpo_a", "rpo_b"}, "Incomplete CLI check")
    for name, fit in cli.items():
        control = sft if name == "sft" else rpo
        settings = fit["settings"]
        check(
            fit["dependencies"] == reruns["dependencies"]
            and settings["deterministic"] is True
            and settings["cublas_workspace_config"] == ":4096:8"
            and settings["seed"] == 17
            and settings["micro_batch_tokens"] == 2560
            and fit["training"] == control["data"]
            and fit["parent"] == control["parent"]
            and fit["updates"] == control["steps"] == len(fit["loss"])
            and type(fit["elapsed"]) is int
            and fit["elapsed"] > 0
            and digest(fit["adapter"]),
            "Unexpected deterministic CLI run",
        )
        runs[name] = {"weights": fit["adapter"], "loss": fit["loss"]}
    check(
        cli["sft"]["settings"]
        == dict(reruns["settings"], deterministic=True, cublas_workspace_config=":4096:8")
        and cli["rpo_a"]["settings"] == cli["rpo_b"]["settings"]
        and rpo["parent"] == sft["weights"],
        "Different training settings or RPO parent",
    )
    pairs = [
        ("earlier", "original"),
        ("original", "default_a"),
        ("original", "default_b"),
        ("default_a", "default_b"),
        ("deterministic_a", "deterministic_b"),
        ("deterministic_a", "sft"),
        ("deterministic_b", "sft"),
        ("rpo_a", "rpo_b"),
    ]
    comparisons = reruns["pairs"] + public["checks"]
    check(
        len(reruns["pairs"]) == 5 and len(comparisons) == len(pairs),
        "Wrong comparison count",
    )
    report = {}
    for i, ((a, b), record) in enumerate(zip(pairs, comparisons)):
        left, right = ("earlier", "later") if i < 5 else ("a", "b")
        check((record[left], record[right]) == (a, b), "Wrong comparison labels")
        report[a + "/" + b] = verify_pair(runs[a], runs[b], record, wrapper=i < 5)
    return {"additional_fits": 7, "comparisons": report}


def prediction(root):
    folder = root / "results/generic"
    plan = read(root / "results/external/checkpoints.json")
    data = read(folder / "prediction-devices.json")
    jobs = data["results"]
    check(
        data["plan"] == sha(folder / "prediction-plan.md")
        and data["checkpoint"] == plan["demo"]
        and data["weights"] == plan["models"][plan["demo"]]["weights"]
        and len(jobs) == 8,
        "Benchmark plan or adapter changed",
    )
    clean = {}
    resumed = {}
    for role in ("first", "retry"):
        reference = jobs["scalepred" + role + "1"]
        for size in (1, 2, 4):
            suffix = role + str(size)
            name = "scalepred" + suffix
            row = jobs[name]
            check(
                row["reused"] == 0 and row["first_part_seconds"] == 0,
                "Unexpected batch reuse",
            )
            clean[suffix] = round(row["invocation_seconds"] * size, 3)
            trials = [row]
            if suffix in ("first2", "retry4"):
                retry = jobs["scaleresume" + suffix]
                same = row["output_digest"] == retry["output_digest"]
                check(
                    retry["same_bytes_as_continuous"] is same
                    and (retry["changed_from_continuous"] == 0) == same
                    and 0 <= retry["changed_from_continuous"] <= 24
                    and 0 < retry["reused"] < 8
                    and retry["first_part_seconds"] > 0,
                    "Unexpected recovery result",
                )
                resumed[suffix] = same
                trials.append(retry)
            for item in trials:
                check(
                    (item["devices"], item["role"], item["batches"], item["requests"])
                    == (size, role, 8, 24)
                    and digest(item["output_digest"])
                    and (item["output_digest"] == reference["output_digest"])
                    == (item["changed_from_one"] == 0)
                    and all(
                        type(item[k]) is int and 0 <= item[k] <= 24
                        for k in ("invalid", "changed_from_one", "reused")
                    )
                    and finite(item["invocation_seconds"])
                    and 0
                    < item["invocation_seconds"] + item["first_part_seconds"]
                    <= item["successful_job_seconds"] + 1.01,
                    "Invalid timing, demand or prediction digest",
                )
    return {"clean_device_seconds": clean, "resumed_byte_identical": resumed}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--training-only", action="store_true")
    args = cli.parse_args()
    results = {"training": training(ROOT)}
    if not args.training_only:
        results["prediction"] = prediction(ROOT)
    print(json.dumps(results, indent=2))
