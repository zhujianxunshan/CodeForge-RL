"""Verify data coverage, the matched SFT and RPO grids and their shared parents."""

import hashlib
import json
import math
import re
from pathlib import Path

from verify_targets import SEEDS, history, read

SFT = ("narrow", "broad")
RPO = ("narrow", "broad", "spread")
PLAN = "22a9325e8bcc3af4526648645cf4fc22a730e5ee"
BUILDER = "da100c3c5400fd126a02e5b191e19aee49a9e543"
ENGINE = "ae5ececcffef1def4cd7431bbc5417bdc54f36f4"


def require(valid, message):
    if not valid:
        raise ValueError(message)


def digest(x):
    return isinstance(x, str) and bool(re.fullmatch(r"[0-9a-f]{64}", x))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data(root):
    folder = root / "results/breadth"
    audit = read(folder / "counts.json")
    details = audit["summary"]
    counts = details["outputs"]
    numbers = audit["observed"]
    settings = (folder / "settings.md").read_text(encoding="utf-8")
    require(
        audit["selection"] == PLAN
        and audit["recipe"] == BUILDER
        and audit["trainer"] == ENGINE
        and ENGINE in settings
        and BUILDER in settings
        and audit["plan"] == sha(folder / "protocol.md")
        and audit["curation"] == sha(folder / "curation.md"),
        "The coverage protocol, builder or trainer changed",
    )
    screened = audit["static"]
    outcomes = audit["outcomes"]
    excluded = details["excluded"]
    require(
        screened == {"accepted": 1640, "missing": 134, "characters": 4}
        and sum(screened.values()) == audit["universe"] == 1778
        and set(excluded) <= {"not_passed", "not_python", "conflicting"}
        and all(type(n) is int and n > 0 for obj in (outcomes, excluded) for n in obj.values())
        and sum(outcomes.values())
        == screened["accepted"]
        == details["candidates"] + sum(excluded.values())
        and outcomes["pass"] + excluded.get("not_passed", 0) == screened["accepted"],
        "Inconsistent training reference selection",
    )
    total = min(1536, details["candidates"]) // 32 * 32
    extra = details["new_tasks"]
    replaced = details["pair_replacements"]
    source = details["sources"]
    require(
        512 <= extra <= 1259
        and 0 < details["retained_seen"] <= details["seen"] == 519
        and total == details["additional_slots"] == extra + details["retained_seen"]
        and details["by_source"] is True
        and details["repeated_sources"] == source
        and all(type(v) is int and v > 0 for v in source.values())
        and sum(source.values()) == total
        and 0 < replaced == details["matched_negative_tasks"] <= extra
        and audit["union"] == {"narrow": 519, "broad": 519 + extra, "spread": 519 + extra},
        "Training task coverage or the matched row budget changed",
    )
    require(
        set(counts) == set(numbers) == {"narrow", "broad", "original", "spread"},
        "Missing coverage data",
    )
    require(
        len({r["sha256"] for r in counts.values()}) == 4,
        "Expected four input fingerprints",
    )
    for name, stats in counts.items():
        meta = numbers[name]
        kinds = {"repair": 1824, "first": total} if name in SFT else {"first": 1840}
        require(
            stats["kinds"] == meta["kinds"] == kinds
            and stats["rows"] == meta["rows"] == sum(kinds.values())
            and stats["tasks"] == meta["tasks"]
            and 0 < stats["tasks"] <= stats["unique_rows"] <= stats["rows"]
            and stats["max_per_task"] * stats["tasks"] >= stats["rows"]
            and stats["sha256"] == meta["normalized_rows_sha256"]
            and digest(stats["sha256"]),
            f"Inconsistent rows for {name}",
        )
        if name in SFT:
            require(
                meta["input_tokens"] > 0
                and meta["supervised_tokens"] > 0
                and digest(meta["target_tokens_sha256"]),
                "Missing prompt or response tokens",
            )
        else:
            require(
                all(meta["preference_tokens"][k] > 0 for k in ("prefix", "target", "rejected"))
                and digest(meta["pair_tokens_sha256"]),
                "Missing preference tokens",
            )
    prior = read(root / "results/targets/data-audit.json")
    require(
        counts["broad"]["tasks"] - counts["narrow"]["tasks"] == extra
        and counts["broad"]["unique_rows"] - counts["narrow"]["unique_rows"] == extra
        and counts["original"]["tasks"] == 458
        and counts["original"]["sha256"] == prior["preference_sha256"]
        and counts["spread"]["tasks"] == 458 + replaced,
        "Expected only additional tasks in the expanded datasets",
    )
    return audit


def schedule(step, steps, sft):
    if not sft:
        return 4e-5
    warmup = max(2, round(steps * 0.07))
    if step <= warmup:
        return 1e-4 * step / warmup
    x = (step - warmup) / max(1, steps - warmup)
    return 1e-4 * (0.15 + 0.85 * (0.5 + 0.5 * math.cos(math.pi * x)))


def check_stage(root, audit, stage):
    sft = stage == "sft"
    folder = root / "results/breadth" / stage
    fits = read(folder / "training-counts.json")
    series = read(folder / "history.json")
    prefix = "p7" + stage[0]
    grid = {
        prefix + arm + str(seed): (arm, seed) for arm in (SFT if sft else RPO) for seed in SEEDS
    }
    previous = {}
    if sft:
        controls = read(root / "results/targets/sft/training-counts.json")
        previous = {k: controls[k] for k in ("p5srepair" + str(seed) for seed in SEEDS)}
        require(all(fits[k] == v for k, v in previous.items()), "Unmatched P5 controls")
    else:
        parents = read(root / "results/breadth/sft/training-counts.json")
    require(
        set(fits) == set(grid) | set(previous) and set(series) == set(grid),
        "Incomplete coverage grid",
    )
    settings = {
        "schedule": "warmup_cosine" if sft else "constant",
        "weight_decay": 0.01 if sft else 0.0,
        "lr": 1e-4 if sft else 4e-5,
        "batch": 32 if sft else 16,
        "deterministic": True,
        "cublas_workspace_config": ":4096:8",
        "micro_batch_tokens": 2560,
    }
    for label, (arm, seed) in grid.items():
        row = fits[label]
        group = arm if sft or arm == "spread" else "original"
        meta = audit["observed"][group]
        parent = (
            None
            if sft
            else parents["p7s" + ("narrow" if arm == "narrow" else "broad") + str(seed)]["weights"]
        )
        require(
            row["group"] == group
            and row["parent"] == parent
            and row["seed"] == seed
            and meta["rows"] == row["rows"] == row["steps"] * settings["batch"]
            and meta["normalized_rows_sha256"] == row["data"]
            and meta["target_tokens_sha256" if sft else "pair_tokens_sha256"] == row["token_digest"]
            and row["settings"] == settings
            and row["settings"]["deterministic"] is True
            and digest(row["weights"])
            and row["weights"] != parent
            and row["trainable"] == 3686400
            and type(row["seconds"]) is int
            and row["seconds"] > 0,
            f"Wrong seed, parent, data or optimizer for {label}",
        )
        history(series[label], row)
        require(
            all(
                n <= settings["batch"]
                and math.isclose(rate, schedule(i, row["steps"], sft), rel_tol=1e-10)
                for i, (_, rate, n) in enumerate(series[label], 1)
            ),
            f"Update history mismatch for {label}",
        )
    return {k: fits[k] for k in grid}


def verify(root):
    audit = data(root)
    fits = {k: v for method in ("sft", "rpo") for k, v in check_stage(root, audit, method).items()}
    require(
        len({row["weights"] for row in fits.values()}) == len(fits) == 15,
        "Missing or repeated fits",
    )
    return {
        "fits": len(fits),
        "updates": sum(row["steps"] for row in fits.values()),
        "seconds": sum(row["seconds"] for row in fits.values()),
        "covered": audit["union"],
        "tokens": audit["observed"],
        "replacements": audit["summary"]["pair_replacements"],
    }


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(verify(Path(__file__).resolve().parent), indent=2))
