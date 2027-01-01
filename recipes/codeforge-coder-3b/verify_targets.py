"""Check the separate target-source experiment using only anonymous counters and digests."""

import hashlib
import json
import math
import re
from pathlib import Path

ARMS = ("repair", "relabel", "fresh")
SEEDS = (17, 29, 43)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def history(rows, log):
    """Each entry contains loss, learning rate, and microbatch count, in update order."""
    if len(rows) != log["steps"] or not rows:
        raise ValueError("Incomplete update history")
    for loss, rate, count in rows:
        if not (
            type(loss) in (float, int)
            and math.isfinite(loss)
            and loss >= 0
            and type(rate) in (float, int)
            and math.isfinite(rate)
            and rate > 0
            and type(count) is int
            and count >= 1
        ):
            raise ValueError("Invalid optimizer step")
    if (
        sum(r[2] for r in rows) != log["micro_batches"]
        or rows[0][0] != log["initial_loss"]
        or rows[-1][0] != log["final_loss"]
    ):
        raise ValueError("History and stage record disagree")


def stage(root, audit, *, parents=None):
    """Check every parent, token digest, input digest and optimizer budget."""
    sft = parents is None
    rows, steps = (1824, 57) if sft else (1840, 115)
    prefix = "p5s" if sft else "p5r"
    logs = read(root / "training-counts.json")
    curves = read(root / "history.json")
    labels = {prefix + a + str(s): (a, s) for a in ARMS for s in SEEDS}
    if (
        set(logs) != set(labels)
        or set(curves["history"]) != set(labels)
        or curves["fields"] != ["loss", "learning_rate", "micro_batches"]
        or len({r["weights"] for r in logs.values()}) != len(labels)
    ):
        raise ValueError("Expected nine distinct fits per stage")
    shared = {r["token_digest"] for r in logs.values()}
    if not sft and len(shared) != 1:
        raise ValueError("RPO answer tokens changed between arms")
    inputs = {}
    schedule = None
    for label, (arm, seed) in labels.items():
        meta = logs[label]
        parent = None if sft else parents["p5s" + arm + str(seed)]["weights"]
        data = audit["digests"][arm] if sft else audit["preference_sha256"]
        tokens = audit["model_tokens"][arm]["target_sha256"] if sft else next(iter(shared))
        if (
            meta["parent"] != parent
            or meta["input_sha256"] != inputs.setdefault(data, meta["input_sha256"])
            or meta["weights"] == parent
            or meta["data"] != data
            or meta["token_digest"] != tokens
            or meta["trainable"] != 3686400
            or (meta["rows"], meta["steps"], meta["seed"]) != (rows, steps, seed)
            or type(meta["seconds"]) is not int
            or meta["seconds"] <= 0
            or not all(
                re.fullmatch("[0-9a-f]{64}", x)
                for x in (meta["weights"], meta["input_sha256"], data, tokens)
            )
        ):
            raise ValueError(f"Inconsistent training record for {label}")
        series = curves["history"][label]
        history(series, meta)
        rates = [x[1] for x in series]
        if (schedule is not None and rates != schedule) or (
            max(rates) != 1e-4 if sft else set(rates) != {4e-5}
        ):
            raise ValueError("Unexpected learning rate schedule")
        schedule = rates
    if len(set(inputs.values())) != (3 if sft else 1):
        raise ValueError("Inconsistent training file digests")
    return logs


def verify(root):
    base = root / "results/targets"
    audit = read(base / "data-audit.json")
    model = audit["model_tokens"]
    for arm in ARMS:
        expected = 0 if arm == "repair" else audit["matched_rows"]
        if (model[arm]["first"], model[arm]["repair"]) != (expected, 1824 - expected):
            raise ValueError("Unexpected counts of problem and repair prompts")
    if (
        audit["rows"] != 1824
        or audit["preference_rows"] != 1840
        or not (0 < audit["matched_tasks"] <= audit["tasks"] <= audit["rows"])
        or not (
            audit["matched_tasks"]
            <= audit["matched_rows"]
            <= audit["eligible_solutions"]
            <= audit["distinct_parsed_passes"]
            <= audit["first_passes"]
            <= audit["first_attempts"]
        )
        or audit["distinct_parsed_passes"]
        != audit["excluded_overlap"]
        + audit["conflicts_after_overlap"]
        + audit["eligible_solutions"]
        or model["relabel"]["input"] != model["fresh"]["input"]
        or model["relabel"]["target"] != model["repair"]["target"]
        or model["fresh"]["first_targets"] - model["relabel"]["first_targets"]
        != audit["matched_token_change"]["net"]
        or hashlib.sha256((base / "protocol.md").read_bytes()).hexdigest() != audit["protocol"]
        or model["relabel"]["prompt_sha256"] != model["fresh"]["prompt_sha256"]
        or model["relabel"]["target_sha256"] != model["repair"]["target_sha256"]
        or model["relabel"]["target_sha256"] == model["fresh"]["target_sha256"]
        or model["fresh"]["target"] - model["relabel"]["target"]
        != audit["matched_token_change"]["net"]
        or sum(audit["matched_exact_sources"].values()) != audit["matched_rows"]
    ):
        raise ValueError("Target-source audit mismatch")
    sft = stage(base / "sft", audit)
    rpo = stage(base / "rpo", audit, parents=sft)
    logs = {**sft, **rpo}
    main = read(root / "protocols/study-snapshots.json")["runs"]
    for name, reference in (("p5srepair17", "p3sft17"), ("p5rrepair17", "p3solver17")):
        if logs[name]["input_sha256"] != main[reference]["input_sha256"]:
            raise ValueError("Training data differ from the matched historical input")
    return {
        "fits": len(logs),
        "updates": sum(v["steps"] for v in logs.values()),
        "successful_seconds": sum(v["seconds"] for v in logs.values()),
        "matched_tasks": audit["matched_tasks"],
        "matched_rows": audit["matched_rows"],
    }


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(verify(Path(__file__).resolve().parent), indent=2))
