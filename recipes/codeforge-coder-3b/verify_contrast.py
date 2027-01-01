"""Reconcile single-error controls with two ways to use an extra negative."""

import hashlib
import json
import math
import random
import re
from pathlib import Path

import contexts
import matrix
from compare import _percentile
from verify_stability import read, require
from verify_targets import history

ROOT = Path(__file__).resolve().parent
ARMS = ("single", "mean", "joint")
SEEDS = (17, 29, 43)
OBJECTIVES = {"dpo": "p10d", "rpo": "p10r"}
REVISION = "19ea463371de0af9bed8573f800cde3cd5125cfc"
PLAN = "fee36731c4da0e286040ec05913fe339d08e315c"
ENCODED = {
    "dual": "d02ea974c7ca9eb8dcf69e58488ffd35aba09b7fcde1c26dddffccb8ed961f95",
    "single": "8ef6111218ce8c1aafffc9e49c2870e874a8e3d52de12c99a49526817a2a595f",
}


def sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def inputs(root):
    folder = root / "results/contrast"
    plan = (folder / "protocol.md").read_bytes()
    audit = read(folder / "inputs.json")
    require(
        audit["revision"] == REVISION
        and audit["plan_commit"] == PLAN
        and audit["plan"] == hashlib.sha256(plan).hexdigest()
        and REVISION.encode() in plan,
        "Different code or study plan",
    )
    source = audit["source"]
    original = read(root / "results/breadth/sft/training-counts.json")["p7sbroad17"]
    require(
        source["parent"] == audit["parent"] == original["weights"]
        and audit["parent"].encode() in plan,
        "All 18 fits must start at broad SFT seed 17",
    )
    require(
        {k: v["count"] for k, v in source["inputs"].items()}
        == {"references": 1536, "base": 5334, "student": 1778, "audit": 7024}
        and all(sha(row["file"]) for row in source["inputs"].values()),
        "Unexpected historical evidence",
    )
    totals = source["summary"]
    require(
        totals["execution_verified"] is False
        and totals["max_ratio"] == 4
        and totals["multiple_of"] == 8,
        "The join uses prior judgments",
    )
    require(
        totals["excluded"]
        == {"no_wrong_answer": 263, "no_execution_failure": 667, "incomplete_batch": 6}
        and totals["references"] == 1536 == sum(totals["excluded"].values()) + totals["rows"]
        and totals["alternate_status"] == {"runtime_error": 498, "timeout": 102}
        and sum(totals["alternate_status"].values()) == totals["rows"] == 600,
        "Inconsistent screening counts",
    )
    tables = audit["inputs"]
    require(
        set(tables) == set(ENCODED)
        and sha(tables["dual"]["prompts"])
        and tables["dual"]["prompts"] == tables["single"]["prompts"],
        "Different prompts",
    )
    counts = dict(prefix=317444, target=70957, rejected=116650)
    for name, table in tables.items():
        meta = table["training"]
        require(
            table["file"].encode() in plan
            and sha(table["file"])
            and meta["encoded_rows_sha256"] == ENCODED[name]
            and meta["rows"] == 600
            and meta["kinds"] == {"first": 600}
            and all(
                sha(meta[k])
                for k in (
                    "normalized_rows_sha256",
                    "pair_tokens_sha256",
                    "response_pairs_sha256",
                )
            ),
            "Unexpected training file",
        )
        actual = meta["preference_tokens"]
        if name == "dual":
            require(
                table["file"] == source["file"]
                and source["max_len"] == 2083
                and source["encoding"] == ENCODED[name]
                and meta["normalized_rows_sha256"] == totals["rows_sha256"]
                and actual == source["tokens"] == dict(counts, rejected_alt=131308),
                "Second negative token mismatch",
            )
        else:
            require(
                actual == counts,
                "The single-negative control has a different token budget",
            )
    return audit


def run(audit, name, row, trace):
    match = re.fullmatch(r"p10([rd])(single|mean|joint)(17|29|43)", name)
    require(match is not None, "Unknown fit")
    objective = "rpo" if match[1] == "r" else "dpo"
    arm = match[2]
    seed = int(match[3])
    dual = arm != "single"
    table = audit["inputs"]["dual" if dual else "single"]
    opts = dict(
        batch=8,
        beta=0.1,
        betas=[0.9, 0.95],
        cublas_workspace_config=":4096:8",
        deterministic=True,
        epochs=1,
        lr=0.00004,
        max_length=3650,
        micro_batch_tokens=2560,
        preference_loss=objective,
        profile="coder-3b",
        rank=16,
        reference_batching="optimizer",
        schedule="constant",
        seed=seed,
        target_modules=["q_proj", "v_proj"],
        weight_decay=0.0,
    )
    if objective == "rpo":
        opts.update(rpo_alpha=0.2, rpo_anchor="pair")
    if dual:
        opts["paired_negatives"] = arm
    require(row["settings"] == opts and row["seed"] == seed, "Wrong loss, optimizer or seed")
    require(
        row["parent"] == audit["parent"]
        and sha(row["weights"])
        and row["weights"] != row["parent"]
        and row["trainable"] == 3686400
        and row["steps"] == 75
        and row["rows"] == 600
        and type(row["seconds"]) is int
        and row["seconds"] > 0,
        "Invalid checkpoint or budget",
    )
    require(
        row["input_sha256"] == table["file"]
        and row["tokens"] == table["training"]
        and row["chosen_prompts"] == (table["prompts"] if objective == "rpo" else None),
        "Changed training examples",
    )
    history(trace, row)
    require(
        all(x[1] == 0.00004 and x[2] <= 8 for x in trace),
        "Different rate or batch shape",
    )


def training(root):
    audit = inputs(root)
    records = {}
    shapes = {}
    gap = {}
    dpo_start = []
    for objective, prefix in OBJECTIVES.items():
        folder = root / "results/contrast" / objective
        runs = read(folder / "training-counts.json")
        history_rows = read(folder / "history.json")
        labels = {prefix + arm + str(seed) for arm in ARMS for seed in SEEDS}
        require(set(runs) == set(history_rows) == labels, "Incomplete three-arm study")
        for name, row in runs.items():
            trace = history_rows[name]
            run(audit, name, row, trace)
            shape = [e[2] for e in trace]
            key = (name[4:-2] == "single", row["seed"])
            require(
                shapes.setdefault(key, shape) == shape,
                "Different microbatches at the same seed",
            )
            if objective == "dpo":
                dpo_start.append(abs(row["initial_loss"] - math.log(2)))
        gaps = [
            runs[prefix + "joint" + str(s)]["initial_loss"]
            - runs[prefix + "mean" + str(s)]["initial_loss"]
            for s in SEEDS
        ]
        gap[objective] = gaps
        records.update(runs)
    require(
        len({r["weights"] for r in records.values()}) == len(records) == 18,
        "Duplicate or missing adapter",
    )
    return dict(
        fits=len(records),
        steps=sum(r["steps"] for r in records.values()),
        seconds=sum(r["seconds"] for r in records.values()),
        first_joint_minus_mean=gap,
        largest_initial_dpo_deviation=max(dpo_start),
    )


def projection(data, objective):
    """Keep the full experiment's block order, including ties on one side."""
    labels = {arm + str(seed) for arm in ARMS for seed in SEEDS}
    keys = sorted(left + "/" + name for name in labels for left in ("base", name))
    indices = []
    for key in keys:
        full = "/".join("base" if k == "base" else objective + k for k in key.split("/"))
        indices.append(data["cells"].index(full))
    return dict(
        data,
        cells=keys,
        contests=[[block[i] for i in indices] for block in data["contests"]],
    )


def validate_structure(row, statuses, blocks, *, parent=False):
    """Check syntax counters and task-paired changes against per-contest bounds."""
    names = {"nonempty", "parsed", "definitions", "both", "gained", "lost", "neither"}
    require(
        set(row) == names and all(type(x) is int and x >= 0 for x in row.values()),
        "Invalid first-answer diagnostics",
    )
    tasks = sum(n for n, a, b in blocks)
    previous = sum(a for n, a, b in blocks)
    current = sum(b for n, a, b in blocks)
    require(
        sum(statuses.values()) == tasks
        and statuses.get("pass", 0) == current
        and row["definitions"] <= row["parsed"] <= row["nonempty"]
        and row["nonempty"] == tasks - statuses.get("invalid", 0),
        "First-answer syntax counts disagree with verdicts",
    )
    overlap = row["both"]
    require(
        overlap + row["gained"] == current
        and overlap + row["lost"] == previous
        and row["neither"] + current + previous - overlap == tasks
        and (not parent or previous == current == overlap)
        and sum(max(a + b - n, 0) for n, a, b in blocks)
        <= overlap
        <= sum(min(a, b) for n, a, b in blocks),
        "Impossible first-pass transitions within contests",
    )


def structure(records, grid, statuses):
    """Pool the three seed comparisons, keeping the single parent run separate."""
    labels = {
        arm + kind: [arm + kind + str(s) for s in SEEDS] for arm in OBJECTIVES for kind in ARMS
    }
    labels["parent"] = ["parent"]
    expected = {k for group in labels.values() for k in group}
    require(set(records) == set(statuses) == expected, "Missing first-answer diagnostics")
    pindex = grid["cells"].index("parent/parent")
    for label in expected:
        target = grid["cells"].index(label + "/" + label)
        blocks = [(r[pindex][0], r[pindex][1], r[target][1]) for r in grid["contests"]]
        validate_structure(records[label], statuses[label], blocks, parent=label == "parent")
    return {
        name: {k: sum(records[tag][k] for tag in names) for k in records["parent"]}
        for name, names in labels.items()
    }


def matched(root):
    """Validate label counts and compare RPO with DPO at the same reduction."""
    folder = root / "results/contrast"
    all_data = read(folder / "all.json")
    counts = matrix.totals(all_data)
    full = tuple(name + arm for name in OBJECTIVES for arm in ARMS)
    labels = [arm + str(s) for arm in full for s in SEEDS]
    names = set(labels + ["parent"])
    require(
        set(counts) == {left + "/" + k for k in names for left in (k, "base")}
        and all(v["tasks"] == 176 for v in counts.values())
        and len(all_data["contests"]) == 144,
        "Unexpected six-arm grid",
    )
    status = read(folder / "first-statuses.json")
    require(set(status) == names, "Missing first-answer counters")
    for name, r in status.items():
        own = counts[name + "/" + name]
        require(
            set(r)
            <= {
                "pass",
                "wrong_answer",
                "runtime_error",
                "output_limit",
                "timeout",
                "invalid",
            }
            and all(type(v) is int and v >= 0 for v in r.values())
            and sum(r.values()) == 176
            and r.get("pass", 0) == own["first"]
            and r.get("timeout", 0) == own["first_timeouts"]
            and r.get("invalid", 0) == 176 - own["first"] - own["eligible"] - own["hidden_only"]
            and counts["base/" + name]["eligible"] == 149,
            "First answers and retry counts disagree",
        )
    parent = matrix.totals(read(root / "results/breadth/sft/matrix.json"))
    require(
        parent["broad17/broad17"] == counts["parent/parent"]
        and parent["base/broad17"] == counts["base/parent"],
        "SFT comparison does not match the original parent",
    )
    for objective in OBJECTIVES:
        small = read(folder / objective / "matrix.json")
        require(
            projection(all_data, objective) == small,
            "Unpaired arms or different contest order",
        )

    blocks = contexts._blocks(all_data, SEEDS, full)

    def contrast(sample):
        rates = contexts._rates(sample, full)
        return {
            arm: {k: v - rates["dpo" + arm][k] for k, v in rates["rpo" + arm].items()}
            for arm in ARMS
        }

    point = contrast(blocks)
    draws = {(arm, k): [] for arm in ARMS for k in contexts.MEASURES}
    rng = random.Random(17)
    for _ in range(10000):
        for arm, row in contrast(rng.choices(blocks, k=len(blocks))).items():
            for k, v in row.items():
                draws[arm, k].append(v)
    effects = {}
    for arm in ARMS:
        keys = {}
        for k in contexts.MEASURES:
            v = sorted(draws[arm, k])
            require(len(v) == 10000, "Missing paired draw")
            keys[k] = dict(
                delta_pp=point[arm][k],
                ci95_pp=[_percentile(v, q) for q in (0.025, 0.975)],
            )
        effects[arm] = keys
    return dict(
        rpo_minus_dpo=effects,
        parent=counts["parent/parent"],
        parent_fixed=counts["base/parent"],
        statuses=status,
        first_structure=structure(read(folder / "first-structure.json"), all_data, status),
    )


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(dict(training=training(ROOT), paired=matched(ROOT)), indent=2))
