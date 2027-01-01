"""Validate the P12 replay study and resample anonymous source-group counts."""

import hashlib
import json
import math
import random
from pathlib import Path

from compare import _percentile
from verify_breadth import digest, sha
from verify_scale import FIELDS, META, METRICS, check_cost, verify_row
from verify_stability import read, require, valid_counts, validate

ROOT = Path(__file__).resolve().parent
PLAN = "4a397c056d026ab0aa845ecba28b76ec07ecbee2"
SOURCE = "158f16cf7007f62d50d761c0098a9f63964aace0"
PLAN_SHA = "d423812b3e8129f2515d13b040f66b275657cf7b2c06d45e3fd6ca1508d33015"
NOMINATIONS_SHA = "ab86d89fc4bc604a2f6296f482d831655e6228dffb25155b5ca2ef59e1f2dac3"
SEEDS = (17, 29, 43)
REPLAYS = ("same", "random", "coverage")
ARMS = ("dpo", "rpo", *REPLAYS)
ANCHORS = ("base", "q7", "released", "parent")
MODELS = ANCHORS + tuple(arm + str(seed) for seed in SEEDS for arm in ARMS)
PAIRS = (
    ("coverage", "rpo"),
    ("coverage", "random"),
    ("same", "rpo"),
    ("coverage", "same"),
    ("random", "same"),
    ("rpo", "dpo"),
    ("coverage", "dpo"),
)


def group_check(folder, nom):
    split = read(folder / "split-replay.json")
    original = nom["inputs"]
    tasks = split["tasks"]
    audit = split["overlap"]
    counts = audit["comparisons"]["train_test"]
    require(
        split["catalog_sha256"] == original["catalog"]
        and split["references_sha256"] == original["raw"]
        and split["seed"] == "codeforge-p12"
        and split["initial_groups"] == split["components"] == 1315
        and split["groups"] == {"train": 1043, "test": 272}
        and not split["cross_group_matches"]
        and tasks == audit["tasks"] == {"train": 1362, "test": 349}
        and sum(tasks.values()) == original["recipe"]["candidates"]
        and all(
            tasks[part]
            == nom[part]["records"]
            + sum(n for k, n in nom["removed"].items() if k.startswith(part + "_"))
            for part in ("train", "test")
        )
        and counts["pairs_checked"] == tasks["train"] * tasks["test"]
        and counts["pairs_flagged"] == audit["pairs_flagged"] == 0
        and not any(counts["reasons"].values())
        and audit["min_percent"] == split["min_percent"] == 60
        and audit["gram_size"] == 5
        and audit["unicode_version"] == split["unicode_version"]
        and split["membership_sha256"]
        == "be05d6b7f6f7d4a07ae33f32dff435066021a79c74ac203a89d12e31aca13c14"
        and digest(split["group_map_sha256"])
        and set(split["files"])
        == {"train.jsonl", "test.jsonl", "train-references.jsonl", "test-references.jsonl"}
        and all(digest(v) for v in split["files"].values()),
        "Split reconstruction does not match the selected source groups",
    )


def inputs(root):
    folder = root / "results/coverage-replay"
    data = read(folder / "inputs.json")
    prev = root / "results/breadth"
    parent = read(prev / "sft/training-counts.json")["p7sbroad17"]["weights"]
    spread = read(prev / "rpo/training-counts.json")["p7rspread17"]
    nom = read(folder / "nominations.json")
    group_check(folder, nom)
    protocol = (folder / "protocol.md").read_text(encoding="utf-8")
    require(
        data["plan_commit"] == PLAN
        and data["revision"] == SOURCE
        and SOURCE in protocol
        and data["plan"] == PLAN_SHA == sha(folder / "protocol.md")
        and sha(folder / "nominations.json") == NOMINATIONS_SHA
        and data["parent"] == parent == spread["parent"]
        and parent in protocol
        and nom["other_tables"]["breadth/spread.jsonl"] in protocol,
        "Changed allocation protocol, task screening or parent",
    )
    for split, minimum in (("train", 562), ("test", 128)):
        row = data["labels"][split]
        counts = row["outcomes"]
        require(
            valid_counts(counts)
            and sum(counts.values()) == nom[split]["records"]
            and counts["pass"] == row["tasks"] >= minimum
            and 0 < row["groups"] <= min(row["tasks"], nom[split]["groups"])
            and valid_counts(row["sources"])
            and sum(row["sources"].values()) == row["tasks"]
            and all(v <= nom[split]["sources"].get(k, 0) for k, v in row["sources"].items())
            and digest(row["cohorts"])
            and digest(row["file"]),
            "Reference outcomes do not account for the reserved split",
        )
    a = data["allocation"]
    require(
        a["seed"] == 17
        and a["inserted"] == 562
        and digest(a["inserted_sha256"])
        and a["pairs"]["rows"] == 1840
        and a["pairs"]["tasks"] == 1278
        and a["pairs"]["sha256"] == spread["data"]
        and a["candidates"] == data["labels"]["train"]["tasks"]
        and a["inputs"]["pairs"] == nom["other_tables"]["breadth/spread.jsonl"]
        and digest(a["inputs"]["solutions"])
        and set(a["outputs"]) == set(REPLAYS),
        "Wrong allocation inputs",
    )
    base = a["overall"]["same"]["all_tasks"]
    require(1278 <= base <= 1778, "Inconsistent pre-existing task coverage")
    training = data["training"]
    require(set(training) == set(ARMS), "Missing training inputs")
    ordinary = training["rpo"]
    sizes = ordinary["preference_tokens"]
    require(
        set(sizes) == {"prefix", "target", "rejected"}
        and valid_counts(sizes)
        and min(sizes.values()) >= 1840,
        "Invalid preference token totals",
    )
    require(
        ordinary["normalized_rows_sha256"] == spread["data"]
        and training["dpo"] == {k: v for k, v in ordinary.items() if k != "chosen_prompt_sha256"}
        and digest(ordinary["chosen_prompt_sha256"]),
        "Wrong standard objectives",
    )
    for arm, row in training.items():
        require(
            all(
                digest(row[k])
                for k in (
                    "normalized_rows_sha256",
                    "encoded_rows_sha256",
                    "response_pairs_sha256",
                    "pair_tokens_sha256",
                )
            )
            and all(
                row[k] == ordinary[k]
                for k in ("response_pairs_sha256", "pair_tokens_sha256", "preference_tokens")
            ),
            "Preference tokens changed",
        )
        if arm not in REPLAYS:
            continue
        desc = a["outputs"][arm]
        insertions = 0 if arm == "same" else 562
        omitted = desc["omitted"]
        extra = row["replay_supervision"]
        require(
            desc["new"] == insertions
            and type(omitted) is int
            and 0 <= omitted <= insertions
            and (arm == "random" or omitted == 0)
            and desc["rows"] == extra["rows"] == 1840
            and desc["tasks"] == extra["tasks"] == 1278 + insertions - omitted
            and a["overall"][arm]
            == dict(anchors=desc["tasks"], all_tasks=base + insertions, new=insertions)
            and desc["sha256"] == extra["normalized_rows_sha256"]
            and digest(desc["sha256"])
            and extra["kinds"] == {"first": 1840}
            and digest(extra["tokens_sha256"])
            and min(extra["extra_answer_tokens"], extra["extra_prefix_tokens"]) >= 1840
            and (arm != "coverage" or desc["max_rows_per_task"] == 1),
            "Incorrect replay placement or coverage",
        )
    same = training["same"]["replay_supervision"]
    require(
        same["extra_answer_tokens"] == sizes["target"]
        and same["extra_prefix_tokens"] == sizes["prefix"],
        "Recomputation must use the original chosen tokens",
    )
    return data


def validate_fit(data, name, run, trace):
    arm, seed = name[:-2], int(name[-2:])
    require(name in MODELS[4:], "Unknown preference fit")
    settings = dict(
        profile="coder-3b",
        seed=seed,
        epochs=1,
        batch=16,
        lr=4e-5,
        max_length=3650,
        beta=0.1,
        deterministic=True,
        cublas_workspace_config=":4096:8",
        micro_batch_tokens=2560,
        preference_loss="dpo" if arm == "dpo" else "rpo",
        reference_batching="optimizer",
        rank=16,
        target_modules=["q_proj", "v_proj"],
        betas=[0.9, 0.95],
        weight_decay=0.0,
        schedule="constant",
    )
    if arm != "dpo":
        settings.update(rpo_alpha=0.2, rpo_anchor="replay" if arm in REPLAYS else "pair")
    require(
        run["options"] == settings
        and run["input"] == data["training"][arm]
        and run["parent"] == data["parent"]
        and digest(run["weights"])
        and run["weights"] != data["parent"]
        and run["steps"] == len(trace) == 115
        and run["rows"] == 1840
        and run["trainable"] == 3686400
        and type(run["seconds"]) is int
        and run["seconds"] > 0,
        "Unexpected trainer, checkpoint, inputs or update count",
    )
    for loss, lr, micro, extra in trace:
        require(
            math.isfinite(loss)
            and loss >= 0
            and lr == 4e-5
            and type(micro) is int
            and 1 <= micro <= 16
            and type(extra) is int
            # Every main microbatch has replay rows. Each such group is packed
            # again using the lengths of its auxiliary prompts and answers.
            # At most one additional forward per optimizer row is possible.
            and (micro <= extra <= 16 if arm in REPLAYS else extra == 0)
            and (arm != "same" or extra == micro),
            "Invalid step record",
        )
    require(
        run["initial_loss"] == trace[0][0]
        and run["final_loss"] == trace[-1][0]
        and run["micro_batches"] == sum(x[2] for x in trace)
        and run["extra_forwards"] == sum(x[3] for x in trace),
        "Trace totals disagree",
    )


def check_packing(curves, audit):
    """Verify the independent count replay against each per-update record."""
    stats = {}
    for name, trace in curves.items():
        rows = [v[2:] for v in trace]
        stats[name] = dict(
            main=sum(m for m, _ in rows),
            extra=sum(x for _, x in rows),
            steps=len(rows),
            split_batches=sum(x > m for m, x in rows),
            counts_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        )
    total = {
        k: sum(v[k] for v in stats.values()) for k in ("main", "extra", "steps", "split_batches")
    }
    require(
        audit["plan"] == PLAN
        and audit["training_code"] == SOURCE
        and audit["fits"] == stats
        and audit["total"] == total,
        "Independent packing counts do not match per-update records",
    )
    return total


def training(root):
    folder = root / "results/coverage-replay"
    data = inputs(root)
    records, curves = (read(folder / k) for k in ("training-counts.json", "history.json"))
    require(set(records) == set(curves) == set(MODELS[4:]), "Missing matched replay fits")
    for name, rec in records.items():
        validate_fit(data, name, rec, curves[name])
    audit = read(folder / "packing.json")
    require(audit["history"] == sha(folder / "history.json"), "Modified replay curves")
    check_packing(curves, audit)
    return {
        k: sum(rec[k] for rec in records.values())
        for k in ("steps", "seconds", "micro_batches", "extra_forwards")
    }


def summarize(table, labels, draws=10000, seed=17):
    """Each bootstrap sample draws groups, preserving aligned training seeds."""
    require(
        table["models"] == list(MODELS)
        and table["fields"] == list(FIELDS)
        and table["meta"] == list(META)
        and table["metrics"] == list(METRICS)
        and table["pairs"] == [list(p) for p in PAIRS]
        and table["seeds"] == list(SEEDS)
        and len(table["groups"]) == labels["groups"] > 0
        and type(draws) is int
        and draws > 0,
        "Wrong grouping, comparison or seed order",
    )
    runs = {k: dict.fromkeys((*FIELDS, "final"), 0) for k in MODELS}
    totals = dict.fromkeys(META, 0)
    swings = {(a, b, k): [0, 0] for a, b in PAIRS for k in METRICS}
    columns = {key: [] for key in swings}
    sizes = []
    for header, values, changes in table["groups"]:
        require(
            len(header) == len(META)
            and all(type(x) is int and x >= 0 for x in header)
            and len(values) == len(MODELS)
            and len(changes) == len(PAIRS),
            "Invalid group dimensions",
        )
        n, f, first, slow, public = header
        require(
            n > 0 and first + f <= n and public <= min(f, slow) and slow - public <= n - f - first,
            "Incorrect bare model group counts",
        )
        sizes.append((n, f))
        for col, val in zip(META, header):
            totals[col] += val
        rows = {m: verify_row(x, n, f) for m, x in zip(MODELS, values)}
        base = rows["base"]
        require(
            [base[k] for k in ("eligible", "first", "first_timeouts", "public_timeouts")]
            == header[1:]
            and all(
                base[a] == base[b]
                for a, b in (
                    ("fixed", "repaired"),
                    ("fixed_copies", "copies"),
                    ("fixed_timeouts", "retry_timeouts"),
                )
            ),
            "Base retries were not reused",
        )
        for name, row in rows.items():
            for col, val in row.items():
                runs[name][col] += val
        for (a, b), by_seed in zip(PAIRS, changes):
            require(len(by_seed) == len(SEEDS), "Incomplete preference seeds")
            deltas = dict.fromkeys(METRICS, 0)
            for run_seed, wins in zip(SEEDS, by_seed):
                require(len(wins) == len(METRICS), "Incomplete changes")
                for col, up in zip(METRICS, wins):
                    left, right = (rows[m + str(run_seed)][col] for m in (a, b))
                    limit = f if col == "fixed" else n
                    require(
                        type(up) is int and max(0, left - right) <= up <= min(left, limit - right),
                        "Impossible paired changes",
                    )
                    down = up - left + right
                    swings[a, b, col][0] += up
                    swings[a, b, col][1] += down
                    deltas[col] += left - right
            for col, delta in deltas.items():
                columns[a, b, col].append(delta)
    require(
        totals["tasks"] == labels["tasks"] and totals["fixed_n"] > 0, "Wrong holdout denominator"
    )
    rng = random.Random(seed)
    blocks = len(sizes)
    samples = {key: [] for key in columns}
    # Keep zero-count groups in the sampling population. Skip only undefined fixed-pool rates.
    for _ in range(draws):
        choice = rng.choices(range(blocks), k=blocks)
        n = sum(sizes[i][0] for i in choice)
        f = sum(sizes[i][1] for i in choice)
        for key, col in columns.items():
            denom = (f if key[2] == "fixed" else n) * len(SEEDS)
            if denom:
                samples[key].append(100 * sum(map(col.__getitem__, choice)) / denom)
    results = {}
    for (a, b, k), values in samples.items():
        series = sorted(values)
        require(series, "No usable bootstrap draws")
        up, down = swings[a, b, k]
        denom = totals["fixed_n" if k == "fixed" else "tasks"] * len(SEEDS)
        results.setdefault(a + "-" + b, {})[k] = dict(
            left_only=up,
            right_only=down,
            denominator=denom,
            delta_pp=100 * (up - down) / denom,
            ci95_pp=[_percentile(series, q) for q in (0.025, 0.975)],
            valid_draws=len(series),
        )
    aggregates = {
        arm: {col: sum(runs[arm + str(s)][col] for s in SEEDS) for col in runs["base"]}
        for arm in ARMS
    }
    supported = all(
        results[k]["first"]["ci95_pp"][0] > 0 for k in ("coverage-rpo", "coverage-random")
    )
    return dict(
        catalog=totals,
        groups=blocks,
        runs=runs,
        totals=aggregates,
        contrasts=results,
        draws=draws,
        seed=seed,
        allocation_supported=supported,
    )


def rechecked(summary, records):
    counts = {}
    base = summary["catalog"]
    for name, row in summary["runs"].items():
        counts["x12" + name + "-own"] = dict(row, tasks=base["tasks"])
        if name != "base":
            counts["x12" + name + "-fixed"] = dict(
                tasks=base["tasks"],
                first=base["base_first"],
                first_timeouts=base["base_timeout"],
                public_timeouts=base["base_public_timeout"],
                repaired=row["fixed"],
                eligible=base["fixed_n"],
                retry_timeouts=row["fixed_timeouts"],
                final=base["base_first"] + row["fixed"],
            )
    return validate(records, counts)


def verify(root=ROOT):
    folder = root / "results/coverage-replay"
    costs = training(root)
    labels = read(folder / "inputs.json")["labels"]["test"]
    summary = summarize(read(folder / "counts.json"), labels)
    require(summary == read(folder / "summary.json"), "Bootstrap or paired counts disagree")
    checks = rechecked(summary, read(folder / "stability.json"))
    generation = read(folder / "generation.json")
    check_cost(generation, summary, MODELS, True)
    require(generation["base"]["own"] == generation["base"]["fixed"], "Duplicate base retry")
    costs["decode_seconds"] = sum(
        row["seconds"]
        for name, phases in generation.items()
        for phase, row in phases.items()
        if (name, phase) != ("base", "fixed")
    )
    return dict(training=costs, summary=summary, checks=checks)


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(verify(), indent=2))
