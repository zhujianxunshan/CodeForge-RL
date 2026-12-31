"""Recalculate paired three-arm comparisons, keeping all training seeds in each contest."""

import argparse
import json
import random
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from compare import _percentile
from matrix import FIELDS, totals

ARMS = ("repair", "problem", "balanced")
PREFERENCES = ("dpo", "rpo", "simpo")
MEASURES = ("first", "fixed", "final", "first_timeouts", "fixed_copies", "fixed_timeouts")


def _seeds(counts, arms):
    seeds = set()
    for key in counts:
        name = key.split("/")[1]
        match = re.fullmatch(r"([a-z]+)(0|[1-9][0-9]{0,18})", name)
        if not match or match[1] not in arms or int(match[2]) >= 2**63:
            raise ValueError("Use a listed arm name followed by its training seed")
        seeds.add(int(match[2]))
    models = [a + str(s) for s in sorted(seeds) for a in arms]
    if set(counts) != {f"{solver}/{m}" for m in models for solver in ("base", m)}:
        raise ValueError("Each seed needs all three arms and both own and base failures")
    return sorted(seeds)


def _blocks(data, seeds, arms):
    """Collapse the seeds inside each block before resampling contests."""
    lookup = {name: i for i, name in enumerate(data["cells"])}
    blocks = []
    for contest in data["contests"]:
        row = [contest[0][0] * len(seeds)]
        fixed = contest[lookup[f"base/{arms[0]}{seeds[0]}"]]
        row.append(fixed[FIELDS.index("eligible")] * len(seeds))
        for arm in arms:
            group = []
            for seed in seeds:
                m = arm + str(seed)
                own = dict(zip(FIELDS, contest[lookup[f"{m}/{m}"]]))
                base = dict(zip(FIELDS, contest[lookup[f"base/{m}"]]))
                group.append(
                    (
                        own["first"],
                        base["repaired"],
                        own["first"] + own["repaired"],
                        own["public_timeouts"] + own["hidden_timeouts"],
                        base["copies"],
                        base["retry_timeouts"],
                    )
                )
            row.extend(map(sum, zip(*group)))
        blocks.append(row)
    return blocks


def _rates(sample, arms):
    n, failures, *counts = map(sum, zip(*sample))
    rates = {}
    for i, arm in enumerate(arms):
        part = counts[i * len(MEASURES) : (i + 1) * len(MEASURES)]
        rates[arm] = {}
        for key, count in zip(MEASURES, part):
            den = failures if key.startswith("fixed") else n
            if den:
                rates[arm][key] = 100 * count / den
    return rates


def _changes(rates, arms):
    a, b, c = arms
    contrasts = ((b, a), (c, a), (c, b))
    return {f"{a}-{b}": {k: v - rates[b][k] for k, v in rates[a].items()} for a, b in contrasts}


def summarize(data, draws=10000, seed=17, *, arms=ARMS):
    """Average paired training runs. A contest, never an individual seed, is a draw."""
    counts = totals(data)
    if (
        len(arms) != 3
        or not all(isinstance(a, str) and re.fullmatch(r"[a-z]+", a) for a in arms)
        or len(set(arms)) != 3
    ):
        raise ValueError("Provide three distinct lowercase arm names")
    seeds = _seeds(counts, arms)
    if data["split"] != "dev" or type(draws) is not int or not 100 <= draws <= 10000:
        raise ValueError("Use a development matrix and 100 to 10000 draws")
    blocks = _blocks(data, seeds, arms)
    point = _rates(blocks, arms)
    result = {
        label: dict(delta_pp=values, ci95_pp={}, usable_draws={})
        for label, values in _changes(point, arms).items()
    }
    rng = random.Random(seed)
    boot = defaultdict(list)
    for _ in range(draws):
        rates = _rates(rng.choices(blocks, k=len(blocks)), arms)
        for label, values in _changes(rates, arms).items():
            for key, value in values.items():
                boot[label, key].append(value)
    for (label, key), values in boot.items():
        n = sum(b[1] > 0 for b in blocks) if key.startswith("fixed") else len(blocks)
        result[label]["usable_draws"][key] = len(values)
        if n >= 2:
            values.sort()
            result[label]["ci95_pp"][key] = [_percentile(values, q) for q in (0.025, 0.975)]
    runs = {}
    for s in seeds:
        for arm in arms:
            m = arm + str(s)
            own = counts[f"{m}/{m}"]
            fixed = counts[f"base/{m}"]
            runs[m] = dict(
                tasks=own["tasks"],
                first=own["first"],
                first_timeouts=own["first_timeouts"],
                eligible=own["eligible"],
                own=own["repaired"],
                final=own["final"],
                fixed_eligible=fixed["eligible"],
                fixed=fixed["repaired"],
                fixed_copies=fixed["copies"],
                fixed_timeouts=fixed["retry_timeouts"],
            )
    return dict(
        contests=len(blocks),
        training_seeds=seeds,
        draws=draws,
        seed=seed,
        runs=runs,
        mean_percent=point,
        contrasts=result,
    )


STATES = ("copy_failed", "copy_passed", "different_failed", "different_passed")


def _cells(grid):
    def keys(obj):
        return isinstance(obj, dict) and set(obj) == set(STATES)

    if not keys(grid) or not all(keys(row) for row in grid.values()):
        raise ValueError("Expected the four repair states on each axis")
    counts = {(a, b): grid[a][b] for a in STATES for b in STATES}
    if any(type(v) is not int or v < 0 for v in counts.values()):
        raise ValueError("Expected nonnegative integer counts")
    return counts


def repair_changes(study, grids, *, arms=ARMS):
    """Check each fixed-error grid against both runs. A changed retry can still fail."""
    names = {f"{a}-to-{b}": (a, b) for a, b in combinations(arms, 2)}
    if not isinstance(grids, dict) or set(grids) != set(names):
        raise ValueError("Supply one transition table per pair, in arm order")
    seeds = {str(s) for s in study["training_seeds"]}
    outcomes = {}
    marginal = {}
    for name, pair in names.items():
        table = grids[name]
        if (
            not isinstance(table, dict)
            or set(table) != {"by_seed", "pooled"}
            or not isinstance(table["by_seed"], dict)
            or set(table["by_seed"]) != seeds
        ):
            raise ValueError("Include every training seed and the pooled table")
        pooled = _cells(table["pooled"])
        summed = dict.fromkeys(pooled, 0)
        for seed, grid in table["by_seed"].items():
            counts = _cells(grid)
            for k, v in counts.items():
                summed[k] += v
            for axis, arm in enumerate(pair):
                key = arm + seed
                run = study["runs"][key]
                observed = [sum(v for k, v in counts.items() if k[axis] == x) for x in STATES]
                if (
                    sum(observed) != run["fixed_eligible"]
                    or sum(observed[:2]) != run["fixed_copies"]
                    or sum(observed[1::2]) != run["fixed"]
                    or observed != marginal.setdefault(key, observed)
                ):
                    raise ValueError(f"Inconsistent fixed-failure counts for {key}")
        if summed != pooled:
            raise ValueError("Pooled repairs do not equal their per-seed sum")
        outcomes[name] = dict(
            failed_copies=sum(v for (a, b), v in pooled.items() if a == "copy_failed"),
            changed=pooled["copy_failed", "different_failed"]
            + pooled["copy_failed", "different_passed"],
            changed_and_passed=pooled["copy_failed", "different_passed"],
            gained=sum(
                v for (a, b), v in pooled.items() if a.endswith("_failed") and b.endswith("_passed")
            ),
            lost=sum(
                v for (a, b), v in pooled.items() if a.endswith("_passed") and b.endswith("_failed")
            ),
        )
    return outcomes


def display(study):
    lines = [
        "| Arm and seed | First | First timeouts | Own repairs | Final | Fixed repairs | Fixed copies | Fixed timeouts |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, c in study["runs"].items():
        lines.append(
            f"| {m} | {c['first']}/{c['tasks']} | {c['first_timeouts']} | "
            f"{c['own']}/{c['eligible']} | {c['final']}/{c['tasks']} | "
            f"{c['fixed']}/{c['fixed_eligible']} | {c['fixed_copies']} | {c['fixed_timeouts']} |"
        )
    lines.extend(
        [
            "",
            "Mean rate changes in percentage points with 95% contest intervals.",
            "",
            "| Candidate minus control | First | Fixed repairs | Final | First timeouts |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, stats in study["contrasts"].items():
        cells = []
        for key in MEASURES[:4]:
            value = stats["delta_pp"].get(key)
            interval = stats["ci95_pp"].get(key)
            cell = f"{value:+.2f}" if value is not None else "n/a"
            if interval:
                cell += f" [{interval[0]:+.2f}, {interval[1]:+.2f}]"
            cells.append(cell)
        lines.append("| " + " | ".join([label, *cells]) + " |")
    if "repairs" in study:
        lines.extend(
            [
                "",
                "On the same frozen failures, did the second model change a failed copy?",
                "",
                "| Pair | Failed copies | Changed | Changed and passed | All gains | All losses |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, row in study["repairs"].items():
            lines.append(
                f"| {name} | {row['failed_copies']} | {row['changed']} | "
                f"{row['changed_and_passed']} | {row['gained']} | {row['lost']} |"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path, help="Anonymous dev counts exported by matrix.py")
    parser.add_argument(
        "--arms",
        nargs=3,
        default=ARMS,
        metavar=("CONTROL", "SECOND", "THIRD"),
        help="Three method names without seeds, for example dpo rpo simpo",
    )
    parser.add_argument(
        "--transitions", type=Path, help="Check per-seed repair tables for the same frozen errors"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    study = summarize(json.loads(args.matrix.read_text(encoding="utf-8")), arms=args.arms)
    if args.transitions:
        grids = json.loads(args.transitions.read_text(encoding="utf-8"))
        study["repairs"] = repair_changes(study, grids, arms=args.arms)
    print(json.dumps(study, indent=2) if args.json else display(study))


if __name__ == "__main__":
    main()
