"""Rebuild the repair-transfer diagnostic from anonymous paired contest counts."""

import json
import math
import random
from pathlib import Path

import heldout
import matrix
from compare import _percentile

REFERENCE = "p3solver"
CANDIDATES = ("simpo", "p4copy")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def selection(root, data):
    """Verify the two choices using only the four development studies."""
    plan = read(root / "results/external/checkpoints.json")
    choice = heldout.verify_development(root, plan)
    if choice["families"][choice["main"]] != [REFERENCE + str(s) for s in heldout.SEEDS]:
        raise ValueError("Unexpected solver family")
    recipes = {}
    for code, (directory, arms) in heldout.STUDIES.items():
        earlier = read(root / "results" / directory / "matrix.json")
        counts = matrix.totals(earlier)
        for arm in arms:
            name = (code if code in ("p3", "p4") else "") + arm
            cells = ["base/" + arm + str(s) for s in heldout.SEEDS]
            recipes[name] = {
                k: sum(counts[c][k] for c in cells)
                for k in ("copies", "repaired", "retry_timeouts")
            }
            if name in (*CANDIDATES, REFERENCE):
                updated = ["base/" + name + str(s) for s in heldout.SEEDS]
                if name == REFERENCE:
                    for s in heldout.SEEDS:
                        target = name + str(s)
                        model = arm + str(s)
                        cells.append(model + "/" + model)
                        updated.append(target + "/" + target)
                if heldout._projection(data, updated) != heldout._projection(earlier, cells):
                    raise ValueError(f"Reused development counts changed for {name}")

    def rank(name):
        row = recipes[name]
        return (-row["repaired"], row["retry_timeouts"], name)

    best = min(recipes, key=rank)
    clean = min((k for k in recipes if recipes[k]["copies"] == 0), key=rank)
    if len(recipes) != 11 or (best, clean) != CANDIDATES:
        raise ValueError("Expected the best fixed repairer and the best without copies")
    return recipes


ERRORS = (
    "solver_repair",
    "solver_copies",
    "solver_timeouts",
    "fixed",
    "fixed_copies",
    "fixed_timeouts",
)
METRICS = ("first", "final", "first_timeouts", *ERRORS)
DIRECTIONS = ("baseline", "current", "gained", "lost")
DENOMS = ("attempts", "solver_errors", "fixed_errors")


def numbers(block, index, candidate, seed, overlap):
    """Derive the two margins and both directions of change in one contest."""
    solver, other = (arm + str(seed) for arm in (REFERENCE, candidate))

    def policy(name):
        own = block[index[solver + "/" + name]]
        fixed = block[index["base/" + name]]
        return [own[1], own[1] + own[6], own[4] + own[5], *own[6:], *fixed[6:]]

    left, right = policy(solver), policy(other)
    own = block[index[solver + "/" + solver]]
    fixed = block[index["base/" + solver]]
    n, failures, frozen = own[0], own[2], fixed[2]
    if len(overlap) != len(ERRORS):
        raise ValueError("Expected all six retry overlap counts")
    both = [left[0], left[0] + overlap[0], left[2], *overlap]
    limits = [n] * 3 + [failures] * 3 + [frozen] * 3
    for old, new, common, total in zip(left, right, both, limits):
        if type(common) is not int or not max(0, old + new - total) <= common <= min(old, new):
            raise ValueError("Infeasible paired overlap counts")
    return (
        n,
        failures,
        frozen,
        *left,
        *right,
        *(b - c for b, c in zip(right, both)),
        *(a - c for a, c in zip(left, both)),
    )


def aggregate(rows):
    return tuple(map(sum, zip(*rows)))


def changes(row):
    n, solver, frozen = row[:3]
    length = len(METRICS)
    denominators = [n] * 3 + [solver] * 3 + [frozen] * 3
    values = {}
    for i, (metric, den) in enumerate(zip(METRICS, denominators), start=3):
        if den:
            values[metric] = 100 * (row[i + length] - row[i]) / den
    if solver and frozen:
        values["repair_gain_gap"] = values["solver_repair"] - values["fixed"]
    return values


def equal(a, b):
    return type(a) in (int, float) and math.isclose(a, b, abs_tol=1e-10, rel_tol=0)


def reconcile(row, proof):
    expected = changes(row)
    gap = expected.pop("repair_gain_gap")
    if (
        [proof[k] for k in DENOMS] != list(row[:3])
        or set(proof["delta_pp"]) != set(METRICS)
        or not equal(proof["repair_gain_gap_pp"], gap)
        or any(not equal(proof["delta_pp"][k], v) for k, v in expected.items())
    ):
        raise ValueError("Mismatched denominators or changes")
    for i, direction in enumerate(DIRECTIONS):
        start = 3 + i * len(METRICS)
        if proof[direction] != dict(zip(METRICS, row[start:])):
            raise ValueError(f"Mismatch in {direction} counts")


def summarize(data, candidate, joint, report):
    """Keep all seeds and error pools together in every resampled contest."""
    index = {key: i for i, key in enumerate(data["cells"])}
    seeds = heldout.SEEDS
    earlier = joint["both"][candidate]
    if (
        joint["fields"] != list(ERRORS)
        or joint["seeds"] != list(seeds)
        or len(earlier) != len(data["contests"])
        or any(len(r) != len(seeds) for r in earlier)
        or report["version"] != 1
        or report["strategy"] != "repair"
        or report["split"] != "dev"
        or report["tasks"] != 176
        or report["trials_per_task"] != 1
        or report["distinct_policies"] != {"baseline": 3, "current": 3}
        or [row["training_seed"] for row in report["runs"]] != list(seeds)
    ):
        raise ValueError("Unexpected role settings")
    per_seed = []
    for i, seed in enumerate(seeds):
        values = [
            numbers(block, index, candidate, seed, common[i])
            for block, common in zip(data["contests"], earlier)
        ]
        row = aggregate(values)
        if row[:3] != (176, (139, 136, 138)[i], 149):
            raise ValueError("Changed error pools")
        reconcile(row, report["runs"][i])
        per_seed.append(values)
    blocks = [aggregate(rows) for rows in zip(*per_seed)]
    pooled = aggregate(blocks)
    reconcile(pooled, report["pooled"])
    point = changes(pooled)
    boot = report["bootstrap"]
    if (
        boot["draws"] != 10000
        or boot["groups"] != 144
        or boot["unit"] != "group"
        or boot["seed"] != 17
        or boot["groups_with_solver_errors"] != sum(b[1] > 0 for b in blocks)
        or boot["groups_with_fixed_errors"] != sum(b[2] > 0 for b in blocks)
        or set(boot["ci95_pp"]) != set(point)
        or set(boot["usable_draws"]) != set(point)
    ):
        raise ValueError("Unexpected bootstrap settings")
    samples = {key: [] for key in point}
    rng = random.Random(17)
    # The bootstrap needs only denominators and two margins.
    margins = [b[: 3 + 2 * len(METRICS)] for b in blocks]
    for _ in range(10000):
        for key, change in changes(aggregate(rng.choices(margins, k=len(margins)))).items():
            samples[key].append(change)
    out = {}
    for key, values in samples.items():
        values.sort()
        ci = [_percentile(values, q) for q in (0.025, 0.975)]
        observed = boot["ci95_pp"][key]
        if (
            len(values) != boot["usable_draws"][key]
            or len(observed) != 2
            or any(not equal(a, b) for a, b in zip(observed, ci))
        ):
            raise ValueError(f"Different interval for {candidate} and {key}")
        out[key] = {"change": point[key], "draws": len(values), "ci95": ci}
    return out


def verify(root):
    folder = root / "results/roles"
    data = read(folder / "matrix.json")
    joint = read(folder / "overlap.json")
    counts = matrix.totals(data)
    expected = {
        solver + "/" + arm + str(s)
        for s in heldout.SEEDS
        for solver in ("base", REFERENCE + str(s))
        for arm in (REFERENCE, *CANDIDATES)
    }
    if (
        data["split"] != "dev"
        or set(counts) != expected
        or len(data["contests"]) != 144
        or set(joint["both"]) != set(CANDIDATES)
    ):
        raise ValueError("Expected the complete development matrix")
    selection(root, data)
    return {c: summarize(data, c, joint, read(folder / (c + ".json"))) for c in CANDIDATES}


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(verify(Path(__file__).resolve().parent), indent=2))
