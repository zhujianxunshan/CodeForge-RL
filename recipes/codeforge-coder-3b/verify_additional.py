"""Replay the secondary hidden-case audit with the primary trial paths held fixed."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import heldout
from compare import _percentile

FIELDS = ["first_both", "first_failed", "repair_both", "repair_failed"]
FAILURES = {"wrong_answer", "timeout", "runtime_error", "output_limit"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def natural(n):
    return type(n) is int and n >= 0


def read(fn):
    return json.loads(fn.read_text(encoding="utf-8"))


def check_catalog(folder):
    manifest = read(folder / "extra-selection.json")
    coverage = read(folder / "extra-coverage.json")
    prior = read(folder / "selection.json")
    items = manifest["selection"]
    tasks = {k for k, _ in items}
    lengths = Counter(str(len(indices)) for _, indices in items)
    require(
        manifest["original"] == prior["catalog_sha256"]
        and manifest["protocol"]
        == hashlib.sha256((folder / "extra-protocol.md").read_bytes()).hexdigest()
        and len(items) == len(tasks) == coverage["tasks"] == 96
        and all(
            natural(i) and 0 < len(a) <= 24 and len(a) == len(set(a)) and all(natural(x) for x in a)
            for i, a in items
        )
        and dict(lengths) == coverage["histogram"]
        and sum(len(a) for _, a in items) == coverage["cases"] == 1698
        and coverage["tasks_original"] == 416,
        "Unexpected extra-case selection",
    )


def check_phase(phase, original, both, failed):
    failures = phase["failures"]
    keys = {"original_passes", "audited", "passed_both", "uncovered", "retained"}
    require(
        set(phase) == keys | {"failures"}
        and all(natural(phase[k]) for k in keys)
        and set(failures) <= FAILURES
        and all(natural(v) for v in failures.values())
        and phase["original_passes"] == original
        and phase["audited"] == both + failed
        and phase["uncovered"] == original - both - failed
        and phase["passed_both"] == both
        and sum(failures.values()) == failed
        and phase["retained"] == original - failed,
        "Inconsistent coverage, failures or retained counts",
    )
    return Counter(failures)


def verify_policies(data, checks, counts):
    cells = data["cells"]
    meta = checks["audit"]
    policies = meta["policies"]
    observations = meta["unique_outcomes"]
    blocks = checks["contests"]
    require(
        checks["version"] == 1
        and checks["fields"] == FIELDS
        and checks["cells"] == cells
        and set(cells) == set(policies)
        and len(cells) == 30
        and len(blocks) == len(data["contests"]) == 285
        and meta["phases"] == ["first", "repair"]
        and meta["workers"] == 1
        and meta["timeout_seconds"] == 3
        and meta["extra_tasks"] == 96
        and meta["extra_cases"] == 1698
        and set(observations) <= FAILURES | {"pass"}
        and all(natural(v) for v in observations.values())
        and sum(observations.values()) == meta["unique_programs"]
        and natural(meta["unique_uncovered"])
        and meta["unique_original_passes"] == meta["unique_programs"] + meta["unique_uncovered"],
        "Incomplete extra-case results",
    )
    total = 0
    for old, (coverage, rows) in zip(data["contests"], blocks):
        n = old[0][0]
        require(
            natural(coverage) and coverage <= n and len(rows) == len(cells),
            "Invalid block",
        )
        total += coverage
        shared = {}
        for cell, prior, row in zip(cells, old, rows):
            solver = cell.split("/")[0]
            require(
                len(row) == len(FIELDS)
                and all(natural(v) for v in row)
                and sum(row[:2]) <= prior[1]
                and sum(row[2:]) <= prior[6]
                and sum(row) <= coverage
                and prior[1] + prior[6] - sum(row) <= n - coverage
                and shared.setdefault(solver, row[:2]) == row[:2],
                "Extra tests changed a solver or exceeded a contest margin",
            )
    require(total == 96, "Unexpected extra task count")
    attempts = Counter()
    for i, cell in enumerate(cells):
        f, x, r, y = map(sum, zip(*(rows[i] for _, rows in blocks)))
        p = policies[cell]
        old = counts[cell]
        first = check_phase(p["first"], old["first"], f, x)
        retry = check_phase(p["repair"], old["repaired"], r, y)
        final = check_phase(p["final"], old["final"], f + r, x + y)
        require(
            p["attempts"] == old["tasks"] == 416
            and p["covered_attempts"] == total
            and first + retry == final
            and (p["first"] == policies[cell.split("/")[0] + "/" + cell.split("/")[0]]["first"]),
            "Different first results, attempts or failure outcomes",
        )
        outcomes = final + Counter(pass_count=f + r, uncovered=p["final"]["uncovered"])
        attempts += outcomes
        for key, value in outcomes.items():
            limit = (
                meta["unique_uncovered"]
                if key == "uncovered"
                else observations.get("pass" if key == "pass_count" else key, 0)
            )
            require(value <= limit, "A run exceeds the distinct program count")
    for key, value in observations.items():
        require(
            value <= attempts["pass_count" if key == "pass" else key],
            "Unobserved distinct program",
        )
    require(
        meta["unique_uncovered"] <= attempts["uncovered"],
        "Unobserved uncovered program",
    )


def contrast(data, checks, positions):
    """Use the original contest order and resample all methods and seeds together."""
    blocks = []
    for original, (_, extra) in zip(data["contests"], checks["contests"]):
        delta = loss = 0
        for family, sign in (("p3", 1), ("p1", -1)):
            for i, _ in positions[family]:
                delta += sign * (original[i][1] + original[i][6])
                loss += sign * (extra[i][1] + extra[i][3])
        blocks.append((original[0][0] * 3, delta, delta - loss))

    def score(sample):
        n, prior, retained = map(sum, zip(*sample))
        return (100 * prior / n, 100 * retained / n)

    rng = random.Random(17)
    draws = [score(rng.choices(blocks, k=len(blocks))) for _ in range(10000)]
    result = {}
    for name, point, values in zip(("original", "retained"), score(blocks), zip(*draws)):
        ordered = sorted(values)
        result[name] = {
            "delta_pp": point,
            "ci95_pp": [_percentile(ordered, q) for q in (0.025, 0.975)],
        }
    return result


def summarize(data, plan, checks):
    counts, positions = heldout._common_cells(data, plan)
    require(
        plan["main"] == "p3"
        and plan["families"]["p3"][0] == "p3solver17"
        and plan["families"]["p1"][0] == "rpo17",
        "Wrong frozen contrast",
    )
    verify_policies(data, checks, counts)
    meta = checks["audit"]
    return {
        "primary": "p3-p1",
        "tasks": 416,
        "contests": 285,
        "draws": 10000,
        "seed": 17,
        "extra_tasks": meta["extra_tasks"],
        "extra_cases": meta["extra_cases"],
        "distinct": meta["unique_original_passes"],
        "uncovered": meta["unique_uncovered"],
        "outcomes": meta["unique_outcomes"],
        "final": contrast(data, checks, positions),
    }


def verify(root):
    folder = root / "results" / "external"
    check_catalog(folder)
    return summarize(
        read(folder / "matrix.json"),
        read(folder / "checkpoints.json"),
        read(folder / "additional.json"),
    )


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(verify(Path(__file__).resolve().parent), indent=2))
