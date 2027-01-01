"""Check the reference filter and reconcile each P12 pass audit with its primary outcome."""

from collections import Counter

from verify_additional import FAILURES, check_phase, natural
from verify_breadth import digest, sha
from verify_replay import ANCHORS, ARMS, MODELS, SEEDS
from verify_stability import read, require, valid_counts

PLAN = "6c18b91f0cf4afb3e3dd420d8980f91d5d55b0ba"
PROTOCOL = "72dd68abc16b94592e3f5dd209fa5f52576204024f68283be6aa1abd34f1b1e4"
SELECTION = "f11cd16282a4d09205b930975880a26c774b19969898323fd0b766699d6c1f58"


def control(root):
    source = root / "results/coverage-replay"
    pool = read(source / "extra-selection.json")
    labels = read(source / "inputs.json")["labels"]["test"]
    result = read(source / "extra-control.json")
    text = (source / "extra-protocol.md").read_text(encoding="utf-8")
    require(
        sha(source / "extra-selection.json") == SELECTION
        and sha(source / "extra-protocol.md") == PROTOCOL
        and result["commit"] == PLAN
        and result["plan"] == PROTOCOL
        and all(pool[k] in text for k in ("primary", "extra", "labels"))
        and labels["file"] == pool["primary"]
        and labels["tasks"] == 240
        and result["original"] == pool["tasks"] == 228
        and pool["cases"] == 2671,
        "Unexpected supplementary input selection",
    )
    for entry in (pool, result):
        hist = entry["histogram"]
        sizes = entry["sources"]
        require(
            valid_counts(hist)
            and valid_counts(sizes)
            and all(
                k in {str(n) for n in range(1, 13)} and 0 < v <= pool["histogram"].get(k, 0)
                for k, v in hist.items()
            )
            and all(
                0 < v <= pool["sources"].get(k, 0) <= labels["sources"].get(k, 0)
                for k, v in sizes.items()
            )
            and sum(hist.values()) == sum(sizes.values()) == entry["tasks"] > 0
            and sum(int(k) * v for k, v in hist.items()) == entry["cases"],
            "Spare tests exceed candidate or primary counts",
        )
    outcomes = result["outcomes"]
    require(
        valid_counts(outcomes)
        and set(outcomes) <= FAILURES | {"pass"}
        and sum(outcomes.values()) == pool["tasks"]
        and outcomes["pass"] == result["tasks"]
        and digest(result["suites"])
        and digest(result["reference_verdicts"]),
        "Missing reference outcomes",
    )
    return result


def phase(row, old, prior, covered):
    checked = row["passed_both"]
    rejected = sum(row["failures"].values())
    counts = check_phase(row, old, checked, rejected)
    require(
        row["audited"] <= covered and row["uncovered"] <= prior - covered,
        "More passes than covered or uncovered tasks",
    )
    return counts + Counter({"pass": checked})


def reconcile(data, main, other):
    n = main["catalog"]["tasks"]
    covered = other["tasks"]
    unique = data["unique_outcomes"]
    require(
        data["phases"] == ["first", "repair"]
        and data["workers"] == 1
        and data["timeout_seconds"] == 3
        and data["extra_tasks"] == covered
        and data["extra_cases"] == other["cases"]
        and valid_counts(unique)
        and set(unique) <= FAILURES | {"pass"}
        and all(
            natural(data[k])
            for k in ("unique_programs", "unique_uncovered", "unique_original_passes")
        )
        and sum(unique.values()) == data["unique_programs"] > 0
        and data["unique_original_passes"] == data["unique_programs"] + data["unique_uncovered"],
        "Changed audit scope, judge or distinct program counts",
    )
    cells = data["policies"]
    require(
        set(cells)
        == {
            "x12" + name + "-" + kind
            for name in MODELS
            for kind in ("own", "fixed")
            if (name, kind) != ("base", "fixed")
        },
        "Incomplete set of audited policies",
    )
    total = Counter()
    gaps = 0
    records = {}
    shared = cells["x12base-own"]["first"]
    for name in MODELS:
        primary = main["runs"][name]
        own = cells["x12" + name + "-own"]
        fixed = own if name == "base" else cells["x12" + name + "-fixed"]
        require(fixed["first"] == shared, "Different base verdicts used in fixed trials")
        for record, first, repairs in (
            (own, primary["first"], primary["repaired"]),
            (fixed, main["catalog"]["base_first"], primary["fixed"]),
        ):
            require(
                record["attempts"] == n and record["covered_attempts"] == covered,
                "Changed task count",
            )
            a = phase(record["first"], first, n, covered)
            b = phase(record["repair"], repairs, n, covered)
            final = phase(record["final"], first + repairs, n, covered)
            require(
                a + b == final
                and not (final - Counter(unique))
                and record["final"]["uncovered"] <= data["unique_uncovered"],
                "New verdict does not reconcile with first and retry",
            )
        records[name] = dict(first=own["first"], final=own["final"], fixed=fixed["repair"])
        for row in (own["final"], fixed["repair"] if name != "base" else None):
            if row:
                total += Counter(row["failures"]) + Counter({"pass": row["passed_both"]})
                gaps += row["uncovered"]
    require(
        not (Counter(unique) - total) and gaps >= data["unique_uncovered"],
        "More distinct programs than recorded attempts",
    )
    groups = {arm: [arm + str(s) for s in SEEDS] for arm in ARMS}
    groups.update({arm: [arm] for arm in ANCHORS})
    pooled = {}
    for arm, members in groups.items():
        pooled[arm] = {}
        for metric in ("first", "final", "fixed"):
            rows = [records[m][metric] for m in members]
            result = {k: sum(v[k] for v in rows) for k in rows[0] if k != "failures"}
            result["failures"] = dict(sum((Counter(v["failures"]) for v in rows), Counter()))
            result["denominator"] = len(rows) * (
                main["catalog"]["fixed_n"] if metric == "fixed" else n
            )
            pooled[arm][metric] = result
    return dict(
        tasks=covered,
        cases=other["cases"],
        programs=data["unique_programs"],
        uncovered=data["unique_uncovered"],
        outcomes=unique,
        totals=pooled,
    )


def verify(root, main):
    other = control(root)
    data = read(root / "results/coverage-replay/extra-audit.json")
    return reconcile(data, main, other)
