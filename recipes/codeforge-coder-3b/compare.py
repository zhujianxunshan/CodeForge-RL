"""Paired first, final and fixed-failure comparisons for contest tasks."""

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = {"first", "greedy", "attempts", "eligible", "fixed", "copies", "timeouts"}


def _check(row):
    if not isinstance(row, dict) or set(row) != FIELDS:
        raise ValueError("Expected one complete set of counters per task and model")
    if any(type(v) is not int or v < 0 for v in row.values()):
        raise ValueError("Expected nonnegative integer counts")
    possible = row["attempts"] - row["first"]
    if (
        row["attempts"] < 1
        or row["greedy"] > min(1, row["first"])
        or row["first"] - row["greedy"] >= row["attempts"]
        or max(row["timeouts"], row["eligible"]) > possible
        or max(row["copies"], row["fixed"]) > row["eligible"]
    ):
        raise ValueError("Impossible first or repair counts")


def validate_counts(groups):
    if not isinstance(groups, list) or not groups:
        raise ValueError("Expected a nonempty list of contests")
    n = None
    for block in groups:
        if not isinstance(block, list) or not block:
            raise ValueError("Empty or malformed contest block")
        for row in block:
            if not isinstance(row, dict) or set(row) != {
                "base",
                "adapter",
                "adapter_fixed",
                "adapter_fixed_copies",
            }:
                raise ValueError("Unexpected count fields")
            for name in ("base", "adapter"):
                _check(row[name])
                if n is None:
                    n = row[name]["attempts"]
                if row[name]["attempts"] != n:
                    raise ValueError("Unequal sampling budgets")
            if any(
                type(row[k]) is not int or not 0 <= row[k] <= row["base"]["eligible"]
                for k in ("adapter_fixed", "adapter_fixed_copies")
            ):
                raise ValueError("Invalid fixed-repair counts")


def _group(rows, trials):
    from codeforge.io import validate
    from codeforge.pipeline import eligible

    tasks = defaultdict(dict)
    for r in validate(rows):
        if r["split"] != "test" or not r.get("cases_sha256"):
            raise ValueError("Expected held-out test records with case hashes")
        if (
            eligible(r["first"]) != (r.get("repair") is not None)
            or r.get("retry_strategy", "repair") != "repair"
        ):
            raise ValueError("Expected one repair on every observable failure")
        tasks[r["id"]][r["trial"]] = r
    if any(set(items) != set(range(trials)) for items in tasks.values()):
        raise ValueError("Each task must cover every configured trial exactly once")
    return tasks


def _counts(rows):
    def passed(r):
        return r is not None and r["status"] == "pass"

    group = list(rows.values())
    repairs = [r["repair"] for r in group if r.get("repair") is not None]
    return {
        "first": sum(passed(r["first"]) for r in group),
        "greedy": int(passed(rows[0]["first"])),
        "attempts": len(group),
        "eligible": len(repairs),
        "fixed": sum(passed(r) for r in repairs),
        "timeouts": sum(r["first"]["status"] == "timeout" for r in group),
        "copies": sum(
            r["first"]["code"].strip() == r["repair"]["code"].strip()
            for r in group
            if r.get("repair") is not None
        ),
    }


def paired(base, candidate, fixed, trials):
    """Return only anonymous counts. Never include an ID, source program or test in exports."""
    from codeforge.metrics import report

    a, b, c = (_group(rows, trials) for rows in (base, candidate, fixed))
    own = report(candidate, base)["splits"]["test"]
    same = report(fixed, base)["splits"]["test"]
    if not same["comparison"]["fixed_repairs"]:
        raise ValueError("The fixed comparison requires identical first verdicts and retry masks")
    contests = defaultdict(list)
    for key in sorted(a):
        match = re.fullmatch(r"cf/([0-9]+)/[^/]+", key)
        if not match:
            raise ValueError("Expected Codeforces task IDs of the form cf/contest/problem")
        counts = [_counts(rows[key]) for rows in (a, b, c)]
        contests[match.group(1)].append(
            {
                "base": counts[0],
                "adapter": counts[1],
                "adapter_fixed": counts[2]["fixed"],
                "adapter_fixed_copies": counts[2]["copies"],
            }
        )
    results = {
        "base": own["baseline"],
        "adapter": own["current"],
        "adapter_on_base": same["current"],
    }
    for label, rows in (("base", base), ("adapter", candidate), ("adapter_on_base", fixed)):
        results[label]["repair_statuses"] = dict(
            Counter(r["repair"]["status"] for r in rows if r.get("repair") is not None)
        )
    return list(contests.values()), results


def _percentile(values, q):
    at = (len(values) - 1) * q
    low = math.floor(at)
    return values[low] + (at - low) * (values[math.ceil(at)] - values[low])


def _block(rows):
    first = final = coverage = final_coverage = timeout = count = greedy = 0
    fixed = copies = 0.0
    for row in rows:
        a, b = row["base"], row["adapter"]
        n = a["attempts"]
        if b["attempts"] != n or n <= 0:
            raise ValueError("Unpaired attempt counts")
        first += (b["first"] - a["first"]) / n
        final += (b["first"] + b["fixed"] - a["first"] - a["fixed"]) / n
        coverage += bool(b["first"]) - bool(a["first"])
        final_coverage += bool(b["first"] + b["fixed"]) - bool(a["first"] + a["fixed"])
        greedy += b["greedy"] - a["greedy"]
        timeout += (b["timeouts"] - a["timeouts"]) / n
        if a["eligible"]:
            fixed += (row["adapter_fixed"] - a["fixed"]) / a["eligible"]
            copies += (row["adapter_fixed_copies"] - a["copies"]) / a["eligible"]
            count += 1
    return len(rows), first, final, coverage, greedy, timeout, count, fixed, copies, final_coverage


def _deltas(sample):
    n, a, b, c, d, e, m, f, g, h = map(sum, zip(*sample))
    out = dict(
        first_rate=100 * a / n,
        final_rate=100 * b / n,
        coverage=100 * c / n,
        final_coverage=100 * h / n,
        greedy_first=100 * d / n,
        first_timeout_rate=100 * e / n,
    )
    if m:
        out.update(fixed_repair_macro=100 * f / m, fixed_copy_macro=100 * g / m)
    return out


def bootstrap(contests, draws=10000, seed=17):
    """Resample whole contests. Divide by the number of eligible tasks in each draw."""
    if not contests or any(not c for c in contests) or not 100 <= draws <= 10000:
        raise ValueError("Expected contest groups and 100 to 10000 draws")
    validate_counts(contests)
    blocks = [_block(c) for c in contests]
    rng = random.Random(seed)
    values = defaultdict(list)
    for _ in range(draws):
        for k, v in _deltas(rng.choices(blocks, k=len(blocks))).items():
            values[k].append(v)
    fixed_contests = sum(b[6] > 0 for b in blocks)
    intervals = {}
    for k, v in values.items():
        if (fixed_contests if k.startswith("fixed_") else len(blocks)) >= 2:
            v.sort()
            intervals[k] = [_percentile(v, q) for q in (0.025, 0.975)]
    return {
        "contests": len(blocks),
        "tasks": sum(b[0] for b in blocks),
        "fixed_tasks": sum(b[6] for b in blocks),
        "fixed_contests": fixed_contests,
        "seed": seed,
        "draws": draws,
        "delta_pp": _deltas(blocks),
        "ci95_pp": intervals,
        "usable_draws": {k: len(v) for k, v in values.items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument(
        "--fixed", type=Path, help="Adapter repairs of the base model's frozen first answers"
    )
    p.add_argument("--counts", type=Path, help="Recompute intervals from exported contest counts")
    p.add_argument("--trials", type=int, default=9)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    sources = (args.base, args.adapter, args.fixed)
    if args.counts:
        if any(sources) or args.out:
            p.error("--counts takes no trial files or output directory")
        counts = json.loads(args.counts.read_text(encoding="utf-8"))
    else:
        if not all(sources) or not args.out or args.trials < 1:
            p.error("Supply --base, --adapter, --fixed, --out and a positive number of trials")
        from codeforge.io import dump, read_jsonl

        counts, metrics = paired(*(read_jsonl(f) for f in sources), args.trials)
        args.out.mkdir(parents=True, exist_ok=False)
        dump(args.out / "contest-counts.json", counts)
        dump(args.out / "summary.json", metrics)
    comparison = bootstrap(counts)
    if args.out:
        dump(args.out / "paired.json", comparison)
    print(json.dumps(comparison, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
