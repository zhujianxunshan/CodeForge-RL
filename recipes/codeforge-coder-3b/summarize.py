"""Recompute attempt counts, paired repair rates and intervals from anonymous contest groups."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean

from compare import FIELDS, _percentile, bootstrap, validate_counts


def sampled_pass_at(groups, ks, draws=10000, seed=17):
    """Task-average pass@k on sampled first answers, excluding trial zero and retries."""
    validate_counts(groups)
    n = groups[0][0]["base"]["attempts"] - 1
    if (
        not ks
        or any(type(k) is not int or not 1 <= k <= n for k in ks)
        or len(set(ks)) != len(ks)
        or n > 99
        or type(draws) is not int
        or not 100 <= draws <= 10000
    ):
        raise ValueError(f"Use distinct k in 1..{n} with 1 to 99 samples and 100 to 10000 draws")

    def score(row, k):
        # Fraction of size-k subsets containing a pass (Chen et al., 2021, Eq. 1).
        failed = n - (row["first"] - row["greedy"])
        return 1 - math.comb(failed, k) / math.comb(n, k)

    tasks = sum(map(len, groups))
    blocks = []
    points = []
    for k in ks:
        pairs = [
            tuple(sum(score(r[label], k) for r in group) for label in ("base", "adapter"))
            for group in groups
        ]
        a, b = (sum(col) / tasks for col in zip(*pairs))
        points.append(dict(k=k, base=a, adapter=b, delta_pp=100 * (b - a)))
        blocks.append([b - a for a, b in pairs])
    contests = list(zip(map(len, groups), *blocks))
    samples = [[] for _ in ks]
    rng = random.Random(seed)
    for _ in range(draws):
        size, *changes = map(sum, zip(*rng.choices(contests, k=len(contests))))
        for buffer, delta in zip(samples, changes):
            buffer.append(100 * delta / size)
    for item, buffer in zip(points, samples):
        buffer.sort()
        item["ci95_pp"] = (
            [_percentile(buffer, q) for q in (0.025, 0.975)] if len(contests) > 1 else None
        )
    return dict(samples_per_task=n, tasks=tasks, draws=draws, seed=seed, estimates=points)


def aggregate(groups, draws=10000):
    paired = bootstrap(groups, draws=draws)
    data = [r for group in groups for r in group]
    output = {"paired": paired}
    for name in ("base", "adapter"):
        items = [r[name] for r in data]
        total = {key: sum(r[key] for r in items) for key in FIELDS}
        total["sampled"] = total["first"] - total["greedy"]
        total["sampled_attempts"] = total["attempts"] - len(data)
        total["covered"] = sum(r["first"] > 0 for r in items)
        total["final_covered"] = sum(r["first"] + r["fixed"] > 0 for r in items)
        total["final"] = total["first"] + total["fixed"]
        output[name] = total
    fixed = [r for r in data if "adapter_fixed" in r and r["base"]["eligible"]]
    a = [r["base"]["fixed"] for r in fixed]
    b = [r["adapter_fixed"] for r in fixed]
    output["fixed"] = (
        {
            "attempts": output["base"]["eligible"],
            "tasks": len(fixed),
            "base_successes": sum(a),
            "adapter_successes": sum(b),
            "base_copies": output["base"]["copies"],
            "adapter_copies": sum(r["adapter_fixed_copies"] for r in fixed),
            "base_macro": mean(r["base"]["fixed"] / r["base"]["eligible"] for r in fixed)
            if fixed
            else None,
            "adapter_macro": mean(r["adapter_fixed"] / r["base"]["eligible"] for r in fixed)
            if fixed
            else None,
            "improved_tasks": sum(x < y for x, y in zip(a, b)),
            "regressed_tasks": sum(x > y for x, y in zip(a, b)),
            "tied_tasks": sum(x == y for x, y in zip(a, b)),
        }
        if "adapter_fixed" in data[0]
        else None
    )
    both = [r for r in data if r["base"]["first"] and r["adapter"]["first"]]
    output["coverage"] = {
        "shared": len(both),
        "gained": output["adapter"]["covered"] - len(both),
        "lost": output["base"]["covered"] - len(both),
        "base_shared_passes": sum(r["base"]["first"] for r in both),
        "adapter_shared_passes": sum(r["adapter"]["first"] for r in both),
    }
    return output


def display(summary):
    p = summary["paired"]
    f = summary["fixed"]
    a, b = summary["base"], summary["adapter"]

    def frac(x, n):
        return f"{x}/{n} ({100 * x / n:.2f}%)" if n else "—"

    def change(key):
        d = p["delta_pp"].get(key)
        interval = p["ci95_pp"].get(key)
        if d is None:
            return "—"
        if interval is None:
            return f"{d:+.2f}"
        return f"{d:+.2f} [{interval[0]:+.2f}, {interval[1]:+.2f}]"

    text = [
        f"{p['tasks']} tasks · {p['contests']} contests · {p['draws']:,} paired contest draws",
        "",
        "| Metric | Base | Adapter | Change in pp [95% interval] |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, key, n, delta in (
        ("Greedy first", "greedy", p["tasks"], "greedy_first"),
        ("All first attempts", "first", a["attempts"], "first_rate"),
        ("After one allowed repair", "final", a["attempts"], "final_rate"),
        ("First-answer coverage", "covered", p["tasks"], "coverage"),
        ("Coverage after one allowed repair", "final_covered", p["tasks"], "final_coverage"),
        ("First-answer timeouts", "timeouts", a["attempts"], "first_timeout_rate"),
    ):
        text.append(f"| {label} | {frac(a[key], n)} | {frac(b[key], n)} | {change(delta)} |")
    if f is None:
        text.extend(["", "Each model retried its own failures. No frozen-error run was supplied."])
    elif f["tasks"]:
        text.append(
            f"| Fixed repair, task mean | {100 * f['base_macro']:.2f}% | "
            f"{100 * f['adapter_macro']:.2f}% | {change('fixed_repair_macro')} |"
        )
        text.extend(
            [
                "",
                f"Fixed comparison on {f['attempts']} visible failures over {f['tasks']} tasks. "
                f"Successes changed from {f['base_successes']} to {f['adapter_successes']}, "
                f"unchanged submissions from {f['base_copies']} to {f['adapter_copies']}.",
            ]
        )
    if "sampled_pass_at" in summary:
        text.extend(
            [
                "",
                "Sampled first answers only. Greedy trial and repairs excluded.",
                "",
                "| Budget | Base | Adapter | Change in pp [95% interval] |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for point in summary["sampled_pass_at"]["estimates"]:
            interval = point["ci95_pp"]
            bounds = f" [{interval[0]:+.2f}, {interval[1]:+.2f}]" if interval else ""
            text.append(
                f"| pass@{point['k']} | {point['base']:.2%} | {point['adapter']:.2%} | {point['delta_pp']:+.2f}{bounds} |"
            )
    return "\n".join(text) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path)
    parser.add_argument(
        "--pass-at",
        type=int,
        nargs="+",
        metavar="K",
        help="Estimate pass@k from sampled first answers after one greedy trial",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit all reconstructed metrics and intervals"
    )
    args = parser.parse_args()
    counts = json.loads(args.counts.read_text(encoding="utf-8"))
    try:
        result = aggregate(counts)
        if args.pass_at:
            result["sampled_pass_at"] = sampled_pass_at(counts, args.pass_at)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(display(result), end="")
