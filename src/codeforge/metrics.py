"""Task coverage, attempt-level outcomes and controlled repair comparisons."""

import random
from collections import Counter, defaultdict
from statistics import mean

from .io import validate


def _pass(result):
    return result is not None and result["status"] == "pass"


def _ratio(count, total):
    return count / total if total else None


def _task_retry_rate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["id"]].append(_pass(row["repair"]))
    return mean(mean(g) for g in groups.values()) if groups else None


def _summarize(rows):
    retried = [r for r in rows if r.get("repair") is not None]
    repaired = [r for r in retried if r.get("retry_strategy", "repair") == "repair"]
    policies = {r.get("retry_strategy", "repair") for r in retried}
    strategy = next(iter(policies)) if len(policies) == 1 else ("mixed" if policies else "none")
    first = sum(_pass(r["first"]) for r in rows)
    extra = sum(_pass(r["repair"]) for r in retried)
    fixes = sum(_pass(r["repair"]) for r in repaired)
    copied = sum(r["first"]["code"].strip() == r["repair"]["code"].strip() for r in retried)
    visible = sum(not r["first"]["public_ok"] and r["first"]["status"] != "invalid" for r in rows)
    statuses = Counter(r["first"]["status"] for r in rows)
    hidden_only = sum(r["first"]["public_ok"] and not _pass(r["first"]) for r in rows)
    ids = {r["id"] for r in rows}
    covered = {r["id"] for r in rows if _pass(r["first"])}
    return {
        "tasks": len(ids),
        "attempts": len(rows),
        "first_passes": first,
        "first_rate": first / len(rows),
        "first_covered_tasks": len(covered),
        "coverage": len(covered) / len(ids),
        "visible_failures": visible,
        "hidden_only_failures": hidden_only,
        "first_statuses": dict(statuses),
        "first_timeout_rate": statuses["timeout"] / len(rows),
        "retry_strategy": strategy,
        "retries_attempted": len(retried),
        "retry_passes": extra,
        "retry_rate": _ratio(extra, len(retried)),
        "retry_task_macro": _task_retry_rate(retried),
        "repairs_attempted": len(repaired),
        "repair_passes": fixes,
        "repair_rate": _ratio(fixes, len(repaired)),
        "repair_task_macro": _task_retry_rate(repaired),
        "copies": copied,
        "copy_rate": _ratio(copied, len(retried)),
        "final_passes": first + extra,
        "final_rate": (first + extra) / len(rows),
    }


def _index(rows):
    return {(r["id"], r["trial"]): r for r in rows}


def _compare(rows, baseline, current, before):
    left = _index(rows)
    right = _index(baseline)
    if left.keys() != right.keys() or any(left[k]["problem"] != right[k]["problem"] for k in left):
        raise ValueError("Comparisons require matching problem IDs, text, splits and trial numbers")
    if any(left[k].get("cases_sha256") != right[k].get("cases_sha256") for k in left):
        raise ValueError(
            "Comparisons require matching test cases. Rejudge both inputs with the same catalog"
        )
    # Identical first answers alone do not suffice. The eligible repairs must match too.
    same = (
        all(
            left[k]["first"] == right[k]["first"]
            and (left[k].get("repair") is None) == (right[k].get("repair") is None)
            for k in left
        )
        and current["retries_attempted"] > 0
    )
    fixed_repairs = same and current["retry_strategy"] == before["retry_strategy"] == "repair"
    deltas = {
        k: 100 * (current[k] - before[k])
        for k in ("first_rate", "final_rate", "coverage", "first_timeout_rate")
    }
    if same:
        key = "repair_task_macro" if fixed_repairs else "retry_task_macro"
        deltas[key] = 100 * (current["retry_task_macro"] - before["retry_task_macro"])
    first_ids = {r["id"] for r in rows if _pass(r["first"])}
    old_ids = {r["id"] for r in baseline if _pass(r["first"])}
    return {
        "delta_pp": deltas,
        "fixed_inputs": same,
        "fixed_repairs": fixed_repairs,
        "newly_solved": sorted(first_ids - old_ids),
        "lost": sorted(old_ids - first_ids),
        "regressions": [
            k for k, v in deltas.items() if (v > 0 if k == "first_timeout_rate" else v < 0)
        ],
    }


def _interval(draws):
    draws.sort()

    def quantile(q):
        at = (len(draws) - 1) * q
        i = int(at)
        return draws[i] + (at - i) * (draws[i + 1] - draws[i])

    return [quantile(0.025), quantile(0.975)]


def _bootstrap(rows, baseline, comparison, draws, seed):
    """Sample whole tasks with replacement, keeping trial pairs together."""
    rng = random.Random(seed)
    other = _index(baseline)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["id"]].append((row, other[row["id"], row["trial"]]))
    blocks, retries = [], []
    for name in sorted(grouped):
        pairs = grouped[name]
        new = sum(_pass(a["first"]) for a, _ in pairs)
        old = sum(_pass(b["first"]) for _, b in pairs)
        extra = sum(_pass(a.get("repair")) - _pass(b.get("repair")) for a, b in pairs)
        blocks.append((len(pairs), new - old, new - old + extra, bool(new) - bool(old)))
        count = sum(a.get("repair") is not None for a, _ in pairs)
        if comparison["fixed_inputs"] and count:
            retries.append(extra / count)
    intervals = {}
    if len(blocks) >= 2:
        first, final, coverage = [], [], []
        for _ in range(draws):
            sampled = rng.choices(blocks, k=len(blocks))
            total, a, b, c = map(sum, zip(*sampled))
            first.append(100 * a / total)
            final.append(100 * b / total)
            coverage.append(100 * c / len(blocks))
        intervals.update(
            first_rate=_interval(first), final_rate=_interval(final), coverage=_interval(coverage)
        )
    if len(retries) >= 2:
        key = "repair_task_macro" if comparison["fixed_repairs"] else "retry_task_macro"
        intervals[key] = _interval(
            [100 * sum(rng.choices(retries, k=len(retries))) / len(retries) for _ in range(draws)]
        )
    return {
        "draws": draws,
        "seed": seed,
        "tasks": len(blocks),
        "matched_retry_tasks": len(retries),
        "ci95_pp": intervals,
    }


def report(rows, baseline=None, *, bootstrap=0, seed=17):
    """Return fractions on [0, 1], counts and optional paired changes in percentage points."""
    validate(rows)
    if type(bootstrap) is not int or (bootstrap and not 100 <= bootstrap <= 10000):
        raise ValueError("--bootstrap must be zero or between 100 and 10000")
    if bootstrap and baseline is None:
        raise ValueError("--bootstrap needs a paired --baseline")
    if baseline is not None:
        validate(baseline)
        if {r["split"] for r in rows} != {r["split"] for r in baseline}:
            raise ValueError("Mismatched splits")
    result = {}
    for split in ("train", "dev", "test"):
        here = [r for r in rows if r["split"] == split]
        if not here:
            continue
        metrics = {"current": _summarize(here)}
        if baseline is not None:
            original = [r for r in baseline if r["split"] == split]
            metrics["baseline"] = _summarize(original)
            metrics["comparison"] = _compare(
                here, original, metrics["current"], metrics["baseline"]
            )
            if bootstrap:
                comparison = metrics["comparison"]
                comparison["bootstrap"] = _bootstrap(here, original, comparison, bootstrap, seed)
        result[split] = metrics
    return {"splits": result}


def _pct(x):
    return "—" if x is None else f"{100 * x:.2f}%"


def markdown(result):
    parts = [
        "# CodeForge evaluation",
        "",
        (
            "First and final success count each trial once. Coverage counts tasks with at least "
            "one correct first answer. A dash indicates zero eligible observations."
        ),
        "",
    ]
    for split, data in result["splits"].items():
        parts.extend(
            [
                f"## {split.title()}",
                "",
                "| Run | Tasks | Attempts | First | Final | Coverage | Timeouts |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        summaries = [(name.title(), data[name]) for name in ("baseline", "current") if name in data]
        for name, m in summaries:
            parts.append(
                f"| {name} | {m['tasks']} | {m['attempts']} | {_pct(m['first_rate'])} | "
                f"{_pct(m['final_rate'])} | {_pct(m['coverage'])} | {_pct(m['first_timeout_rate'])} |"
            )
        parts.extend(
            [
                "",
                (
                    "| Run | Strategy | First passes | Hidden-only failures | Retries | "
                    "Extra passes | Retry by task | Unchanged code |"
                ),
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, m in summaries:
            parts.append(
                f"| {name} | {m['retry_strategy']} | {m['first_passes']} | "
                f"{m['hidden_only_failures']} | {m['retries_attempted']} | "
                f"{m['retry_passes']} | {_pct(m['retry_task_macro'])} | {_pct(m['copy_rate'])} |"
            )
        parts.append("")
        if "comparison" in data:
            comp = data["comparison"]
            delta = comp["delta_pp"]
            parts.extend(
                [
                    (
                        f"First success changed by **{delta['first_rate']:+.2f} pp** and final success "
                        f"by **{delta['final_rate']:+.2f} pp**. The model gained coverage on "
                        f"{len(comp['newly_solved'])} tasks and lost it on {len(comp['lost'])}."
                    ),
                    "",
                ]
            )
            if comp["fixed_repairs"]:
                parts.append(
                    f"Identical failure inputs and retry mask. Task-averaged repair changed "
                    f"by **{delta['repair_task_macro']:+.2f} pp**."
                )
            elif comp["fixed_inputs"]:
                parts.append(
                    f"Retries used the same initial failures. Task-averaged retry success "
                    f"changed by **{delta['retry_task_macro']:+.2f} pp**."
                )
            else:
                parts.append(
                    "No matched fixed-failure comparison. The two runs may face different errors."
                )
            if "bootstrap" in comp:
                boot = comp["bootstrap"]
                parts.extend(
                    [
                        "",
                        (
                            f"Paired 95% intervals use {boot['draws']} task bootstrap draws. "
                            "A metric needs at least two eligible tasks."
                        ),
                        "",
                    ]
                )
                for key, (low, high) in boot["ci95_pp"].items():
                    parts.append(f"- {key.replace('_', ' ').title()} [{low:+.2f}, {high:+.2f}] pp")
            if comp["regressions"]:
                names = ", ".join(k.replace("_", " ") for k in comp["regressions"])
                parts.extend(["", f"**Review possible regressions in {names}.**"])
            parts.append("")
    parts.extend(
        [
            "## Reading these results",
            "",
            (
                "Final success retains correct first answers and adds successful retries. "
                "Retry by task gives each retried task equal weight. Timeouts refer to first answers. "
                "Changes are descriptive and may reflect sampling variation. Check that prompts, tests "
                "and decoding budgets match across runs."
            ),
            "",
        ]
    )
    return "\n".join(parts)
