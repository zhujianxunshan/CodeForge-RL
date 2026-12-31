"""Task coverage, attempt-level outcomes and controlled repair comparisons."""

import math
import random
from collections import Counter, defaultdict
from statistics import mean

from .io import validate
from .protocol import checks, separate_retry_adapter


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
    hidden_statuses = Counter(
        r["first"]["status"] for r in rows if r["first"]["public_ok"] and not _pass(r["first"])
    )
    ids = {r["id"] for r in rows}
    covered = {r["id"] for r in rows if _pass(r["first"])}
    final_covered = covered | {r["id"] for r in retried if _pass(r["repair"])}
    return {
        "tasks": len(ids),
        "attempts": len(rows),
        "first_passes": first,
        "first_rate": first / len(rows),
        "first_covered_tasks": len(covered),
        "coverage": len(covered) / len(ids),
        "visible_failures": visible,
        "hidden_only_failures": hidden_only,
        "hidden_only_statuses": dict(hidden_statuses),
        "public_timeouts": statuses["timeout"] - hidden_statuses["timeout"],
        "hidden_timeouts": hidden_statuses["timeout"],
        "first_statuses": dict(statuses),
        "first_timeout_rate": statuses["timeout"] / len(rows),
        "retry_strategy": strategy,
        "retries_attempted": len(retried),
        "retry_statuses": dict(Counter(r["repair"]["status"] for r in retried)),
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
        "final_covered_tasks": len(final_covered),
        "final_coverage": len(final_covered) / len(ids),
        "final_rate": (first + extra) / len(rows),
    }


def _index(rows):
    return {(r["id"], r["trial"]): r for r in rows}


def _transitions(left, right):
    """Count paired trials, distinguishing final wins from first-answer regressions."""
    gains, losses, changed = Counter(), Counter(), Counter()
    for key, row in left.items():
        old = right[key]
        before, after = old["first"]["status"], row["first"]["status"]
        if before == "pass" and after != "pass":
            losses[after] += 1
        if after == "pass" and before != "pass":
            gains[before] += 1
        a = _pass(old["first"]) or _pass(old.get("repair"))
        b = _pass(row["first"]) or _pass(row.get("repair"))
        changed[
            {
                (True, True): "kept",
                (False, False): "neither",
                (False, True): "gained",
                (True, False): "lost",
            }[a, b]
        ] += 1
    return {
        "first_gains_by_previous_error": dict(gains),
        "first_losses_by_new_error": dict(losses),
        "final": {k: changed[k] for k in ("kept", "gained", "lost", "neither")},
    }


def _repair_changes(left, right):
    """Count paired repair outcomes. Even an unchanged program can pass on a rerun."""
    labels = ("copy_failed", "copy_passed", "different_failed", "different_passed")
    grid = {before: dict.fromkeys(labels, 0) for before in labels}

    def cell(row):
        retry = row["repair"]
        copied = row["first"]["code"].strip() == retry["code"].strip()
        return ("copy" if copied else "different") + ("_passed" if _pass(retry) else "_failed")

    for key, row in left.items():
        if row.get("repair") is not None:
            grid[cell(right[key])][cell(row)] += 1
    return grid


def copy_caption(comparison):
    """Summarize the failed copies from the baseline on identical inputs."""
    changes = comparison.get("transitions", {}).get("repairs")
    if not changes:
        return ""
    counts = changes["copy_failed"]
    total = sum(counts.values())
    if not total:
        return ""
    different = counts["different_passed"] + counts["different_failed"]
    note = (
        f"The baseline copied a failing program and failed again on {total:,} "
        f"{'retry' if total == 1 else 'retries'}. Of these, the current run changed "
        f"{different:,} and fixed {counts['different_passed']:,} with a different answer."
    )
    if counts["copy_passed"]:
        note += (
            f" Another {counts['copy_passed']:,} passed with unchanged text."
            " Check execution stability."
        )
    return note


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
        for k in ("first_rate", "final_rate", "coverage", "final_coverage", "first_timeout_rate")
    }
    if same:
        key = "repair_task_macro" if fixed_repairs else "retry_task_macro"
        deltas[key] = 100 * (current["retry_task_macro"] - before["retry_task_macro"])
    transitions = _transitions(left, right)
    if fixed_repairs:
        transitions["repairs"] = _repair_changes(left, right)
    first_ids = {r["id"] for r in rows if _pass(r["first"])}
    old_ids = {r["id"] for r in baseline if _pass(r["first"])}
    return {
        "delta_pp": deltas,
        "fixed_inputs": same,
        "fixed_repairs": fixed_repairs,
        "transitions": transitions,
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
        final_new = new + sum(_pass(a.get("repair")) for a, _ in pairs)
        final_old = old + sum(_pass(b.get("repair")) for _, b in pairs)
        timeouts = sum(
            (a["first"]["status"] == "timeout") - (b["first"]["status"] == "timeout")
            for a, b in pairs
        )
        blocks.append(
            (
                len(pairs),
                new - old,
                new - old + extra,
                bool(new) - bool(old),
                bool(final_new) - bool(final_old),
                timeouts,
            )
        )
        count = sum(a.get("repair") is not None for a, _ in pairs)
        if comparison["fixed_inputs"] and count:
            retries.append(extra / count)
    intervals = {}
    if len(blocks) >= 2:
        first, final, coverage, final_coverage, timeouts = [], [], [], [], []
        for _ in range(draws):
            sampled = rng.choices(blocks, k=len(blocks))
            total, a, b, c, d, t = map(sum, zip(*sampled))
            first.append(100 * a / total)
            final.append(100 * b / total)
            coverage.append(100 * c / len(blocks))
            final_coverage.append(100 * d / len(blocks))
            timeouts.append(100 * t / total)
        intervals.update(
            first_rate=_interval(first),
            final_rate=_interval(final),
            coverage=_interval(coverage),
            final_coverage=_interval(final_coverage),
            first_timeout_rate=_interval(timeouts),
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


def _sample_counts(rows, protocol):
    """Read the sampling schedule. The batch recipe may prepend a greedy first attempt."""
    decode = protocol.get("first_decode") or {}
    batch = decode.get("batch", {})
    schedule = batch.get("schedule", "sample")
    if decode.get("temperature", 0) <= 0 or schedule not in ("sample", "greedy-then-sample"):
        raise ValueError("pass@k requires recorded first-answer sampling at positive temperature")
    skip = int(schedule == "greedy-then-sample")
    grouped = defaultdict(dict)
    for r in rows:
        grouped[r["id"]][r["trial"]] = _pass(r["first"])
    trials = batch.get("trials", len(next(iter(grouped.values()))))
    counts = []
    for name in sorted(grouped):
        block = grouped[name]
        if len(block) != trials or max(block) != trials - 1:
            raise ValueError("pass@k needs equal, consecutive trial numbers starting at zero")
        counts.append(sum(block.values()) - (block[0] if skip else 0))
    return (trials - skip, bool(skip)), counts


def _sampled_first(rows, baseline, protocols, ks, draws, seed):
    new, old = protocols or ({}, {})
    schedule, counts = _sample_counts(rows, new)
    n, skipped = schedule
    if (
        not isinstance(ks, (tuple, list))
        or not ks
        or any(type(k) is not int or not 1 <= k <= n for k in ks)
        or len(set(ks)) != len(ks)
    ):
        raise ValueError(f"pass@k needs distinct integers between 1 and {n} sampled answers")
    if baseline is not None:
        other, reference = _sample_counts(baseline, old)
        if other != schedule:
            raise ValueError("pass@k requires matching sampling schedules")
    estimates = []
    for k in ks:
        # Chen et al. (2021), Eq. 1. Use exact integers before a single division.
        total = math.comb(n, k)

        def chance(passes, k=k, total=total):
            return (total - math.comb(n - passes, k)) / total

        current = list(map(chance, counts))
        item = dict(k=k, current=mean(current))
        if baseline is not None:
            before = list(map(chance, reference))
            differences = [100 * (a - b) for a, b in zip(current, before)]
            item.update(baseline=mean(before), delta_pp=mean(differences))
            if draws and len(counts) >= 2:
                rng = random.Random(seed)
                item["ci95_pp"] = _interval(
                    [
                        sum(rng.choices(differences, k=len(counts))) / len(counts)
                        for _ in range(draws)
                    ]
                )
        estimates.append(item)
    return dict(samples_per_task=n, excluded_greedy=skipped, estimates=estimates)


def report(
    rows, baseline=None, *, bootstrap=0, seed=17, protocols=None, strict=False, pass_at=None
):
    """Return fractions on [0, 1], counts and optional paired changes in percentage points."""
    validate(rows)
    if type(bootstrap) is not int or (bootstrap and not 100 <= bootstrap <= 10000):
        raise ValueError("--bootstrap must be zero or between 100 and 10000")
    if bootstrap and baseline is None:
        raise ValueError("--bootstrap needs a paired --baseline")
    if strict and baseline is None:
        raise ValueError("--strict needs a paired --baseline")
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
        if protocols and separate_retry_adapter(protocols[0]):
            metrics["separate_retry_adapter"] = True
        if baseline is not None:
            original = [r for r in baseline if r["split"] == split]
            metrics["baseline"] = _summarize(original)
            metrics["comparison"] = _compare(
                here, original, metrics["current"], metrics["baseline"]
            )
            review = checks(here, metrics["current"], metrics["baseline"], protocols)
            metrics["comparison"]["comparability"] = review
            if strict and review["warnings"]:
                raise ValueError(f"--strict rejected {split}. " + ". ".join(review["warnings"]))
            if bootstrap:
                comparison = metrics["comparison"]
                comparison["bootstrap"] = _bootstrap(here, original, comparison, bootstrap, seed)
        if pass_at is not None:
            metrics["sampled_first"] = _sampled_first(
                here,
                original if baseline is not None else None,
                protocols,
                pass_at,
                bootstrap,
                seed,
            )
        result[split] = metrics
    return {"splits": result}


def _pct(x):
    return "—" if x is None else f"{100 * x:.2f}%"


def sampling_caption(data):
    note = " Greedy trial zero excluded." if data["excluded_greedy"] else ""
    return f"{data['samples_per_task']} sampled first answers per task. Retries excluded.{note}"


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
        if data.get("separate_retry_adapter") and "comparison" not in data:
            parts.extend(["This two-stage policy uses a separate adapter for retries.", ""])
        if "sampled_first" in data:
            sampled = data["sampled_first"]
            parts.extend([sampling_caption(sampled), ""])
            for point in sampled["estimates"]:
                line = f"- pass@{point['k']} "
                if "baseline" in point:
                    line += f"{_pct(point['baseline'])} → "
                line += _pct(point["current"])
                if "delta_pp" in point:
                    line += f" ({point['delta_pp']:+.2f} pp)"
                if "ci95_pp" in point:
                    low, high = point["ci95_pp"]
                    line += f" [95% interval {low:+.2f}, {high:+.2f}] pp"
                parts.append(line)
            parts.append("")
        if any(m["first_statuses"].get("timeout") for _, m in summaries):
            parts.extend(
                [
                    "| First-answer timeouts | On public tests | After passing public tests |",
                    "| --- | ---: | ---: |",
                ]
                + [
                    f"| {name} | {m['public_timeouts']} | {m['hidden_timeouts']} |"
                    for name, m in summaries
                ]
                + [""]
            )
        if "comparison" in data:
            comp = data["comparison"]
            review = comp["comparability"]
            parts.extend([f"**Comparison settings: {review['status']}.**", ""])
            if review["warnings"]:
                parts.extend(
                    ["> Descriptive differences only. " + ". ".join(review["warnings"]) + ".", ""]
                )
            for note in review["notes"]:
                parts.extend([note + ".", ""])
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
                if caption := copy_caption(comp):
                    parts.extend(["", caption])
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
