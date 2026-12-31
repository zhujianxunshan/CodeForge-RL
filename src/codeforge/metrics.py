"""Task coverage, attempt-level outcomes and controlled repair comparisons."""
from collections import Counter, defaultdict
from statistics import mean

from .io import validate


def _pass(result):
    return result is not None and result["status"] == "pass"


def _ratio(count, total):
    return count / total if total else None


def _summarize(rows):
    repaired = [r for r in rows if r.get("repair") is not None]
    first = sum(_pass(r["first"]) for r in rows)
    extra = sum(_pass(r["repair"]) for r in repaired)
    copied = sum(r["first"]["code"].strip() == r["repair"]["code"].strip() for r in repaired)
    visible = sum(not r["first"]["public_ok"] and r["first"]["status"] != "invalid" for r in rows)
    statuses = Counter(r["first"]["status"] for r in rows)
    hidden_only = sum(r["first"]["public_ok"] and not _pass(r["first"]) for r in rows)
    ids = {r["id"] for r in rows}
    covered = {r["id"] for r in rows if _pass(r["first"])}
    groups = defaultdict(list)
    for r in repaired:
        groups[r["id"]].append(_pass(r["repair"]))
    return {
        "tasks": len(ids), "attempts": len(rows), "first_passes": first,
        "first_rate": first / len(rows), "first_covered_tasks": len(covered),
        "coverage": len(covered) / len(ids), "visible_failures": visible,
        "hidden_only_failures": hidden_only,
        "first_statuses": dict(statuses), "first_timeout_rate": statuses["timeout"] / len(rows),
        "repairs_attempted": len(repaired), "repair_passes": extra,
        "repair_rate": _ratio(extra, len(repaired)),
        "repair_task_macro": mean(mean(g) for g in groups.values()) if groups else None,
        "copies": copied, "copy_rate": _ratio(copied, len(repaired)),
        "final_passes": first + extra, "final_rate": (first + extra) / len(rows),
    }


def _index(rows):
    return {(r["id"], r["trial"]): r for r in rows}


def _compare(rows, baseline, current, before):
    left = _index(rows)
    right = _index(baseline)
    if left.keys() != right.keys() or any(left[k]["problem"] != right[k]["problem"] for k in left):
        raise ValueError("Comparisons require matching problem IDs, text, splits and trial numbers")
    if any(left[k].get("cases_sha256") != right[k].get("cases_sha256") for k in left):
        raise ValueError("Comparisons require matching test cases. Rejudge both inputs with the same catalog")
    # Identical first answers alone do not suffice. The eligible repairs must match too.
    same = all(
        left[k]["first"] == right[k]["first"]
        and (left[k].get("repair") is None) == (right[k].get("repair") is None)
        for k in left
    ) and current["repairs_attempted"] > 0
    deltas = {k: 100 * (current[k] - before[k]) for k in
              ("first_rate", "final_rate", "coverage", "first_timeout_rate")}
    if same:
        deltas["repair_task_macro"] = 100 * (current["repair_task_macro"] - before["repair_task_macro"])
    first_ids = {r["id"] for r in rows if _pass(r["first"])}
    old_ids = {r["id"] for r in baseline if _pass(r["first"])}
    return {"delta_pp": deltas, "fixed_repairs": same,
            "newly_solved": sorted(first_ids - old_ids), "lost": sorted(old_ids - first_ids),
            "regressions": [k for k, v in deltas.items()
                            if (v > 0 if k == "first_timeout_rate" else v < 0)]}


def report(rows, baseline=None):
    """Return fractions on [0, 1], counts and optional paired changes in percentage points."""
    validate(rows)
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
            metrics["comparison"] = _compare(here, original, metrics["current"], metrics["baseline"])
        result[split] = metrics
    return {"splits": result}


def _pct(x):
    return "—" if x is None else f"{100*x:.2f}%"


def markdown(result):
    parts = ["# CodeForge evaluation", "",
             "First and final success count each trial once. Coverage counts tasks with at least "
             "one correct first answer. A dash indicates zero eligible observations.", ""]
    for split, data in result["splits"].items():
        parts.extend([f"## {split.title()}", "",
                      "| Run | Tasks | Attempts | First | Final | Coverage | Timeouts |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        summaries = [(name.title(), data[name]) for name in ("baseline", "current") if name in data]
        for name, m in summaries:
            parts.append(f"| {name} | {m['tasks']} | {m['attempts']} | {_pct(m['first_rate'])} | "
                         f"{_pct(m['final_rate'])} | {_pct(m['coverage'])} | {_pct(m['first_timeout_rate'])} |")
        parts.extend(["", "| Run | First passes | Hidden-only failures | Repairs tried | "
                      "Extra passes | Repair by task | Unchanged code |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for name, m in summaries:
            parts.append(f"| {name} | {m['first_passes']} | {m['hidden_only_failures']} | "
                         f"{m['repairs_attempted']} | {m['repair_passes']} | "
                         f"{_pct(m['repair_task_macro'])} | {_pct(m['copy_rate'])} |")
        parts.append("")
        if "comparison" in data:
            comp = data["comparison"]
            delta = comp["delta_pp"]
            parts.extend([f"First success changed by **{delta['first_rate']:+.2f} pp** and final success "
                          f"by **{delta['final_rate']:+.2f} pp**. Newly covered tasks numbered "
                          f"{len(comp['newly_solved'])}, with {len(comp['lost'])} lost.", ""])
            if comp["fixed_repairs"]:
                parts.append(f"Identical failure inputs and retry mask. Task-averaged repair changed "
                             f"by **{delta['repair_task_macro']:+.2f} pp**.")
            else:
                parts.append("No matched fixed-failure comparison. The two runs may face different errors.")
            if comp["regressions"]:
                names = ", ".join(k.replace("_", " ") for k in comp["regressions"])
                parts.extend(["", f"**Review possible regressions in {names}.**"])
            parts.append("")
    parts.extend(["## Reading these results", "",
                  "Final success retains correct first answers and adds successful repairs. "
                  "Repair by task gives each retried task equal weight. Timeouts refer to first answers. "
                  "Changes are descriptive and may reflect sampling variation. Check that prompts, tests "
                  "and decoding budgets match across runs.", ""])
    return "\n".join(parts)
