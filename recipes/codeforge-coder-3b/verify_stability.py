"""Reconcile anonymous counts before and after the one-worker rechecks."""

import json
from collections import Counter

import matrix


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def valid_counts(d):
    return all(type(v) is int and v >= 0 for v in d.values())


def outcome(check, phase, old):
    """Every original pass or timeout is replayed exactly once per distinct program."""
    values = check[phase + "_" + old]
    require(valid_counts(values), "Expected nonnegative replay counts")
    if old == "timeout":
        public = check[phase + "_public_timeout"]
        hidden = check[phase + "_hidden_timeout"]
        require(
            valid_counts(public)
            and valid_counts(hidden)
            and Counter(public) + Counter(hidden) == Counter(values),
            "Original timeout split changed",
        )
    return Counter(values)


def policy(counts, check, replay):
    n = counts["tasks"]
    passed = outcome(check, "first", "pass")
    timed = outcome(check, "first", "timeout")
    require(
        valid_counts(replay)
        and n == replay["trials"]
        and replay["first_original"] == sum(passed.values()) == counts["first"]
        and replay["first_timeout_original"] == sum(timed.values()) == counts["first_timeouts"]
        and replay["first_confirmed"] == passed["pass"] == check["confirmed_first_passes"]
        and check["confirmed_first_coverage"] == passed["pass"]
        and replay["first_replay"] == passed["pass"] + timed["pass"]
        and replay["first_timeout_replay"] == passed["timeout"] + timed["timeout"],
        "First-attempt recheck differs from the anonymous totals",
    )
    if "eligible" not in counts:
        require("retry_calls" not in replay, "Unexpected transfer retry")
        return
    good = outcome(check, "repair", "pass")
    slow = outcome(check, "repair", "timeout")
    require(
        replay["retry_calls"] == counts["eligible"]
        and sum(check["first_public_timeout"].values()) == counts["public_timeouts"]
        and replay["retry_original"] == sum(good.values()) == counts["repaired"]
        and sum(slow.values()) == counts["retry_timeouts"]
        and replay["retry_confirmed"] == good["pass"]
        and replay["retry_replay_on_original_inputs"] == good["pass"] + slow["pass"]
        and replay["final_original"] == counts["final"]
        and replay["final_confirmed"] == passed["pass"] + good["pass"]
        and replay["final_confirmed"] == check["confirmed_final_passes"]
        and check["confirmed_coverage"] == replay["final_confirmed"],
        "Retry or confirmed counts disagree",
    )
    lower, upper = replay["final_replay_lower"], replay["final_replay_upper"]
    require(
        replay["first_replay"] <= lower <= replay["first_replay"] + good["pass"] + slow["pass"]
        and upper == lower + replay["unknown_retries"]
        and upper <= n,
        "Inconsistent sensitivity bounds",
    )


def validate(study, counts, estimates=None):
    if estimates is None:
        estimates = study["sensitivity"]
    groups = study["groups"]
    selected = study["selected"]
    require(
        set(groups) == set(selected) == {"pass", "timeout"}
        and study["workers"] == 1
        and study["timeout_seconds"] == 3
        and valid_counts(selected)
        and sum(selected.values()) == study["unique_programs"]
        and 0 <= study["pass_timeout_overlap"] <= selected["pass"]
        and set(study["policies"]) == set(estimates) == set(counts),
        "Mismatched stability plan, policies or sample totals",
    )
    for name, value in groups.items():
        require(
            valid_counts(value["repeat"])
            and sum(value["repeat"].values()) == value["unique"] == selected[name],
            "Missing or repeated rechecks",
        )
    for label, margin in counts.items():
        policy(margin, study["policies"][label], estimates[label])
    return {
        "policies": len(estimates),
        "unique": study["unique_programs"],
        "pass_timeout_overlap": study["pass_timeout_overlap"],
        "passes": selected["pass"],
        "passes_confirmed": groups["pass"]["repeat"].get("pass", 0),
        "timeouts": selected["timeout"],
        "timeouts_passing": groups["timeout"]["repeat"].get("pass", 0),
    }


def labeled(data, prefix):
    """Convert research file labels to solver/repairer cells without exposing task IDs."""
    results = {}
    for label, row in matrix.totals(data).items():
        solver, repairer = label.split("/")
        suffix = "own" if solver == repairer else "fixed" if solver == "base" else "switch"
        name = prefix + repairer + "-" + suffix
        if name in results:
            raise ValueError("Ambiguous policy name")
        results[name] = row
    return results


def development(root, group):
    source = root / "results"
    if group == "p12":
        base = source / "preferences"
        entries = labeled(read(base / "matrix.json"), "")
        for key, row in labeled(read(source / "conditioning/matrix.json"), "").items():
            require(entries.setdefault(key, row) == row, "Shared DPO counts disagree")
    elif group in ("p3", "p4"):
        base = source / ("anchor" if group == "p3" else "expansion")
        entries = labeled(read(base / "matrix.json"), group)
    elif group in ("contrast_dpo", "contrast_rpo", "mutations_dpo", "mutations_rpo"):
        section, method = group.split("_")
        base = source / section / method
        entries = matrix.totals(read(base / "matrix.json"))
    elif group in ("breadth_sft", "breadth_rpo"):
        base = source / "breadth" / group.split("_", 1)[1]
        entries = matrix.totals(read(base / "matrix.json"))
    elif group in ("sft", "rpo", "roles", "positive", "edits", "matched"):
        base = source / (
            group if group in ("roles", "positive", "edits", "matched") else "targets/" + group
        )
        entries = matrix.totals(read(base / "matrix.json"))
    else:
        raise ValueError("Unknown development group")
    return validate(read(base / "stability.json"), entries)


def external(root, data, transfer):
    base = root / "results/external"
    heldout = validate(
        read(base / "stability.json"),
        labeled(data, "ext"),
        read(base / "sensitivity.json"),
    )
    folder = root / "results/transfer"
    sources = read(folder / "by-source.json")
    replays = read(folder / "sensitivity.json")
    counts = {}
    for model in transfer["apps"]["runs"]:
        label = "tr" + model + "-first"
        tally = Counter()
        for name, catalog in transfer.items():
            row = sources[name][model]
            original = catalog["runs"][model]
            require(
                valid_counts(row)
                and row["tasks"] == catalog["tasks"]
                and row["original"] == original["passes"]
                and row["confirmed"] <= row["original"]
                and row["confirmed"] <= row["replay"] <= row["confirmed"] + original["timeouts"],
                "Changed transfer recheck counts",
            )
            tally.update(row)
            tally["timeouts"] += original["timeouts"]
        counts[label] = {
            "tasks": tally["tasks"],
            "first": tally["original"],
            "first_timeouts": tally["timeouts"],
        }
        require(
            replays[label]["first_confirmed"] == tally["confirmed"]
            and replays[label]["first_replay"] == tally["replay"],
            "Per-source totals do not match the transfer recheck",
        )
    return {
        "independent": heldout,
        "transfer": validate(read(folder / "stability.json"), counts, replays),
    }
