"""Rerun distinct passing or timed-out programs without changing the original trial grid."""

import json
import re
from collections import Counter
from pathlib import Path

from . import __version__
from .io import case_digest, digest, dump, load_tasks, read_jsonl, validate
from .pipeline import run_stage
from .protocol import file_hash, read_protocol

_PHASES = ("first", "repair")
_STATUSES = ("pass", "timeout")


def _key(row, phase):
    return row["id"], row["cases_sha256"], row[phase]["code"]


def _check_runs(tasks, runs, phases):
    catalog = {t["id"]: (t["problem"], t["split"], case_digest(t)) for t in load_tasks(tasks)}
    records = {}
    sources = {}
    judge = None
    for item in runs:
        label, sep, filename = item.partition("=")
        if not sep or not filename or not re.fullmatch("[a-z][a-z0-9_-]{0,47}", label):
            raise ValueError("Use --run name=path with a lowercase run name")
        if label in records:
            raise ValueError("Repeated recheck run name")
        path = Path(filename)
        protocol = read_protocol(path)
        rows = validate(read_jsonl(path))
        for phase in phases:
            if phase == "repair" and all(r.get("repair") is None for r in rows):
                continue
            settings = protocol.get("first_judge" if phase == "first" else "retry_judge")
            if not settings or not re.fullmatch("sha256:[0-9a-f]{64}", settings["image"]):
                raise ValueError(f"{label} needs the recorded {phase} judge image ID")
            current = {k: settings[k] for k in ("image", "timeout")}
            if judge is not None and current != judge:
                raise ValueError("Run rechecks separately for different images or time limits")
            judge = current
        for row in rows:
            if catalog.get(row["id"]) != (row["problem"], row["split"], row.get("cases_sha256")):
                raise ValueError(f"{label} has missing or mismatched tasks or case fingerprints")
        records[label] = rows
        sources[label] = dict(sha256=file_hash(path), protocol=digest(protocol))
    if judge is None:
        raise ValueError("Provide at least one judged run")
    return records, sources, judge


def _select(records, phases, statuses):
    # A program observed with both statuses runs just once and belongs to the pass group.
    pools = {s: set() for s in _STATUSES if s in statuses}
    for rows in records.values():
        for row in rows:
            for phase in phases:
                if row.get(phase) and row[phase]["status"] in pools:
                    pools[row[phase]["status"]].add(_key(row, phase))
    overlap = len(pools.get("pass", set()) & pools.get("timeout", set()))
    if overlap:
        pools["timeout"].difference_update(pools["pass"])
    raw = [
        dict(id=key[0], cases_sha256=key[1], first=key[2], trial=index)
        for index, key in enumerate(
            key for pool in pools.values() for key in sorted(pool, key=digest)
        )
    ]
    return pools, raw, overlap


def _verdicts(raw, checked):
    if len(raw) != len(checked):
        raise ValueError("Expected one result per distinct program")
    outcomes = {}
    for before, after in zip(raw, checked):
        ident = _key(after, "first")
        if (
            ident != (before["id"], before["cases_sha256"], before["first"])
            or before["trial"] != after["trial"]
            or after.get("repair") is not None
            or ident in outcomes
        ):
            raise ValueError("Changed program, tests or trial in recheck")
        outcomes[ident] = after["first"]
    return outcomes


def _summary(records, phases, pools, outcomes):
    def count(keys):
        return dict(Counter(outcomes[k]["status"] for k in keys))

    groups = {s: dict(unique=len(pool), repeat=count(pool)) for s, pool in pools.items()}
    policies = {}
    for name, rows in records.items():
        counts = {}
        for phase in phases:
            for status in pools:
                selected = [r for r in rows if r.get(phase) and r[phase]["status"] == status]
                counts[phase + "_" + status] = count(_key(r, phase) for r in selected)
                if status == "timeout":
                    for hidden in (False, True):
                        part = "hidden" if hidden else "public"
                        counts[phase + "_" + part + "_timeout"] = count(
                            _key(r, phase) for r in selected if r[phase]["public_ok"] == hidden
                        )
        if "pass" in pools:

            def confirmed(r, phase):
                return (
                    r.get(phase) is not None
                    and r[phase]["status"] == "pass"
                    and outcomes[_key(r, phase)]["status"] == "pass"
                )

            first = [r for r in rows if confirmed(r, "first")]
            counts["confirmed_first_passes"] = len(first)
            counts["confirmed_first_coverage"] = len({r["id"] for r in first})
            if "repair" in phases:
                final = [r for r in rows if any(confirmed(r, phase) for phase in phases)]
                counts["confirmed_final_passes"] = len(final)
                counts["confirmed_coverage"] = len({r["id"] for r in final})
        policies[name] = counts
    return groups, policies


def _sensitivity(rows, outcomes, first_only):
    """Show how rerun status changes could affect observed calls, without inventing replies."""
    from .pipeline import eligible

    def updated(row, field):
        old = row[field]
        if old["status"] in _STATUSES:
            return outcomes[_key(row, field)]
        return old

    def passed(result):
        return result["status"] == "pass"

    counts = dict(
        trials=len(rows),
        first_original=0,
        first_confirmed=0,
        first_replay=0,
        first_timeout_original=0,
        first_timeout_replay=0,
    )
    retries = not first_only and any(r.get("repair") for r in rows)
    if retries:
        counts.update(
            retry_calls=0,
            retry_original=0,
            retry_confirmed=0,
            retry_replay_on_original_inputs=0,
            final_original=0,
            final_confirmed=0,
            final_replay_lower=0,
            unknown_retries=0,
        )
    for row in rows:
        first = row["first"]
        replay = updated(row, "first")
        counts["first_original"] += passed(first)
        counts["first_confirmed"] += passed(first) and passed(replay)
        counts["first_replay"] += passed(replay)
        counts["first_timeout_original"] += first["status"] == "timeout"
        counts["first_timeout_replay"] += replay["status"] == "timeout"
        if not retries:
            continue
        old_retry = row.get("repair")
        old_good = new_good = False
        if old_retry:
            old_good = passed(old_retry)
            new_good = passed(updated(row, "repair"))
            counts["retry_calls"] += 1
            counts["retry_original"] += old_good
            counts["retry_confirmed"] += old_good and new_good
            counts["retry_replay_on_original_inputs"] += new_good
        counts["final_original"] += passed(first) or old_good
        counts["final_confirmed"] += (passed(first) and passed(replay)) or (old_good and new_good)
        if passed(replay):
            counts["final_replay_lower"] += 1
        elif eligible(replay):
            # A newly visible error or different feedback can require a different completion.
            if not old_retry or replay["feedback"] != first["feedback"]:
                counts["unknown_retries"] += 1
            else:
                counts["final_replay_lower"] += new_good
    if retries:
        counts["final_replay_upper"] = counts["final_replay_lower"] + counts["unknown_retries"]
    return counts


def _execute(tasks, judge, raw, out, identity, resume):
    """Run a deduplicated queue once with its recorded image and time limit."""
    from .cli import configure

    plan, inputs, target = (out / name for name in ("inputs.json", "programs.jsonl", "rerun.jsonl"))
    if resume:
        if (
            not plan.is_file()
            or json.loads(plan.read_text(encoding="utf-8")) != identity
            or not inputs.is_file()
            or read_jsonl(inputs) != raw
        ):
            raise ValueError("Cannot resume with different inputs or recheck settings")
    else:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        dump(inputs, raw, lines=True)
        dump(plan, identity)

    checked = []
    if raw:
        args = [
            "judge",
            "--tasks",
            str(tasks),
            "--input",
            str(inputs),
            "--out",
            str(target),
            "--image",
            judge["image"],
            "--timeout",
            str(judge["timeout"]),
            "--workers",
            "1",
        ]
        if resume and target.with_name("rerun.jsonl.partial").is_dir():
            args.append("--resume")
        if not (resume and target.is_file()):
            run_stage(configure().parse_args(args))
        if read_protocol(target).get("first_judge") != dict(judge, workers=1, version=__version__):
            raise ValueError("Unexpected judge configuration for recheck")
        checked = validate(read_jsonl(target))
    return _verdicts(raw, checked)


def recheck(
    tasks,
    runs,
    out,
    *,
    statuses=_STATUSES,
    first_only=False,
    dry_run=False,
    resume=False,
    sensitivity=False,
):
    """Deduplicate within and across runs. Never provide feedback or generate a new repair."""
    if not statuses or len(set(statuses)) != len(statuses) or not set(statuses) <= set(_STATUSES):
        raise ValueError("Select pass, timeout or both exactly once")
    if sensitivity and set(statuses) != set(_STATUSES):
        raise ValueError("Sensitivity requires both pass and timeout rechecks")
    phases = _PHASES[:1] if first_only else _PHASES
    records, sources, judge = _check_runs(tasks, runs, phases)
    pools, raw, overlap = _select(records, phases, statuses)
    description = dict(
        workers=1,
        timeout_seconds=judge["timeout"],
        phases=list(phases),
        unique_programs=len(raw),
        pass_timeout_overlap=overlap,
        selected={s: len(pool) for s, pool in pools.items()},
    )
    if dry_run:
        return description
    identity = dict(
        tasks=file_hash(tasks),
        sources=sources,
        judge=judge,
        plan=description,
        version=__version__,
        raw=digest(raw),
    )
    outcomes = _execute(tasks, judge, raw, out, identity, resume)
    groups, policies = _summary(records, phases, pools, outcomes)
    summary = dict(description, groups=groups, policies=policies)
    summary_path = out / "summary.json"
    if resume and summary_path.is_file():
        if json.loads(summary_path.read_text(encoding="utf-8")) != summary:
            raise ValueError("Saved recheck summary differs from the scored rerun")
    else:
        dump(summary_path, summary)
    if sensitivity:
        estimates = {
            name: _sensitivity(rows, outcomes, first_only) for name, rows in records.items()
        }
        path = out / "sensitivity.json"
        if resume and path.is_file():
            if json.loads(path.read_text(encoding="utf-8")) != estimates:
                raise ValueError("Saved sensitivity estimates differ from the scored rerun")
        else:
            dump(path, estimates)
        return dict(summary, sensitivity=estimates)
    return summary
