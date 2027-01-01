"""Run extra hidden tests on exact programs that passed the original suite."""

import json
from collections import Counter

from . import __version__
from .io import case_digest, digest, dump, judge_options, load_tasks
from .protocol import file_hash
from .recheck import _PHASES, _check_runs, _execute, _key


def _additional(tasks, extra_tasks):
    original = {t["id"]: t for t in load_tasks(tasks)}
    extra = {}
    for task in load_tasks(extra_tasks):
        key = task["id"]
        old = original.get(key)
        if not old or any(old[k] != task[k] for k in ("problem", "split")):
            raise ValueError("Extra tests require the original ID, problem and split")
        if task["split"] not in ("dev", "test") or task["public"]:
            raise ValueError("Additional dev or test cases must all be hidden")
        if judge_options(task) != judge_options(old):
            raise ValueError("Additional cases require the same output limit and comparison")
        # Reject whitespace variants too. Benchmarks with significant input
        # spacing may need a different audit definition.
        seen = {" ".join(c["input"].split()) for part in ("public", "hidden") for c in old[part]}
        for case in task["hidden"]:
            value = " ".join(case["input"].split())
            if value in seen:
                raise ValueError("Repeated input in the original or additional cases")
            seen.add(value)
        extra[key] = task
    return extra


def _count(keys, extra, observed):
    """Count attempts even when two policies or phases emitted the same source."""
    covered = [key for key in keys if key[0] in extra]
    result = dict(
        original_passes=len(keys), audited=len(covered), uncovered=len(keys) - len(covered)
    )
    if observed is not None:
        totals = Counter(observed[key] for key in covered)
        confirmed = totals.pop("pass", 0)
        result.update(
            passed_both=confirmed,
            failures=dict(sorted(totals.items())),
            retained=result["uncovered"] + confirmed,
        )
    return result


def _report(records, phases, extra, observed=None):
    policies = {}
    for name, rows in records.items():
        passes = {
            phase: [_key(r, phase) for r in rows if r.get(phase) and r[phase]["status"] == "pass"]
            for phase in phases
        }
        counts = {phase: _count(keys, extra, observed) for phase, keys in passes.items()}
        if "repair" in passes:
            # A retry can occur only after an observed first failure.
            counts["final"] = _count(passes["first"] + passes["repair"], extra, observed)
        policies[name] = dict(
            attempts=len(rows), covered_attempts=sum(r["id"] in extra for r in rows), **counts
        )
    return policies


def audit(tasks, extra_tasks, runs, out, *, first_only=False, dry_run=False, resume=False):
    """Keep the observed trial path fixed. No feedback or extra generation is requested."""
    phases = _PHASES[:1] if first_only else _PHASES
    records, sources, judge = _check_runs(tasks, runs, phases)
    extra = _additional(tasks, extra_tasks)
    fingerprints = {task_id: case_digest(task) for task_id, task in extra.items()}
    selected = {
        _key(r, phase)
        for rows in records.values()
        for r in rows
        for phase in phases
        if r.get(phase) and r[phase]["status"] == "pass"
    }
    keys = sorted((key for key in selected if key[0] in extra), key=digest)
    raw = [
        dict(id=task_id, cases_sha256=fingerprints[task_id], first=code, trial=i)
        for i, (task_id, _, code) in enumerate(keys)
    ]
    description = dict(
        phases=list(phases),
        workers=1,
        timeout_seconds=judge["timeout"],
        extra_tasks=len(extra),
        extra_cases=sum(len(t["hidden"]) for t in extra.values()),
        unique_original_passes=len(selected),
        unique_programs=len(keys),
        unique_uncovered=len(selected) - len(keys),
    )
    if dry_run:
        return dict(description, policies=_report(records, phases, extra))
    identity = dict(
        tasks=file_hash(tasks),
        extra_tasks=file_hash(extra_tasks),
        sources=sources,
        judge=judge,
        plan=description,
        version=__version__,
        raw=digest(raw),
    )
    verdicts = _execute(extra_tasks, judge, raw, out, identity, resume)
    observed = {}
    for task_id, prior, code in keys:
        v = verdicts[task_id, fingerprints[task_id], code]
        if not v["public_ok"] or v["feedback"]:
            raise ValueError("Unexpected public observation on an additional hidden case")
        observed[task_id, prior, code] = v["status"]
    summary = dict(
        description,
        unique_outcomes=dict(sorted(Counter(observed.values()).items())),
        policies=_report(records, phases, extra, observed),
    )
    path = out / "summary.json"
    if resume and path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != summary:
            raise ValueError("Saved audit does not match the observed outcomes")
    else:
        dump(path, summary)
    return summary
