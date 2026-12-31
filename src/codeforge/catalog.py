"""Stream local CodeContests exports into a catalog without copying submissions."""

import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .io import digest, dump, iter_jsonl


def _cases(group, field, name):
    if group is None:
        return
    if isinstance(group, dict):
        inputs, outputs = group.get("input"), group.get("output")
        if (
            not isinstance(inputs, list)
            or not isinstance(outputs, list)
            or len(inputs) != len(outputs)
        ):
            raise ValueError(f"Expected equal input/output arrays in {field} for {name}")
        pairs = zip(inputs, outputs)
    elif isinstance(group, list) and all(isinstance(row, dict) for row in group):
        pairs = ((row.get("input"), row.get("output")) for row in group)
    else:
        raise ValueError(f"Invalid {field} for {name}")
    for given, expected in pairs:
        if not isinstance(given, str) or not isinstance(expected, str):
            raise ValueError(f"Expected string input and output in {field} for {name}")
        yield given, expected


def _convert(row, split, include_generated):
    name, problem = row.get("name"), row.get("description")
    if not all(isinstance(s, str) and s.strip() for s in (name, problem)):
        raise ValueError("CodeContests rows require a nonempty name and description")
    task = {"id": name.strip(), "problem": problem, "split": split, "public": [], "hidden": []}
    seen = {}
    groups = [("public_tests", "public"), ("private_tests", "hidden")]
    if include_generated:
        groups.append(("generated_tests", "hidden"))
    for field, destination in groups:
        for given, expected in _cases(row.get(field), field, name):
            if len(given.encode()) > 1048576 or len(expected.encode()) > 65536:
                return None, "oversized_case"
            if given in seen:
                if seen[given].encode().split() != expected.encode().split():
                    return None, "conflicting_outputs"
                continue
            seen[given] = expected
            task[destination].append({"input": given, "output": expected})
    if not task["public"]:
        return None, "no_public_cases"
    if not task["hidden"]:
        return None, "no_distinct_hidden_cases"
    return task, None


def import_contests(sources, out, include_generated=False, limit=None):
    """Keep one task in memory at a time and publish only after split checks."""
    if not sources or not set(sources).issubset({"train", "dev", "test"}):
        raise ValueError("Supply one or more of --train, --dev and --test")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    names, splits, skipped = set(), {}, Counter()
    counts = {s: 0 for s in sources}

    def records():
        for split, path in sources.items():
            for raw in iter_jsonl(path):
                task, reason = _convert(raw, split, include_generated)
                if reason:
                    skipped[reason] += 1
                    continue
                if task["id"] in names:
                    raise ValueError(f"Duplicate CodeContests task id: {task['id']}")
                names.add(task["id"])
                key = digest(" ".join(task["problem"].split()))
                if splits.setdefault(key, split) != split:
                    raise ValueError("Same problem appears in different splits")
                counts[split] += 1
                yield task
                if counts[split] == limit:
                    break

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        temp = Path(tmp) / "tasks.jsonl"
        dump(temp, records(), lines=True)
        if not names:
            raise ValueError(f"No usable tasks. Skipped {dict(skipped)}")
        os.link(temp, out)
    return {"tasks": counts, "skipped": dict(skipped), "out": str(out)}
