"""Build three aligned SFT tables for a fixed RPO preference dataset.

Each output file has the same number of rows as the pair file. Prefer one
supervised example per problem before reusing a problem. No tests run here.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from codeforge.io import digest, dump, identities, read_jsonl
from codeforge.protocol import file_hash


def validate(rows, pairs):
    if not rows:
        raise ValueError("Supply a nonempty training table")
    identities(rows)
    for row in rows:
        if row["split"] != "train" or row.get("kind") != "first":
            raise ValueError("Expected explicit first-answer training examples")
        if not isinstance(row.get("target"), str) or not row["target"].strip():
            raise ValueError("Missing program")
        if pairs:
            bad = row.get("rejected")
            if not isinstance(bad, str) or not bad.strip() or row["target"].strip() == bad.strip():
                raise ValueError("Expected two distinct answers per preference")
        elif "rejected" in row or "rejected_alt" in row:
            raise ValueError("Use verified SFT rows for new problems")


def solution(row):
    return {
        key: row[key]
        for key in ("id", "split", "kind", "problem", "cases_sha256", "target")
        if key in row
    }


def align(pairs, candidates, seed=17):
    """Give the two replacement arms the same external answers in the same relative order."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    validate(pairs, True)
    validate(candidates, False)
    ids = {r["id"] for r in pairs}
    new = {r["id"] for r in candidates}
    if ids & new or len(new) != len(candidates):
        raise ValueError("Supply distinct new task IDs, one answer per task")
    if {r["problem"] for r in pairs} & {r["problem"] for r in candidates}:
        raise ValueError("Repeated problem across pair and external tables")
    if len({r["problem"] for r in candidates}) != len(new):
        raise ValueError("Repeated external problem")
    # A stable priority for each slot is shared across the two interventions.
    # Reserve one position per original task before choosing repeated positions.
    by_priority = sorted(range(len(pairs)), key=lambda i: digest([seed, "slot", i]))
    keep = {}
    for i in reversed(by_priority):
        keep.setdefault(pairs[i]["id"], i)
    reserved = set(keep.values())
    repeated = [i for i in by_priority if i not in reserved]
    count = min(len(candidates), len(repeated))
    if not count:
        raise ValueError("No repeated preference tasks to replace")
    chosen = [
        solution(x)
        for x in sorted(candidates, key=lambda row: digest([seed, "new", row["id"]]))[:count]
    ]
    base = [solution(x) for x in pairs]
    columns = {"same": base}
    for arm, positions in (("random", by_priority), ("coverage", repeated)):
        table = base.copy()
        for i, label in zip(sorted(positions[:count]), chosen):
            table[i] = label
        columns[arm] = table

    def describe(rows):
        tasks = Counter(r["id"] for r in rows)
        return {
            "rows": len(rows),
            "tasks": len(tasks),
            "new": len(set(tasks) - ids),
            "omitted": len(ids - set(tasks)),
            "max_rows_per_task": max(tasks.values()),
            "sha256": digest(rows),
        }

    return columns, {
        "seed": seed,
        "pairs": describe(pairs),
        "candidates": len(candidates),
        "inserted": count,
        "inserted_sha256": digest(chosen),
        "outputs": {k: describe(v) for k, v in columns.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--solutions", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    inputs = {name: file_hash(getattr(args, name)) for name in ("pairs", "solutions")}
    outputs, report = align(read_jsonl(args.pairs), read_jsonl(args.solutions), args.seed)
    if any(file_hash(getattr(args, k)) != v for k, v in inputs.items()):
        raise ValueError("An input changed during alignment")
    report["inputs"] = inputs
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    for name, rows in outputs.items():
        dump(args.out / (name + ".jsonl"), rows, lines=True)
    dump(args.out / "allocation.json", report)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
