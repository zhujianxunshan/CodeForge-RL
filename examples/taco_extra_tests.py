"""Reserve extra hidden cases for a project-specific holdout from TACO training.

Only read the pinned local data and task catalogs. No reference, submission or
checker runs here. Keep the original task catalog and all of its verdicts.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from codeforge.io import digest, dump, load_tasks, validate_tasks
from codeforge.protocol import file_hash


def normalized(text):
    return " ".join(text.split())


def protect(tasks):
    """Store digests of longer inputs, including inputs used in earlier splits."""
    return {
        digest(key)
        for task in tasks
        for phase in ("public", "hidden")
        for case in task[phase]
        if len(key := normalized(case["input"])) >= 12
    }


def reserve(task, cases, blocked):
    inputs, outputs = cases["inputs"], cases["outputs"]
    if not isinstance(inputs, list) or not isinstance(outputs, list) or len(inputs) != len(outputs):
        raise ValueError("Expected aligned input and output lists")
    used = {normalized(c["input"]) for part in ("public", "hidden") for c in task[part]}
    question = normalized(task["problem"])
    choices = {}
    for text, answer in zip(inputs, outputs):
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("Expected string inputs and outputs")
        if len(text) >= 4096 or len(answer) >= 2048 or "\x00" in text + answer:
            continue
        key = normalized(text)
        if not key or not answer.strip() or key in used or key in question:
            continue
        if len(key) >= 12 and digest(key) in blocked:
            continue
        if key not in choices:
            choices[key] = {"input": text, "output": answer}
        elif choices[key]["output"].split() != answer.split():
            del choices[key]
            used.add(key)
    return sorted(choices.values(), key=lambda row: digest(["p12-audit", row]))[:12]


def extend(stream, tasks, blocked, parse):
    """Match every requested task to the original row before adding any cases."""
    validate_tasks(tasks)
    remaining = {t["id"]: t for t in tasks}
    if len(remaining) != len(tasks) or any(t["split"] not in ("dev", "test") for t in tasks):
        raise ValueError("Expected unique, explicitly reserved dev or test tasks")
    blocked = blocked | protect(tasks)
    extra = []
    sources = Counter()
    for shard, index, row in stream:
        name = f"taco-training/{shard}/{index}"
        if name not in remaining:
            continue
        old = remaining.pop(name)
        original = parse(row, shard, index)
        if not isinstance(original, tuple) or dict(original[0], split=old["split"]) != old:
            raise ValueError("Catalog does not match the pinned source")
        more = reserve(old, json.loads(row["input_output"]), blocked)
        if more:
            new = dict(old, public=[], hidden=more)
            extra.append(new)
            blocked.update(protect([new]))
            sources[row["source"]] += 1
    if remaining:
        raise ValueError("Some holdout tasks have no matching row")
    if not extra:
        raise ValueError("No new inputs after filtering")
    validate_tasks(extra)
    frequencies = Counter(len(t["hidden"]) for t in extra)
    return extra, {
        "original_tasks": len(tasks),
        "tasks": len(extra),
        "cases": sum(k * v for k, v in frequencies.items()),
        "histogram": {str(k): v for k, v in sorted(frequencies.items())},
        "sources": dict(sources),
        "execution_verified": False,
    }


def main():
    import taco_training

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True, help="Original dev or test catalog")
    parser.add_argument(
        "--protect",
        type=Path,
        required=True,
        action="append",
        help="Prior task catalog, repeatable",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Use a fresh private directory")
    blocked = set()
    for path in args.protect:
        blocked.update(protect(load_tasks(path)))
    extra, summary = extend(
        taco_training.rows(args.shards), load_tasks(args.tasks), blocked, taco_training.parse
    )
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    destination = args.out / "extra.jsonl"
    dump(destination, extra, lines=True)
    summary.update(
        extra=file_hash(destination),
        primary=file_hash(args.tasks),
        protected=[file_hash(path) for path in args.protect],
        source_manifest=file_hash(taco_training.PINS),
    )
    dump(args.out / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
