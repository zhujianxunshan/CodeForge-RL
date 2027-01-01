"""Reserve related problems together before any training data is generated."""

import json
import unicodedata
from collections import Counter
from pathlib import Path

from . import overlap
from .io import case_digest, digest, dump, iter_jsonl, load_tasks, validate_tasks
from .protocol import file_hash


def add_arguments(parser):
    parser.add_argument("--tasks", required=True, type=Path, help="Unused training task catalog")
    parser.add_argument(
        "--references", type=Path, help="Optional raw first-answer file, one reference per task"
    )
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--groups", type=Path, help="JSON mapping task IDs to source groups")
    choice.add_argument("--by-task", action="store_true", help="No source grouping is available")
    parser.add_argument("--test-groups", type=int, default=0, help="Components reserved for test")
    parser.add_argument(
        "--dev-groups", type=int, default=0, help="Components reserved for development"
    )
    parser.add_argument("--seed", default="codeforge", help="Stable string for ordering components")
    parser.add_argument(
        "--min-percent", type=int, default=80, help="Text overlap threshold (1–100)"
    )
    parser.add_argument("--out", type=Path, required=True, help="New private directory")


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Repeated key in group mapping")
        result[key] = value
    return result


def _read_map(path, tasks):
    ids = {row["id"] for row in tasks}
    if path is None:
        return {k: k for k in ids}
    raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(raw, dict) or set(raw) != ids:
        raise ValueError("Group mapping must cover exactly the task IDs in the catalog")
    groups = {}
    for task, row in raw.items():
        name = row.get("group") if isinstance(row, dict) else row
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError("Use a nonempty group string with no surrounding whitespace")
        groups[task] = name
    return groups


class _Components:
    """Use the smallest initial group name to give each merged component a stable identity."""

    def __init__(self, groups):
        self.parent = {name: name for name in groups}
        self.size = dict.fromkeys(self.parent, 1)
        self.label = self.parent.copy()

    def find(self, name):
        while name != self.parent[name]:
            self.parent[name] = self.parent[self.parent[name]]
            name = self.parent[name]
        return name

    def join(self, left, right):
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]
        self.label[a] = min(self.label[a], self.label[b])


def partition(tasks, groups, *, test, dev, seed, threshold):
    """Match once on the unsplit catalog, then preserve the entire connected component."""
    if not 1 <= threshold <= 100:
        raise ValueError("--min-percent must be between 1 and 100")
    if min(test, dev) < 0 or test + dev == 0:
        raise ValueError("Reserve at least one component and use nonnegative group counts")
    if not seed.strip():
        raise ValueError("Use a nonempty seed")
    if any(t["split"] != "train" for t in tasks):
        raise ValueError(
            "Only unused train tasks can be assigned. Keep existing dev and test splits"
        )
    bundles = _Components(groups.values())
    entries = [overlap._task(t) for t in tasks]
    edges = Counter()
    for left, right, _, reasons in overlap._matches(entries, entries, threshold, unordered=True):
        if groups[left] != groups[right]:
            bundles.join(groups[left], groups[right])
            edges.update(["pairs", *reasons])
    labels = {task: bundles.label[bundles.find(group)] for task, group in groups.items()}
    order = sorted(set(labels.values()), key=lambda label: (digest([seed, label]), label))
    if len(order) <= test + dev:
        raise ValueError(
            f"Only {len(order)} components after grouping and overlap checks. "
            "Leave at least one for training"
        )
    membership = {
        label: ("test" if i < test else "dev" if i < test + dev else "train")
        for i, label in enumerate(order)
    }
    output = {k: [] for k in ("train", "dev", "test")}
    for task in tasks:
        split = membership[labels[task["id"]]]
        output[split].append(dict(task, split=split))
    validate_tasks([t for rows in output.values() for t in rows])
    counts = Counter(labels.values())
    report = {
        "version": 1,
        "seed": seed,
        "min_percent": threshold,
        "unicode_version": unicodedata.unidata_version,
        "initial_groups": len(set(groups.values())),
        "components": len(counts),
        "largest_component": max(counts.values()),
        "cross_group_matches": dict(edges),
        "groups": dict(Counter(membership.values())),
        "tasks": {k: len(v) for k, v in output.items() if v},
        "membership_sha256": digest({task: membership[label] for task, label in labels.items()}),
    }
    return output, report


def _references(path, tasks):
    """Check identity without ever treating a reference as a new model attempt."""
    if path is None:
        return {}
    expected = {t["id"]: case_digest(t) for t in tasks}
    result = {}
    for index, row in enumerate(iter_jsonl(path), 1):
        key = row.get("id")
        if (
            set(row) != {"id", "trial", "cases_sha256", "first"}
            or not isinstance(key, str)
            or key not in expected
            or key in result
            or row["cases_sha256"] != expected[key]
            or type(row["trial"]) is not int
            or row["trial"] != 0
            or not isinstance(row["first"], str)
            or not row["first"].strip()
        ):
            raise ValueError(f"Invalid or duplicate reference at row {index}")
        result[key] = row
    if len(result) != len(expected):
        raise ValueError("Missing references. Supply exactly one raw answer per task")
    return result


def run(args):
    if args.out.exists():
        raise ValueError("Use a fresh private directory")
    initial = file_hash(args.tasks)
    group_file = file_hash(args.groups) if args.groups is not None else None
    candidates = file_hash(args.references) if args.references is not None else None
    tasks = load_tasks(args.tasks)
    groups = _read_map(args.groups, tasks)
    references = _references(args.references, tasks)
    outputs, report = partition(
        tasks,
        groups,
        test=args.test_groups,
        dev=args.dev_groups,
        seed=args.seed,
        threshold=args.min_percent,
    )
    if (
        (args.references is not None and candidates != file_hash(args.references))
        or initial != file_hash(args.tasks)
        or (args.groups is not None and group_file != file_hash(args.groups))
    ):
        raise ValueError("Input changed while partitioning")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    files = {}
    for split, rows in outputs.items():
        if rows:
            path = args.out / (split + ".jsonl")
            dump(path, rows, lines=True)
            files[path.name] = file_hash(path)
            if references:
                path = args.out / (split + "-references.jsonl")
                dump(path, (references[t["id"]] for t in rows), lines=True)
                files[path.name] = file_hash(path)
    if references:
        report["references_sha256"] = candidates
    report.update(catalog_sha256=initial, group_map_sha256=group_file, files=files)
    dump(args.out / "summary.json", report)
    return report
