"""Prepare private Python reference candidates from TACO's training split.

This script reads data, parses bounded Python source and writes unverified
candidate answers. It never executes the references or imports dataset code.
"""

import argparse
import ast
import json
import re
import warnings
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from codeforge.build import _signature
from codeforge.io import case_digest, digest, dump, load_tasks, validate_tasks
from codeforge.overlap import _matches, _task
from codeforge.protocol import file_hash

PINS = Path(__file__).with_name("taco-train.json")
SOURCES = ("codeforces", "atcoder", "aizu", "hackerearth", "codechef")
COLUMNS = ("question", "solutions", "starter_code", "input_output", "picture_num", "url", "source")
MODULES = frozenset(
    [
        "sys",
        "math",
        "functools",
        "collections",
        "heapq",
        "itertools",
        "bisect",
        "array",
        "operator",
        "re",
        "string",
        "typing",
        "fractions",
        "decimal",
        "statistics",
        "random",
        "copy",
        "calendar",
        "datetime",
        "queue",
        "cmath",
        "io",
    ]
)
EXCLUDE_NAMES = frozenset(
    [
        "exec",
        "eval",
        "open",
        "compile",
        "globals",
        "__import__",
        "breakpoint",
        "getattr",
        "setattr",
        "locals",
        "memoryview",
    ]
)
EXCLUDE_ATTRIBUTES = frozenset(["load", "system", "modules", "environ", "open", "exec", "fileno"])
NON_TASK = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]|<\||\|>|```|https?://|\S+@\S+\.\w+|www\.", re.I)
ATTRIBUTION = re.compile(r"\bauthor\b|copyright|licensed|github\.com|@[\w-]+", re.I)


def rows(folder):
    """Validate all nine filenames, sizes and digests before reading any rows."""
    import pyarrow.parquet as pq

    pins = json.loads(PINS.read_text(encoding="utf-8"))
    files = pins["files"]
    expected = [f"train-{i:05d}-of-00009.parquet" for i in range(9)]
    if sorted(files) != expected:
        raise ValueError("Missing pinned training shard")
    for name in expected:
        path = folder / name
        if (
            not path.is_file()
            or path.stat().st_size != files[name]["size"]
            or file_hash(path) != files[name]["sha256"]
        ):
            raise ValueError(f"Incorrect or missing TACO training shard {name}")
    for index, name in enumerate(expected):
        parquet = pq.ParquetFile(folder / name)
        counter = 0
        for batch in parquet.iter_batches(batch_size=32, columns=list(COLUMNS), use_threads=False):
            for row in batch.to_pylist():
                yield index, counter, row
                counter += 1
        if counter != parquet.metadata.num_rows:
            raise ValueError("Incomplete TACO training data")


def tests(io):
    """Prefer short unique inputs. Keep full strings, including newlines."""
    if not isinstance(io, dict) or io.get("fn_name"):
        return []
    ins, outs = io.get("inputs"), io.get("outputs")
    if not isinstance(ins, list) or not isinstance(outs, list) or len(ins) != len(outs):
        return []
    distinct = {}
    for a, b in zip(ins, outs):
        if not isinstance(a, str) or not isinstance(b, str):
            return []
        if len(a) >= 4096 or len(b) >= 2048 or not a.strip() or not b.strip() or "\0" in a + b:
            continue
        key = a.strip()
        if key in distinct:
            if b.split() != distinct[key]["output"].split():
                return []
            continue
        distinct[key] = {"input": a, "output": b}
    if len(distinct) < 4:
        return []
    return sorted(distinct.values(), key=digest)[:6]


def cohort(source, url, problem):
    """Contest keys are private. Use a single task when a source has no contest ID."""
    try:
        u = urlsplit(url or "")
    except ValueError:
        return None
    if source == "codeforces":
        match = re.fullmatch(r"/problemset/problem/([0-9]+)/[a-zA-Z0-9]+/?", u.path)
        if u.hostname != "codeforces.com" or not match:
            return None
        return "cf/" + str(int(match[1]))
    if source == "atcoder" and u.hostname == "atcoder.jp":
        match = re.fullmatch(r"/contests/([a-zA-Z0-9_-]+)/tasks/[a-zA-Z0-9_-]+/?", u.path)
        if match:
            return "atcoder/" + match[1]
    return source + "/" + digest(" ".join(problem.casefold().split()))


def parse(row, shard, index):
    source = row["source"]
    if source not in SOURCES or (row["starter_code"] or "").strip():
        return "interface"
    q = (row["question"] or "").strip()
    if (
        row["picture_num"] not in ("0", 0, None, "")
        or not 120 <= len(q) <= 4096
        or NON_TASK.search(q)
        or re.search(r"\binteractive problem\b|\boutput any\b|\bprint any\b|\bany valid\b", q, re.I)
    ):
        return "statement"
    group = cohort(source, row["url"], q)
    if not group:
        return "cohort"
    try:
        cases = tests(json.loads(row["input_output"]))
        answers = json.loads(row["solutions"])
    except (ValueError, TypeError, RecursionError):
        return "unreadable"
    if (
        not cases
        or not isinstance(answers, list)
        or not any(isinstance(x, str) and x.strip() for x in answers)
    ):
        return "cases_or_solutions"
    task = {
        "id": f"taco-training/{shard}/{index}",
        "split": "train",
        "problem": q,
        "public": cases[:1],
        "hidden": cases[1:],
    }
    validate_tasks([task])
    return task, group, source, answers


def reference(text):
    """A quality filter for candidate labels. It offers no execution isolation."""
    if not isinstance(text, str) or not 24 <= len(text) <= 3500 or not text.isascii():
        return None
    if NON_TASK.search(text) or ATTRIBUTION.search(text):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        sig = _signature(text)
        if not sig or sig[1] > 640:
            return None
        try:
            tree = ast.parse(text)
            calls = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import) and any(a.name not in MODULES for a in node.names):
                    return None
                if isinstance(node, ast.ImportFrom) and (node.level or node.module not in MODULES):
                    return None
                if isinstance(node, ast.Name):
                    if node.id in EXCLUDE_NAMES:
                        return None
                    calls.add(node.id)
                if isinstance(node, ast.Attribute):
                    if node.attr.startswith("__") or node.attr in EXCLUDE_ATTRIBUTES:
                        return None
                    calls.add(node.attr)
            if not calls.intersection({"input", "stdin", "read", "readline", "readlines"}):
                return None
            if not calls.intersection({"print", "stdout", "write", "writelines"}):
                return None
            code = ast.unparse(tree)
            parsed = _signature(code)
        except (SyntaxError, ValueError, OverflowError, RecursionError):
            return None
    if not parsed or parsed[0] != sig[0] or not 24 <= len(code) <= 2500 or NON_TASK.search(code):
        return None
    return code, sig[0]


def choose(answers):
    """Pick one candidate deterministically without using any test outcomes."""
    for text in sorted(
        {a for a in answers if isinstance(a, str) and 24 <= len(a) <= 3500}, key=digest
    ):
        candidate = reference(text)
        if candidate:
            return candidate
    return None


def protected(catalogs):
    """Block whole Codeforces contests in addition to comparing individual tasks."""
    cohorts = set()
    items = []
    for catalog in catalogs:
        for row in load_tasks(catalog):
            if re.fullmatch(r"cf/[0-9]+/[a-zA-Z0-9]+", row["id"]):
                cohorts.add(row["id"].rsplit("/", 1)[0])
            items.append(_task(row))
    if not items:
        raise ValueError("Supply at least one existing catalog for the overlap audit")
    return cohorts, items


def screen(stream, blocked, excluded):
    counts = Counter()
    candidates = {}
    signatures = set()
    for shard, index, row in stream:
        result = parse(row, shard, index)
        if isinstance(result, str):
            counts[result] += 1
            continue
        task, group, source, answers = result
        if group in blocked:
            counts["blocked_contest"] += 1
            continue
        pair = choose(answers)
        if not pair:
            counts["no_candidate"] += 1
            continue
        code, sig = pair
        if sig in signatures:
            counts["repeated_program"] += 1
            continue
        signatures.add(sig)
        name = task["id"]
        if name in candidates:
            raise ValueError("Repeated shard and row")
        candidates[name] = (task, group, source, code)
    # Keep no task matching a protected catalog. Within the new pool keep only
    # the first member of a pair, in the original shard order. Repeated titles,
    # translations and shared algorithms may still escape the text check.
    items = [_task(v[0]) for v in candidates.values()]
    removed = {b for a, b, _, _ in _matches(excluded, items, 60)}
    counts["protected_overlap"] = len(removed)
    rest = [item for item in items if item.name not in removed]
    position = {item.name: i for i, item in enumerate(rest)}
    duplicates = {b for a, b, _, _ in _matches(rest, rest, 60) if position[a] < position[b]}
    counts["internal_overlap"] = len(duplicates)
    tasks, raw, groups = [], [], {}
    sources = Counter()
    for name, (task, group, source, code) in candidates.items():
        if name in removed or name in duplicates:
            continue
        tasks.append(task)
        raw.append({"id": name, "trial": 0, "cases_sha256": case_digest(task), "first": code})
        groups[name] = {"group": group, "source": source}
        sources[source] += 1
    if not tasks:
        raise ValueError("No candidate passed the input filters")
    validate_tasks(tasks)
    audit = {
        "input": len(tasks) + sum(counts.values()),
        "excluded": dict(counts),
        "candidates": len(tasks),
        "sources": dict(sources),
        "tests": sum(len(t["public"]) + len(t["hidden"]) for t in tasks),
        "catalog": digest(tasks),
        "answers": digest(raw),
        "groups": digest(groups),
        "execution_verified": False,
    }
    return tasks, raw, groups, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shards", type=Path, required=True, help="Folder with the nine pinned training files"
    )
    parser.add_argument(
        "--exclude",
        type=Path,
        action="append",
        required=True,
        help="Existing task catalog, repeatable",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Use a fresh private directory")
    tasks, raw, groups, summary = screen(rows(args.shards), *protected(args.exclude))
    summary["source_manifest_sha256"] = file_hash(PINS)
    summary["protected"] = [file_hash(path) for path in args.exclude]
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    dump(args.out / "tasks.jsonl", tasks, lines=True)
    dump(args.out / "candidates.jsonl", raw, lines=True)
    dump(args.out / "groups.json", groups)
    dump(args.out / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
