"""Local, diagnostic cross-split checks without exposing statements or test cases."""

import heapq
import os
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from .io import digest, dump, iter_jsonl, validate_tasks


def add_arguments(parser):
    parser.add_argument(
        "--tasks", type=Path, action="append", required=True, help="Task JSONL. Repeat for shards"
    )
    parser.add_argument(
        "--min-percent",
        type=int,
        default=80,
        help="Minimum character 5-gram Jaccard percent (1–100)",
    )
    parser.add_argument(
        "--examples", type=int, default=0, help="Include up to N private ID pairs per split pair"
    )
    parser.add_argument(
        "--fail-on-match", action="store_true", help="Exit 1 after saving a nonempty match report"
    )
    parser.add_argument("--out", type=Path, required=True, help="New JSON report")


class _Task(NamedTuple):
    name: str
    text: str
    suite: str


def _task(row):
    # Validate one record at a time so the audit can diagnose exact split collisions.
    validate_tasks([row])
    text = unicodedata.normalize("NFKC", row["problem"]).casefold()
    cases = [
        (case["input"], case["output"])
        for visibility in ("public", "hidden")
        for case in row[visibility]
    ]
    return _Task(row["id"], " ".join(text.split()), digest(sorted(cases)))


def _catalogs(paths):
    groups = {"train": {}, "dev": {}, "test": {}}
    for position, path in enumerate(paths, 1):
        count = 0
        for count, row in enumerate(iter_jsonl(path), 1):
            try:
                item = _task(row)
            except ValueError:
                raise ValueError(f"Invalid task in catalog {position}, record {count}") from None
            split = groups[row["split"]]
            if item.name in split:
                raise ValueError(
                    f"Duplicate ID within one split in catalog {position}, record {count}"
                )
            split[item.name] = item
        if not count:
            raise ValueError(f"Empty catalog {position}")
    result = {name: list(split.values()) for name, split in groups.items() if split}
    if len(result) < 2:
        raise ValueError("Expected at least two different splits")
    return result


def _grams(text):
    if len(text) < 5:
        return {text}
    return {text[i : i + 5] for i in range(len(text) - 4)}


def _prefix(grams, frequency, percent):
    # A match needs ceil(percent * n / 100) common grams in each set.
    # In a shared total order, their first common gram must be inside both prefixes.
    length = len(grams) - (percent * len(grams) + 99) // 100 + 1
    return sorted(grams, key=lambda g: (frequency.get(g, 0), g))[:length]


def _matches(indexed, queries, percent, *, unordered=False):
    """Compare catalogs, or emit each unordered match once within a single catalog."""
    if unordered and indexed is not queries:
        raise ValueError("Unordered matching requires a single catalog")
    sets = [_grams(item.text) for item in indexed]
    frequency = Counter(g for grams in sets for g in grams)
    by_prefix, by_suite, by_id = defaultdict(list), defaultdict(list), {}
    for i, (item, grams) in enumerate(zip(indexed, sets)):
        by_id[item.name] = i
        by_suite[item.suite].append(i)
        for offset, key in enumerate(_prefix(grams, frequency, percent)):
            by_prefix[key].append((i, len(grams) - offset))
    lengths = list(map(len, sets))
    for j, query in enumerate(queries):
        grams = sets[j] if unordered else _grams(query.text)
        candidates = set(by_suite.get(query.suite, ()))
        if query.name in by_id:
            candidates.add(by_id[query.name])
        # At the first shared gram in the common order, the two remaining
        # suffix sizes bound the intersection. Later shared grams can only
        # decrease this bound. ID and test-suite matches bypass the cutoff.
        n = len(grams)
        for offset, key in enumerate(_prefix(grams, frequency, percent)):
            remaining = n - offset
            for i, available in by_prefix.get(key, ()):
                if unordered and i >= j:
                    continue
                if (100 + percent) * min(remaining, available) >= percent * (n + lengths[i]):
                    candidates.add(i)
        for i in candidates:
            if unordered and i >= j:
                continue
            item = indexed[i]
            common = len(grams & sets[i])
            total = len(sets[i]) + len(grams) - common
            reasons = []
            if item.name == query.name:
                reasons.append("same_id")
            if item.suite == query.suite:
                reasons.append("same_cases")
            if item.text == query.text:
                reasons.append("same_text")
            if common * 100 >= percent * total:
                reasons.append("similar_text")
            if reasons:
                yield item.name, query.name, common / total, reasons


def _comparison(left, right, percent, examples):
    swapped = len(left) > len(right)
    small, large = (right, left) if swapped else (left, right)
    counts = dict.fromkeys(("same_id", "same_cases", "same_text", "similar_text"), 0)
    seen_left, seen_right = set(), set()
    sample = []
    count = 0
    for a, b, score, reasons in _matches(small, large, percent):
        if swapped:
            a, b = b, a
        count += 1
        seen_left.add(a)
        seen_right.add(b)
        for reason in reasons:
            counts[reason] += 1
        if examples:
            heapq.heappush(sample, (score, a, b, reasons))
            if len(sample) > examples:
                heapq.heappop(sample)
    result = {
        "pairs_checked": len(left) * len(right),
        "pairs_flagged": count,
        "left_flagged": len(seen_left),
        "right_flagged": len(seen_right),
        "reasons": counts,
    }
    if examples:
        result["examples"] = [
            {"left": a, "right": b, "jaccard": round(score, 6), "reasons": reasons}
            for score, a, b, reasons in sorted(sample, reverse=True)
        ]
    return result


def run(args):
    if not 1 <= args.min_percent <= 100:
        raise ValueError("--min-percent must be between 1 and 100")
    if not 0 <= args.examples <= 1000:
        raise ValueError("--examples must be between 0 and 1000")
    if args.out.exists():
        raise ValueError("Output already exists")
    groups = _catalogs(args.tasks)
    comparisons = {
        f"{a}_{b}": _comparison(groups[a], groups[b], args.min_percent, args.examples)
        for a, b in combinations(groups, 2)
    }
    flagged = sum(comp["pairs_flagged"] for comp in comparisons.values())
    counts = {name: len(rows) for name, rows in groups.items()}
    report = {
        "version": 1,
        "tasks": counts,
        "pairs_flagged": flagged,
        "min_percent": args.min_percent,
        "gram_size": 5,
        "unicode_version": unicodedata.unidata_version,
        "comparisons": comparisons,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        temp = Path(tmp) / "report.json"
        dump(temp, report)
        temp.chmod(0o600)
        os.link(temp, args.out)
    if flagged and args.fail_on_match:
        raise ValueError(f"Flagged {flagged} cross-split pairs. Review the saved report")
    return {"tasks": counts, "pairs_flagged": flagged, "out": str(args.out)}
