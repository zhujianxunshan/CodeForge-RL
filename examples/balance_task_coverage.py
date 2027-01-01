"""Compare repeating verified solutions with covering new tasks at the same row budget."""

import argparse
import heapq
import json
from collections import Counter, defaultdict
from itertools import cycle
from pathlib import Path

from match_solution_sources import _check, _review

from codeforge.build import _signature
from codeforge.io import case_digest, digest, dump, load_tasks, read_jsonl, validate


def _programs(index, review, references, attempts, others):
    """Program identity ignores formatting. Verdict disagreements exclude a candidate."""
    outcomes = defaultdict(set)

    def observe(rows):
        _check(validate(rows), index)
        for r in rows:
            result = r["first"]
            sig = _signature(result["code"])
            if sig:
                outcomes[r["id"], sig[0]].add(result["status"])

    observe(review)
    observe(references)
    observe(attempts)
    for rows in others:
        observe(rows)

    candidates = {}
    seen = set()
    reasons = Counter()
    for row in references:
        uid, verdict = row["id"], row["first"]
        if uid in seen:
            raise ValueError("Supply at most one reference per task")
        seen.add(uid)
        sig = _signature(verdict["code"])
        if verdict["status"] != "pass":
            reasons["not_passed"] += 1
        elif not sig:
            reasons["not_python"] += 1
        elif outcomes[uid, sig[0]] != {"pass"}:
            reasons["conflicting"] += 1
        else:
            candidates[uid] = (verdict["code"], sig)
    return candidates, outcomes, dict(reasons)


def _alternatives(attempts, candidates, outcomes):
    negatives = {}
    for row in sorted(attempts, key=lambda r: r["trial"]):
        uid = row["id"]
        failure = row["first"]
        if uid not in candidates or uid in negatives or failure["status"] != "wrong_answer":
            continue
        sig = _signature(failure["code"])
        if not sig or outcomes[uid, sig[0]] != {"wrong_answer"}:
            continue
        _, (tree, length) = candidates[uid]
        if sig[0] != tree and length <= sig[1] * 2 and sig[1] <= length * 2:
            negatives[uid] = failure["code"]
    return negatives


def _spread(pairs, incoming):
    """Replace surplus comparisons first. Keep at least one pair per original task."""
    slots = defaultdict(list)
    for i, row in enumerate(pairs):
        slots[row["id"]].append((digest(row), i))
    ties = {uid: digest(uid) for uid in slots}
    for values in slots.values():
        values.sort(reverse=True)
    heap = [(-len(v), ties[uid], uid) for uid, v in slots.items() if len(v) > 1]
    heapq.heapify(heap)
    result = list(pairs)
    added = 0
    for pair in incoming:
        if not heap:
            break
        _, tie, uid = heapq.heappop(heap)
        _, i = slots[uid].pop()
        result[i] = pair
        added += 1
        if len(slots[uid]) > 1:
            heapq.heappush(heap, (-len(slots[uid]), tie, uid))
    return result, added


def _summary(rows):
    counts = Counter(r["id"] for r in rows)
    return {
        "rows": len(rows),
        "tasks": len(counts),
        "kinds": dict(Counter(r["kind"] for r in rows)),
        "max_per_task": max(counts.values()),
        "unique_rows": len({digest(r) for r in rows}),
        "sha256": digest(rows),
    }


def balance(
    tasks,
    repairs,
    pairs,
    review,
    references,
    attempts,
    others=(),
    *,
    budget=1536,
    batch=32,
    min_new=1,
    by_source=False,
):
    """Use judged first programs as evidence. Never execute a submission here."""
    if not all(type(n) is int and n >= 1 for n in (budget, batch, min_new)):
        raise ValueError("Use positive integer limits")
    if not repairs or not pairs or not references or not attempts:
        raise ValueError("Provide repairs, original pairs, references and base attempts")
    catalog = {t["id"]: t for t in tasks if t["split"] == "train"}
    if not catalog or len(catalog) != len(tasks):
        raise ValueError("Expected a distinct training catalog")
    index = {uid: (t["problem"], case_digest(t)) for uid, t in catalog.items()}
    _review(catalog, index, repairs, pairs, review)
    candidates, outcomes, excluded = _programs(index, review, references, attempts, others)
    negatives = _alternatives(attempts, candidates, outcomes)
    seen = {row["id"] for rows in (repairs, pairs) for row in rows}
    old = sorted(seen.intersection(candidates), key=digest)
    extra = sorted(candidates.keys() - seen, key=digest)
    limit = min(budget, len(old) + len(extra))
    limit -= (limit + len(repairs)) % batch
    if not old or limit < len(old) + min_new:
        raise ValueError("Insufficient previously covered or additional tasks within budget")
    extra = extra[: limit - len(old)]

    def origin(uid):
        if by_source and ("/" not in uid or uid.startswith("/") or uid.endswith("/")):
            raise ValueError("Use source/task IDs with --by-source")
        return uid.split("/", 1)[0] if by_source else "all"

    def first(uid):
        statement, fingerprint = index[uid]
        return dict(
            id=uid,
            problem=statement,
            split="train",
            kind="first",
            cases_sha256=fingerprint,
            target=candidates[uid][0],
        )

    available = defaultdict(list)
    for uid in old:
        available[origin(uid)].append(uid)
    pools = {k: cycle(v) for k, v in available.items()}
    narrow = list(old)
    for uid in extra:
        if origin(uid) not in pools:
            raise ValueError("No prior reference from a new task's source")
        narrow.append(next(pools[origin(uid)]))
    broad = old + extra
    additions = [dict(first(uid), rejected=negatives[uid]) for uid in extra if uid in negatives]
    spread, count = _spread(pairs, additions)
    outputs = {
        "narrow": list(repairs) + [first(uid) for uid in narrow],
        "broad": list(repairs) + [first(uid) for uid in broad],
        "original": list(pairs),
    }
    if count:
        outputs["spread"] = spread
    report = dict(
        by_source=by_source,
        seen=len(seen),
        candidates=len(candidates),
        excluded=excluded,
        retained_seen=len(old),
        new_tasks=len(extra),
        additional_slots=limit,
        matched_negative_tasks=len(additions),
        pair_replacements=count,
        sources=dict(Counter(map(origin, broad))),
        repeated_sources=dict(Counter(map(origin, narrow))),
        outputs={name: _summary(rows) for name, rows in outputs.items()},
    )
    return outputs, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tasks", "repairs", "pairs", "review", "references", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--base", type=Path, nargs="+", required=True, help="Judged first attempts")
    p.add_argument(
        "--check",
        type=Path,
        nargs="+",
        default=[],
        help="Other first judgments for conflict checks only",
    )
    p.add_argument("--budget", type=int, default=1536)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--min-new", type=int, default=1)
    p.add_argument(
        "--by-source", action="store_true", help="Match the ID prefix before the first slash"
    )
    args = p.parse_args()
    files, report = balance(
        load_tasks(args.tasks),
        read_jsonl(args.repairs),
        read_jsonl(args.pairs),
        read_jsonl(args.review),
        read_jsonl(args.references),
        [r for file in args.base for r in read_jsonl(file)],
        (read_jsonl(file) for file in args.check),
        budget=args.budget,
        batch=args.batch,
        min_new=args.min_new,
        by_source=args.by_source,
    )
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for key, rows in files.items():
        dump(args.out / (key + ".jsonl"), rows, lines=True)
    dump(args.out / "audit.json", report)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
