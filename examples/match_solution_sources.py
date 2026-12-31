"""Match genuine first answers to corrected SFT targets without changing the tasks."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from codeforge.build import _signature
from codeforge.io import case_digest, digest, dump, identities, load_tasks, read_jsonl, validate
from codeforge.verify_data import clean


def _code_hash(code):
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _check(rows, index):
    for row in rows:
        if row["split"] != "train" or index.get(row["id"]) != (
            row["problem"],
            row.get("cases_sha256"),
        ):
            raise ValueError("Mismatched training task, test fingerprint or problem statement")
        if row.get("repair") is not None:
            raise ValueError("Use first-answer judgments only")


def _review(catalog, index, repairs, pairs, review):
    """Reject old labels that no longer hold, stale feedback and missing evidence."""
    _check(validate(review), index)
    evidence = {}
    for row in review:
        key = row["id"], row["cases_sha256"], row["first"]["code"]
        if key in evidence:
            raise ValueError("Expected one verification per distinct program and problem")
        evidence[key] = row["first"]
    excluded = set()
    for rows, kind, field in ((repairs, "repair", "code"), (pairs, "first", "rejected")):
        identities(rows)
        _check(rows, index)
        for row in rows:
            if row.get("kind") != kind:
                raise ValueError("Supply verified repair SFT examples and first-answer pairs")
            for k in ("target", field):
                text = row.get(k)
                if (
                    not isinstance(text, str)
                    or (row["id"], row["cases_sha256"], text) not in evidence
                ):
                    raise ValueError("Missing program or verification record")
                sig = _signature(text)
                if sig:
                    excluded.add((row["id"], sig[0]))
    pools = {"sft": repairs, "dpo": pairs}
    if clean(pools, catalog, evidence)[0] != pools:
        raise ValueError("Verify all training labels and refresh public feedback before matching")
    return excluded


def _candidates(sources, index, excluded):
    """A formatting variant of a failed program is ineligible even if it passed once."""
    status = defaultdict(set)
    chosen = {}
    trials = passes = 0
    for rows in sources:
        _check(validate(rows), index)
        for r in rows:
            trials += 1
            result = r["first"]
            passed = result["status"] == "pass"
            passes += passed
            text = result["code"]
            sig = _signature(text)
            if not sig:
                continue
            key = r["id"], sig[0]
            status[key].add(passed)
            if passed:
                candidate = (_code_hash(text), text, sig[1])
                if key not in chosen or candidate < chosen[key]:
                    chosen[key] = candidate

    available = defaultdict(list)
    for key, value in chosen.items():
        if key not in excluded and status[key] == {True}:
            available[key[0]].append(value)
    return available, {
        "first_attempts": trials,
        "first_passes": passes,
        "distinct_parsed_passes": len(chosen),
        "excluded_overlap": len(chosen.keys() & excluded),
        "conflicts_after_overlap": sum(len(status[k]) > 1 for k in chosen.keys() - excluded),
        "eligible_solutions": sum(map(len, available.values())),
    }


def _matches(repairs, available, bound):
    slots = defaultdict(list)
    for i, row in enumerate(repairs):
        sig = _signature(row["target"])
        if sig:
            slots[row["id"]].append((i, *sig))
    selected = {}
    for task, positions in slots.items():
        edges = []
        for i, ast_key, length in positions:
            for code_key, text, n in available.get(task, ()):
                cost = Fraction(max(length, n), min(length, n))
                if cost <= bound:
                    edges.append((cost, i, code_key, ast_key, text, length, n))
        seen_targets, seen_answers = set(), set()
        for _, i, code_key, ast_key, text, length, n in sorted(edges):
            if ast_key not in seen_targets and code_key not in seen_answers:
                seen_targets.add(ast_key)
                seen_answers.add(code_key)
                selected[i] = (text, length, n)
    return selected


def match(tasks, repairs, pairs, review, sources, max_ratio=1.4):
    """Keep row positions and independently verify the labels used for matching."""
    if type(max_ratio) not in (int, float) or not math.isfinite(max_ratio) or max_ratio < 1:
        raise ValueError("Use a finite lexical length ratio of at least one")
    catalog = {t["id"]: t for t in tasks if t["split"] == "train"}
    if not catalog or len(catalog) != len(tasks):
        raise ValueError("Expected a distinct training catalog")
    index = {key: (task["problem"], case_digest(task)) for key, task in catalog.items()}
    excluded = _review(catalog, index, repairs, pairs, review)
    available, summary = _candidates(sources, index, excluded)
    selected = _matches(repairs, available, Fraction(str(max_ratio)))
    if not selected:
        raise ValueError("No non-overlapping verified solution matched an SFT target")
    output = {"repair": list(repairs), "relabel": list(repairs), "fresh": list(repairs)}
    for i, (text, _, _) in selected.items():
        row = repairs[i]
        public = {k: row[k] for k in ("id", "split", "problem", "cases_sha256")}
        output["relabel"][i] = dict(public, kind="first", target=row["target"])
        output["fresh"][i] = dict(public, kind="first", target=text)
    summary.update(
        rows=len(repairs),
        tasks=len({x["id"] for x in repairs}),
        preference_rows=len(pairs),
        preference_sha256=digest(pairs),
        max_ratio=max_ratio,
        matched_rows=len(selected),
        matched_tasks=len({repairs[i]["id"] for i in selected}),
        replaced_lexical_tokens=sum(v[1] for v in selected.values()),
        fresh_lexical_tokens=sum(v[2] for v in selected.values()),
        digests={k: digest(v) for k, v in output.items()},
    )
    return output, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("tasks", "repairs", "pairs", "review", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--first", type=Path, nargs="+", required=True)
    parser.add_argument("--max-ratio", type=float, default=1.4)
    args = parser.parse_args()
    outputs, audit = match(
        load_tasks(args.tasks),
        read_jsonl(args.repairs),
        read_jsonl(args.pairs),
        read_jsonl(args.review),
        (read_jsonl(p) for p in args.first),
        args.max_ratio,
    )
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for key, data in outputs.items():
        dump(args.out / (key + ".jsonl"), data, lines=True)
    dump(args.out / "audit.json", audit)
    print(json.dumps(audit, sort_keys=True))


if __name__ == "__main__":
    main()
