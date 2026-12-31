"""Construct matched prompt variants after verifying labels on the training catalog."""

import argparse
import json
from pathlib import Path

from codeforge.io import case_digest, digest, dump, identities, load_tasks, read_jsonl, validate
from codeforge.pairs import contextual_pairs
from codeforge.verify_data import clean


def complete_batches(rows, batch, allowed=None):
    """Seed-independent selection. Every arm sees all selected pairs in the same order."""
    if type(batch) is not int or batch < 1:
        raise ValueError("Use a positive batch size")
    keep = {}
    excluded = 0
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Expected train examples only")
        if allowed is not None and row["id"] not in allowed:
            excluded += 1
            continue
        keep[digest(row)] = row
    tail = len(keep) % batch
    result = [keep[key] for key in sorted(keep)[: len(keep) - tail]]
    if not result:
        raise ValueError("Not enough verified training examples for one batch")
    return result, {
        "source_rows": len(rows),
        "excluded": excluded,
        "duplicates": len(rows) - len(keep) - excluded,
        "tail": tail,
        "rows": len(result),
        "tasks": len({row["id"] for row in result}),
        "steps": len(result) // batch,
    }


def prepare(pools, catalog, evidence_rows, allowed, sft_batch, pair_batch):
    """Resolve evidence by task, test fingerprint and exact program, never by row position."""
    hashes = {name: case_digest(task) for name, task in catalog.items()}
    if allowed is not None:
        for task in allowed:
            name = task["id"]
            if task["split"] != "train" or (
                name in catalog
                and (
                    task["problem"] != catalog[name]["problem"] or case_digest(task) != hashes[name]
                )
            ):
                raise ValueError("The eligibility catalog conflicts with the training tasks")
        allowed = {task["id"] for task in allowed}
    evidence = {}
    first = []
    for i, row in enumerate(evidence_rows):
        name = row["id"]
        if (
            name not in catalog
            or row["split"] != "train"
            or catalog[name]["split"] != "train"
            or row.get("repair") is not None
            or row["problem"] != catalog[name]["problem"]
            or row.get("cases_sha256") != hashes[name]
        ):
            raise ValueError("Mismatched verification record")
        key = name, hashes[name], row["first"]["code"]
        if key in evidence:
            raise ValueError("Duplicate program in verification results")
        evidence[key] = row["first"]
        first.append(dict(row, trial=i))
    validate(first)
    for method, rows in pools.items():
        for row in rows:
            name = row["id"]
            if (
                row["split"] != "train"
                or name not in catalog
                or row["problem"] != catalog[name]["problem"]
                or row.get("cases_sha256", hashes[name]) != hashes[name]
                or row["kind"] != {"sft": "repair", "dpo": "first"}[method]
            ):
                raise ValueError("Use matched repair SFT rows and first-answer DPO pairs")
            for column in ("target", "code" if method == "sft" else "rejected"):
                if (name, hashes[name], row[column]) not in evidence:
                    raise ValueError("Missing verification for a training program")
    filtered, audit = clean(pools, catalog, evidence)
    sft, sft_counts = complete_batches(filtered["sft"], sft_batch, allowed)
    pairs, pair_counts = complete_batches(filtered["dpo"], pair_batch, allowed)
    identities(sft + pairs)
    data = {"sft": sft}
    contexts = {}
    for context in ("first", "mixed", "public"):
        rows = contextual_pairs(pairs, first, context)
        data[context] = rows
        contexts[context] = sum(row["kind"] == "repair" for row in rows)
    return data, {
        "audit": audit,
        "sft": sft_counts,
        "dpo": pair_counts,
        "repair_prompts": contexts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--allowed", type=Path, help="Optional eligible training task catalog")
    parser.add_argument("--sft", type=Path, required=True, help="Original repair SFT pool")
    parser.add_argument("--dpo", type=Path, required=True, help="Original first-answer pairs")
    parser.add_argument("--verification", type=Path, required=True, help="verify-data output")
    parser.add_argument("--sft-batch", type=int, default=32)
    parser.add_argument("--pair-batch", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pools = {name: read_jsonl(getattr(args, name)) for name in ("sft", "dpo")}
    catalog = {row["id"]: row for row in load_tasks(args.tasks)}
    verdicts = validate(read_jsonl(args.verification / "verdicts.jsonl"))
    allowed = load_tasks(args.allowed) if args.allowed else None
    data, counts = prepare(pools, catalog, verdicts, allowed, args.sft_batch, args.pair_batch)
    args.out.mkdir(mode=0o700, parents=True)
    for name, rows in data.items():
        dump(args.out / (name + ".jsonl"), rows, lines=True)
    dump(args.out / "counts.json", counts)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
