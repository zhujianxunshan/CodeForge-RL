"""Make a training-only GRPO file. Never include test rows or expected outputs."""

import argparse
import os
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from codeforge.io import case_digest, dump, load_tasks, read_jsonl, validate
from codeforge.pipeline import eligible


def prepare(tasks, attempts, *, prompts):
    """Select one problem prompt and/or one observed public failure per training problem."""
    if prompts not in ("first", "repair", "both") or (prompts == "first") != (attempts is None):
        raise ValueError("Supply judged --attempts exactly when requesting repair prompts")
    catalog = {task["id"]: task for task in tasks if task["split"] == "train"}
    failures = defaultdict(list)
    if attempts is not None:
        for row in validate(attempts):
            if row["split"] != "train":
                continue
            task = catalog.get(row["id"])
            if (
                not task
                or row["problem"] != task["problem"]
                or row.get("cases_sha256") != case_digest(task)
            ):
                raise ValueError("Mismatched training identity or case fingerprint")
            first = row["first"]
            if (
                first["status"] in ("wrong_answer", "runtime_error")
                and eligible(first)
                and first["feedback"].strip()
                and first["code"].strip()
            ):
                failures[row["id"]].append((row["trial"], first))
    rows = []
    for name, task in catalog.items():
        base = dict(id=name, problem=task["problem"], split="train", cases_sha256=case_digest(task))
        if prompts != "repair":
            rows.append(dict(base, kind="first"))
        if failures[name]:
            _, first = min(failures[name], key=lambda pair: pair[0])
            rows.append(dict(base, kind="repair", code=first["code"], feedback=first["feedback"]))
    if not rows:
        raise ValueError("No matching training prompts")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument(
        "--attempts", type=Path, help="Trusted local judge results with public feedback"
    )
    parser.add_argument("--prompts", choices=("first", "both", "repair"), default="first")
    parser.add_argument("--out", type=Path, required=True, help="New private training JSONL")
    args = parser.parse_args()
    rows = prepare(
        load_tasks(args.tasks),
        read_jsonl(args.attempts) if args.attempts else None,
        prompts=args.prompts,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        data = Path(tmp) / "training.jsonl"
        dump(data, rows, lines=True)
        data.chmod(0o600)
        os.link(data, args.out)
    first = sum(row["kind"] == "first" for row in rows)
    print(f"{len(rows)} prompts, {first} first and {len(rows) - first} repair")


if __name__ == "__main__":
    main()
