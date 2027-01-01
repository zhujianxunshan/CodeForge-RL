"""Join one passing first answer with two distinct types of observed failure."""

import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .build import _signature
from .io import case_digest, digest, dump, load_tasks, read_jsonl, validate, validate_tasks


def arguments(parser):
    parser.add_argument("--tasks", type=Path, required=True, help="Catalog with tests")
    parser.add_argument(
        "--references", type=Path, required=True, help="Judged first answers for target selection"
    )
    parser.add_argument(
        "--attempts",
        type=Path,
        required=True,
        action="append",
        help="Judged first answers for negative selection. Repeat for more sources",
    )
    parser.add_argument(
        "--audit",
        type=Path,
        action="append",
        default=[],
        help="Additional judgments for conflict detection only",
    )
    parser.add_argument(
        "--max-ratio",
        type=float,
        default=4.0,
        help="Maximum Python token length ratio between each negative and the target",
    )
    parser.add_argument(
        "--multiple-of",
        type=int,
        default=1,
        help="Keep a whole number of batches after stable ordering",
    )
    parser.add_argument("--out", type=Path, required=True, help="New private training JSONL")


def build(tasks, references, attempts, *, audit=(), max_ratio=4.0, multiple_of=1):
    """Use observed training verdicts only. This join never executes a program."""
    if type(multiple_of) is not int or multiple_of < 1:
        raise ValueError("Use a positive --multiple-of")
    if type(max_ratio) not in (int, float) or not math.isfinite(max_ratio) or max_ratio < 1:
        raise ValueError("Use a finite --max-ratio of at least one")
    index = {
        x["id"]: (x["problem"], case_digest(x))
        for x in validate_tasks(tasks)
        if x["split"] == "train"
    }
    statuses = defaultdict(set)
    positives = {}
    negatives = defaultdict(list)
    stats = Counter()

    def observe(source, role):
        for row in validate(source):
            uid = row["id"]
            if row["split"] != "train" or index.get(uid) != (
                row["problem"],
                row.get("cases_sha256"),
            ):
                raise ValueError("Mismatched training split, problem or case fingerprint")
            if row.get("repair") is not None:
                raise ValueError("Use first-answer judgments only")
            first = row["first"]
            code = first["code"]
            state = first["status"]
            sig = _signature(code)
            if sig:
                statuses[uid, sig[0]].add(state)
            if role == "references":
                if uid in positives:
                    raise ValueError("Supply at most one reference per task")
                positives[uid] = (code, sig, state)
            elif (
                role == "attempts" and sig and state in ("wrong_answer", "runtime_error", "timeout")
            ):
                negatives[uid].append((code, sig, state))

    observe(references, "references")
    for stream in attempts:
        observe(stream, "attempts")
    for stream in audit:
        observe(stream, "audit")

    selected = []
    for uid, (target, positive, state) in positives.items():
        if state != "pass" or not positive or statuses[uid, positive[0]] != {"pass"}:
            stats["unusable_reference"] += 1
            continue
        options = defaultdict(list)
        for code, (key, size), status in negatives[uid]:
            if key == positive[0] or statuses[uid, key] != {status}:
                continue
            ratio = max(size, positive[1]) / min(size, positive[1])
            if ratio <= max_ratio:
                options[status].append((ratio, digest(code), code))
        if not options["wrong_answer"]:
            stats["no_wrong_answer"] += 1
            continue
        # Timeouts are rarer. Preserve one when present, then fall back to an exception.
        alternate = "timeout" if options["timeout"] else "runtime_error"
        if not options[alternate]:
            stats["no_execution_failure"] += 1
            continue
        problem, cases = index[uid]
        row = dict(
            id=uid,
            kind="first",
            problem=problem,
            split="train",
            cases_sha256=cases,
            target=target,
            rejected=min(options["wrong_answer"])[2],
            rejected_alt=min(options[alternate])[2],
        )
        selected.append((digest([uid, cases]), row, alternate))

    selected.sort(key=lambda item: item[0])
    size = len(selected) // multiple_of * multiple_of
    if not size:
        raise ValueError("No complete batch of distinct, consistent training triples")
    stats["incomplete_batch"] = len(selected) - size
    output = [row for _, row, _ in selected[:size]]
    return output, dict(
        rows=size,
        references=len(positives),
        excluded=dict(stats),
        alternate_status=dict(Counter(s for _, _, s in selected[:size])),
        max_ratio=max_ratio,
        multiple_of=multiple_of,
        rows_sha256=digest(output),
        execution_verified=False,
    )


def run(args):
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("Output already exists")
    rows, summary = build(
        load_tasks(args.tasks),
        read_jsonl(args.references),
        (read_jsonl(p) for p in args.attempts),
        audit=(read_jsonl(p) for p in args.audit),
        max_ratio=args.max_ratio,
        multiple_of=args.multiple_of,
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.out.parent) as directory:
        path = Path(directory) / "triples.jsonl"
        dump(path, rows, lines=True)
        path.chmod(0o600)
        os.link(path, args.out)
    return dict(summary, out=str(args.out))
