"""Stage small Python edits for judging and join observed wrong answers to training pairs."""

import os
import tokenize
from collections import Counter, defaultdict
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from .build import _signature
from .io import case_digest, digest, dump, load_tasks, read_jsonl, validate, validate_tasks

# Only replace one complete Python token. Preserve whitespace, names, comments and strings.
_SWAPS = {
    ">": ">=",
    ">=": ">",
    "<": "<=",
    "<=": "<",
    "==": "!=",
    "!=": "==",
    "+": "-",
    "-": "+",
    "and": "or",
    "or": "and",
    "True": "False",
    "False": "True",
    "0": "1",
    "1": "0",
    "2": "1",
}
_KEYS = {"id", "kind", "split", "problem", "cases_sha256", "target", "rejected"}


def arguments(parser):
    parser.add_argument("--tasks", required=True, type=Path, help="Private catalog with tests")
    parser.add_argument(
        "--pairs", required=True, type=Path, help="One first-answer pair per training task"
    )
    parser.add_argument(
        "--evidence",
        required=True,
        type=Path,
        action="append",
        help="Judged training answers backing both sides of each original pair. Repeat for more files",
    )
    parser.add_argument(
        "--limit", type=int, default=3, help="Maximum candidates per target, 1 to 8"
    )
    parser.add_argument(
        "--judged", type=Path, help="Rebuild the pairs after judging all staged edits"
    )
    parser.add_argument("--out", required=True, type=Path, help="New private JSONL file")


def _proposals(pair, seen, limit):
    """Return distinct parsed edits in stable order. Parsing does not test a program."""
    code = pair["target"]
    lines = code.split("\n")
    choices = []
    # Do not edit interpolated strings, including on Python versions that tokenize expressions.
    depth = 0
    for tok in tokenize.generate_tokens(StringIO(code).readline):
        kind = tokenize.tok_name[tok.type]
        if kind in ("FSTRING_START", "TSTRING_START"):
            depth += 1
        if kind in ("FSTRING_END", "TSTRING_END"):
            depth -= 1
        if depth or tok.type not in (tokenize.OP, tokenize.NAME, tokenize.NUMBER):
            continue
        word = tok.string
        if word in _SWAPS:
            number, start = tok.start
            end = tok.end[1]
            rank = digest(["mutation-v1", pair["id"], pair["cases_sha256"], number, start, word])
            choices.append((rank, number - 1, start, end, word))
    used = set(seen)
    produced = 0
    # Bound repeated parsing even on a long sequence of unusable edits.
    for _, i, start, end, word in sorted(choices)[:64]:
        line = lines[i]
        rewrite = line[:start] + _SWAPS[word] + line[end:]
        edited = "\n".join([*lines[:i], rewrite, *lines[i + 1 :]])
        signature = _signature(edited)
        if not signature or signature[0] in used:
            continue
        used.add(signature[0])
        yield edited
        produced += 1
        if produced == limit:
            break


def _check(rows, catalog):
    for row in validate(rows):
        task = catalog.get(row["id"])
        if (
            not task
            or row["split"] != "train"
            or row["problem"] != task["problem"]
            or row.get("cases_sha256") != case_digest(task)
        ):
            raise ValueError("Judgment disagrees with the training catalog")
        if row.get("repair") is not None:
            raise ValueError("Supply first-answer judgments only")
        yield row


def _evidence(catalog, pairs, streams):
    required = {}
    seen = defaultdict(set)
    outcomes = defaultdict(set)
    for p in pairs:
        if (
            not isinstance(p, dict)
            or set(p) != _KEYS
            or p["kind"] != "first"
            or p["split"] != "train"
            or not isinstance(p["id"], str)
        ):
            raise ValueError("Use two-way first-answer training pairs only")
        uid = p["id"]
        if uid in required:
            raise ValueError("Use one pair per task in this step")
        task = catalog.get(uid)
        if not task or p["problem"] != task["problem"] or p["cases_sha256"] != case_digest(task):
            raise ValueError("Pair disagrees with the training catalog")
        required[uid] = {}
        for key, status in (("target", "pass"), ("rejected", "wrong_answer")):
            code = p[key]
            signature = _signature(code) if isinstance(code, str) else None
            if not signature or signature[0] in required[uid]:
                raise ValueError("Need two distinct parseable Python programs per pair")
            required[uid][signature[0]] = (code, status)
    if not required:
        raise ValueError("No training pairs")
    exact = set()
    for stream in streams:
        for row in _check(stream, catalog):
            uid, result = row["id"], row["first"]
            if uid not in required:
                continue
            code, status = result["code"], result["status"]
            signature = _signature(code)
            if signature:
                tree = signature[0]
                seen[uid].add(tree)
                if tree in required[uid]:
                    outcomes[uid, tree].add(status)
                    if required[uid][tree] == (code, status):
                        exact.add((uid, tree))
    if any(
        (uid, tree) not in exact or outcomes[uid, tree] != {status}
        for uid, values in required.items()
        for tree, (_, status) in values.items()
    ):
        raise ValueError("Missing exact verdict or conflicting verdict for the same parsed program")
    return seen


def build(tasks, pairs, evidence, *, limit=3, judged=None):
    """Reconstruct the request set in both phases. Never infer failure from an edit."""
    if type(limit) is not int or not 1 <= limit <= 8:
        raise ValueError("Use a candidate limit from 1 to 8")
    catalog = {
        t["id"]: t
        for t in validate_tasks(tasks)
        if t["split"] == "train" and "python_entry" not in t
    }
    pairs = list(pairs)
    seen = _evidence(catalog, pairs, evidence)
    pending = {}
    for p in pairs:
        uid = p["id"]
        for trial, code in enumerate(_proposals(p, seen[uid], limit)):
            pending[uid, trial] = dict(
                id=uid, trial=trial, first=code, cases_sha256=p["cases_sha256"]
            )
    if not pending:
        raise ValueError("No eligible edits for judging")
    requests = list(pending.values())
    stats = dict(
        pairs=len(pairs),
        limit=limit,
        candidates=len(requests),
        tasks_with_candidates=len({k[0] for k in pending}),
        candidates_sha256=digest(requests),
        input_sha256=digest(pairs),
        execution_verified=False,
    )
    if judged is None:
        return requests, dict(stats, stage="candidates")
    counts = Counter()
    wrong = {}
    for row in _check(judged, catalog):
        uid, trial, result = row["id"], row["trial"], row["first"]
        candidate = pending.pop((uid, trial), None)
        if candidate is None or result["code"] != candidate["first"]:
            raise ValueError("Unexpected candidate or modified program text")
        counts[result["status"]] += 1
        if result["status"] == "wrong_answer" and (uid not in wrong or trial < wrong[uid][0]):
            wrong[uid] = trial, result["code"]
    if pending:
        raise ValueError("Incomplete candidate judgments")
    output = [dict(p, rejected=wrong[p["id"]][1]) if p["id"] in wrong else dict(p) for p in pairs]
    return output, dict(
        stats,
        stage="pairs",
        outcomes=dict(counts),
        changed=len(wrong),
        unchanged=len(pairs) - len(wrong),
        rows_sha256=digest(output),
    )


def run(args):
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("Output already exists")
    data, report = build(
        load_tasks(args.tasks),
        read_jsonl(args.pairs),
        (read_jsonl(p) for p in args.evidence),
        limit=args.limit,
        judged=read_jsonl(args.judged) if args.judged is not None else None,
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.out.parent) as folder:
        temp = Path(folder) / "rows.jsonl"
        dump(temp, data, lines=True)
        temp.chmod(0o600)
        os.link(temp, args.out)
    return dict(report, out=str(args.out))
