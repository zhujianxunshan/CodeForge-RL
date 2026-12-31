"""Select training examples from verified, training-only model and submission pools."""

import argparse
import hashlib
import math
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

from codeforge.build import _signature
from codeforge.io import dump, identities, read_jsonl

SOURCES = ("student-self", "student-repairs-submission", "archived")


def _hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fingerprint(row):
    # Older manually collected pools may lack a fingerprint. Never infer one.
    return {"cases_sha256": row["cases_sha256"]} if "cases_sha256" in row else {}


def _check(rows, fields):
    identities(rows)
    for row in rows:
        if row["split"] != "train" or row.get("verified") is not True:
            raise ValueError("Supply verified training data only")
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in fields):
            raise ValueError("Missing or empty training field")


def _rounds(groups):
    for step in range(max(map(len, groups.values()), default=0)):
        for size in groups.values():
            if step < len(size):
                yield size[step]


def repairs(rows, counts=(2048, 2048, 4096)):
    """Draw at most one target per distinct failed submission, with explicit source quotas."""
    if len(counts) != 3 or any(type(n) is not int or n < 0 for n in counts) or not sum(counts):
        raise ValueError("Expected three nonnegative counts with positive total")
    _check(rows, ("origin", "code", "feedback", "target"))
    sources = defaultdict(dict)
    for row in rows:
        origin = row["origin"]
        target = _signature(row["target"])
        if origin not in SOURCES or not target or row["code"].strip() == row["target"].strip():
            raise ValueError("Bad origin, invalid target or unchanged failure")
        key = _hash(row["problem"] + "\x00" + row["code"].strip())
        if key in sources[origin]:
            raise ValueError("Duplicate failure in the same source")
        sources[origin][key] = (row, target[0])
    result = []
    used = set()
    for origin, quota in zip(SOURCES, counts):
        seed = "draw-v2" + origin
        tasks = defaultdict(list)
        for key, (row, sig) in sources[origin].items():
            if key not in used:
                tasks[row["id"]].append((key, row, sig))
        ordered = {
            k: sorted(tasks[k], key=lambda t: _hash(seed + t[0] + "|" + origin))
            for k in sorted(tasks, key=lambda x: _hash(seed + "q" + x))
        }
        freq = Counter()
        primary, overflow = [], []
        for key, row, sig in _rounds(ordered):
            freq[sig] += 1
            (primary if freq[sig] <= 2 else overflow).append((key, row))
        if len(primary) + len(overflow) < quota:
            raise ValueError(f"Insufficient distinct training failures for {origin}")
        for i, (key, row) in enumerate(chain(primary, overflow)):
            if i == quota:
                break
            used.add(key)
            result.append(
                dict(
                    {k: row[k] for k in ("id", "problem", "origin", "code", "feedback", "target")},
                    kind="repair",
                    split="train",
                    **_fingerprint(row),
                )
            )
    return result


def _verdict(row, syntax):
    """Keep the supplied judgment and generation length, never the tests or feedback."""
    return {
        "status": row["status"],
        "public_ok": row["public_ok"],
        "confirmed": row["checks"] >= 2,
        "tokens_out": row["tokens_out"],
        "code_sha": _hash(row["code"]),
        "ast_sha": syntax.hex(),
    }


def preferences(rows, limit=2048, rounds=6, *, evidence=None):
    """Cost-match pre-screened first attempts by generated length and hidden-only errors."""
    _check(rows, ("code",))
    if min(limit, rounds) < 1:
        raise ValueError("Use positive pair count and rounds")
    positive = set()
    groups = defaultdict(lambda: ({}, {}))
    for r in rows:
        if (
            r.get("kind") != "first"
            or r.get("status") not in ("pass", "wrong_answer")
            or type(r.get("public_ok")) is not bool
            or type(r.get("tokens_out")) is not int
            or not 1 <= r["tokens_out"] <= 768
        ):
            raise ValueError("Expected a judged first answer with a generated token count")
        passed = r["status"] == "pass"
        if passed and not r["public_ok"]:
            raise ValueError("An accepted answer must pass public tests")
        needed = 2 if passed or not r["public_ok"] else 1
        if type(r.get("checks")) is not int or r["checks"] < needed:
            raise ValueError("Insufficient consistent judgments")
        sig = _signature(r["code"])
        if not sig:
            raise ValueError("Expected valid, bounded Python in the preference pool")
        if passed:
            positive.add(sig[0])
        groups[r["id"]][int(passed)].setdefault(sig[0], r)

    edges = defaultdict(list)
    for task, (bad, good) in groups.items():
        for i, x in good.items():
            if i in bad:
                # The same program cannot supply a positive if its verdict was unstable.
                continue
            for j, y in bad.items():
                n, m = x["tokens_out"], y["tokens_out"]
                if j in positive or 5 * max(n, m) > 7 * min(n, m):
                    continue
                cost = abs(math.log(n / m)) + 0.001 * abs(n - m) - 0.16 * y["public_ok"]
                edges[task].append((cost, _hash(x["code"]), _hash(y["code"]), i, j))
        edges[task].sort()
    taken = set()
    result = []
    proofs = []
    for turn in range(rounds):
        for key in sorted(edges, key=lambda k: _hash(f"pair1 {turn} {k}")):
            for _, _, _, i, j in edges[key]:
                if i in taken or j in taken:
                    continue
                bad, good = groups[key]
                x, y = good[i], bad[j]
                result.append(
                    dict(
                        id=key,
                        problem=x["problem"],
                        split="train",
                        kind="first",
                        target=x["code"],
                        rejected=y["code"],
                        target_tokens=x["tokens_out"],
                        rejected_tokens=y["tokens_out"],
                        **_fingerprint(x),
                    )
                )
                if evidence is not None:
                    proofs.append(
                        {
                            "id": key,
                            "split": "train",
                            "problem_sha": _hash(x["problem"]),
                            **_fingerprint(x),
                            "target": _verdict(x, i),
                            "rejected": _verdict(y, j),
                        }
                    )
                taken.update((i, j))
                if len(result) == limit:
                    if evidence is not None:
                        evidence.extend(proofs)
                    return result
                break
    raise ValueError(f"Found {len(result)} distinct pairs, need {limit}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    for name in ("sft", "dpo"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--pool", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
        if name == "sft":
            cmd.add_argument(
                "--counts",
                type=int,
                nargs=3,
                default=(2048, 2048, 4096),
                metavar=("SELF", "SUBMISSION", "ARCHIVED"),
            )
        else:
            cmd.add_argument("--limit", type=int, default=2048)
            cmd.add_argument("--rounds", type=int, default=6)
            cmd.add_argument(
                "--evidence", type=Path, help="New JSONL of aligned verdicts, lengths and hashes"
            )
    args = p.parse_args()
    proof_path = getattr(args, "evidence", None)
    if proof_path is not None:
        if proof_path.resolve() == args.out.resolve() or proof_path.exists():
            p.error("--evidence needs a distinct, unused file")
        if not proof_path.parent.is_dir():
            p.error("Create the evidence directory first")
    rows = read_jsonl(args.pool)
    proofs = [] if proof_path is not None else None
    selected = (
        repairs(rows, args.counts)
        if args.stage == "sft"
        else preferences(rows, args.limit, args.rounds, evidence=proofs)
    )
    dump(args.out, selected, lines=True)
    if proof_path is not None:
        dump(proof_path, proofs, lines=True)
    print(
        f"Selected {len(selected)} {args.stage} rows over {len({r['id'] for r in selected})} tasks"
    )


if __name__ == "__main__":
    main()
