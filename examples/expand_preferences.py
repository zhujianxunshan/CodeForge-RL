"""Add at most one verified first-answer pair per task and compare real failed retries.

Only the local data builder sees the training catalog. This script accepts verdicts
from the isolated judge and never executes candidate code or loads model weights.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from codeforge.io import case_digest, digest, dump, identities, load_tasks, read_jsonl, validate
from codeforge.pairs import witnessed_pair

PAIR_FIELDS = ("id", "split", "problem", "cases_sha256", "kind", "target", "rejected")


def tokenizer_filter(tokenizer):
    """Use the same token checks as the 3B trainer, including the problem-only NLL."""
    from codeforge.training.engine import encode

    opts = SimpleNamespace(profile="coder-3b", method="dpo", max_length=3650, rpo_anchor="problem")

    def fits(row):
        try:
            encode(tokenizer, row, opts)
        except ValueError as exc:
            if str(exc).startswith(
                (
                    "Target exceeds",
                    "Identical or over-budget",
                    "Problem-only prompt exceeds",
                    "Reserved token inside answer",
                )
            ):
                return False
            raise
        return True

    return fits


def _key(row):
    return row["id"], row["target"], row["rejected"]


def _label(verdict):
    return verdict["status"], verdict["public_ok"], verdict["feedback"]


def _evidence(tasks, sources):
    index = {t["id"]: (t["problem"], case_digest(t)) for t in tasks if t["split"] == "train"}
    if not index or len(index) != len(tasks):
        raise ValueError("Use a distinct training catalog for expansion")
    evidence = defaultdict(set)
    for name, rows in sources.items():
        if not rows:
            continue
        for row in validate(rows):
            key = row["id"]
            if row["split"] != "train" or index.get(key) != (
                row["problem"],
                row.get("cases_sha256"),
            ):
                raise ValueError("Verdict does not match the task, split or cases")
            if name != "retries" and row.get("repair") is not None:
                raise ValueError("Separate first-answer and retry sources")
            for phase in ("first", "repair"):
                result = row.get(phase)
                if result and result["code"].strip():
                    evidence[key, result["code"]].add(_label(result))
    return index, evidence


def _historical(history, index, audit, evidence, retries, fits):
    checked = {}
    for row in audit:
        checked[row["id"], row["first"]["code"]] = _label(row["first"])[0]
    observed = {}
    for row in retries:
        key = row["id"], row["first"]["code"]
        if key in observed:
            raise ValueError("Expected one recorded retry for each initial program")
        observed[key] = row
    records = {"replay": [], "copy": [], "observed": []}
    reasons = Counter()
    seen = set()
    for x in history:
        if (
            not set(PAIR_FIELDS).issubset(x)
            or x["kind"] != "first"
            or x["split"] != "train"
            or index.get(x["id"]) != (x["problem"], x["cases_sha256"])
            or x["target"].strip() == x["rejected"].strip()
            or checked.get((x["id"], x["target"])) != "pass"
            or checked.get((x["id"], x["rejected"])) != "wrong_answer"
            or _key(x) in seen
        ):
            raise ValueError("Expected distinct, verified historical pairs")
        seen.add(_key(x))
        pair = {k: x[k] for k in PAIR_FIELDS}
        if not fits(pair):
            raise ValueError("Original pair does not fit the tokenizer budget")
        key = pair["id"], pair["rejected"]
        row = observed.get(key)
        copy = changed = pair
        reason = "missing_retry"
        if row:
            result = row.get("repair")
            codes = [pair["target"], pair["rejected"]]
            if result and result["code"].strip():
                codes.append(result["code"])
            if any(len(evidence[x["id"], code]) != 1 for code in codes):
                reason = "inconsistent"
            elif not result:
                reason = "missing_retry"
            elif result["code"].strip() == pair["rejected"].strip():
                reason = "unchanged"
            elif result["status"] != "wrong_answer":
                reason = "retry_" + result["status"]
            else:
                a = witnessed_pair(pair, row, "copy")
                b = witnessed_pair(pair, row, "observed")
                if a["kind"] != "repair" or b["kind"] != "repair":
                    reason = "ineligible"
                elif not (fits(a) and fits(b)):
                    reason = "token_filter"
                else:
                    reason = "used"
                    copy, changed = a, b
        reasons[reason] += 1
        records["replay"].append(pair)
        records["copy"].append(copy)
        records["observed"].append(changed)
    return records, reasons, seen


def _fresh(tasks, sources, evidence, seen, fits, batch):
    positives = defaultdict(list)
    negatives = defaultdict(list)
    for name in ("base", "student", "teacher"):
        for row in sorted(sources[name], key=lambda r: r["trial"]):
            value = row["first"]
            if value["status"] == "pass":
                positives[row["id"]].append((name, row["trial"], value["code"]))
            if name == "base" and value["status"] == "wrong_answer":
                negatives[row["id"]].append((row["trial"], value["code"]))
    reasons = Counter()
    accepted = []
    for task in tasks:
        k = task["id"]
        if not positives[k] or not negatives[k]:
            reason = "missing_both"
            if positives[k]:
                reason = "missing_negative"
            elif negatives[k]:
                reason = "missing_solution"
            reasons[reason] += 1
            continue
        src, pos_trial, target = positives[k][0]
        neg_trial, rejected = negatives[k][0]
        pair = dict(
            id=k,
            split="train",
            problem=task["problem"],
            kind="first",
            cases_sha256=case_digest(task),
            target=target,
            rejected=rejected,
        )
        if target.strip() == rejected.strip():
            reasons["identical"] += 1
        elif any(len(evidence[k, code]) != 1 for code in (target, rejected)):
            reasons["inconsistent"] += 1
        elif _key(pair) in seen:
            reasons["historical_duplicate"] += 1
        elif not fits(pair):
            reasons["token_filter"] += 1
        else:
            accepted.append((pair, src, pos_trial, neg_trial))
    accepted.sort(key=lambda r: digest(r[0]))
    tail = len(accepted) % batch
    kept = accepted[: len(accepted) - tail]
    reasons.update(tail=tail, used=len(kept))
    counts = {
        "tasks": len(tasks),
        "outcomes": dict(reasons),
        "positive_source": dict(Counter(r[1] for r in kept)),
        "positive_trial": dict(Counter(str(r[2]) for r in kept)),
        "negative_trial": dict(Counter(str(r[3]) for r in kept)),
    }
    return [r[0] for r in kept], counts


def expand(tasks, history, *, audit, base, student, teacher, retries, fits, batch=16):
    """All arms preserve row order and chosen code. Drop incomplete fresh batches."""
    if type(batch) is not int or batch < 1 or not history or len(history) % batch:
        raise ValueError("Start from complete historical batches")
    identities(history)
    sources = dict(audit=audit, base=base, student=student, teacher=teacher, retries=retries)
    index, evidence = _evidence(tasks, sources)
    # Never let a contradictory or missing historical audit change the fixed parent pool.
    if len({(x["id"], x["first"]["code"]) for x in audit}) != len(audit):
        raise ValueError("Historical audit must contain one verdict per program")
    rows, eligibility, seen = _historical(history, index, audit, evidence, retries, fits)
    fresh, counts = _fresh(tasks, sources, evidence, seen, fits, batch)
    if eligibility["used"] < batch:
        rows = {"replay": rows["replay"]}
    for items in rows.values():
        items.extend(fresh)
    return rows, {
        "arms": list(rows),
        "batch": batch,
        "history": len(history),
        "historical_contexts": dict(eligibility),
        "sources": {k: len(v) for k, v in sources.items()},
        "conflicting_verdicts": sum(len(v) > 1 for v in evidence.values()),
        "fresh": counts,
        "total": len(rows["replay"]),
        "tasks": len({r["id"] for r in rows["replay"]}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tasks", "history", "model", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("audit", "base", "student", "teacher", "retries"):
        parser.add_argument(
            "--" + key, type=Path, nargs="+", required=key in ("base", "audit"), default=[]
        )
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    tasks = load_tasks(args.tasks)
    sources = {
        k: [r for fn in getattr(args, k) for r in read_jsonl(fn)]
        for k in ("audit", "base", "student", "teacher", "retries")
    }
    rows, counts = expand(
        tasks, read_jsonl(args.history), **sources, fits=tokenizer_filter(tok), batch=args.batch
    )
    args.out.mkdir(mode=0o700, parents=True)
    for name, records in rows.items():
        dump(args.out / (name + ".jsonl"), records, lines=True)
    dump(args.out / "counts.json", counts)
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
