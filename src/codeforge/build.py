"""Derive training data from judged Python trajectories without executing code."""

import ast
import math
import tokenize
from collections import Counter, defaultdict
from hashlib import sha256
from io import StringIO
from itertools import islice, zip_longest

from .io import validate

_SKIP = {
    tokenize.COMMENT,
    tokenize.ENDMARKER,
    tokenize.NEWLINE,
    tokenize.NL,
    tokenize.INDENT,
    tokenize.DEDENT,
}
_PUBLIC_FAILURES = {"wrong_answer", "runtime_error", "timeout", "output_limit"}


def _signature(code):
    """Ignore formatting in identity and count significant Python tokens."""
    if not code.strip() or len(code.encode("utf-8")) > 128 * 1024:
        return None
    try:
        # Bound parser work before building syntax trees from model output.
        tokens = tokenize.generate_tokens(StringIO(code).readline)
        length = sum(t.type not in _SKIP for t in tokens)
        if not 0 < length <= 4096:
            return None
        tree = ast.parse(code)
        if not tree.body:
            return None
        key = sha256(ast.dump(tree).encode("utf-8")).digest()
    except (SyntaxError, ValueError, tokenize.TokenError, RecursionError, OverflowError):
        return None
    return key, length


def _pairs(positives, negatives, max_ratio, limit):
    """Match each positive to the nearest unused wrong answer for this task."""
    available = dict(negatives)
    for trial, code, size in positives.values():
        if not available or limit == 0:
            break
        matches = []
        for key, (other, _, length, public_ok) in available.items():
            ratio = max(size, length) / min(size, length)
            if ratio <= max_ratio:
                matches.append((ratio, not public_ok, other, key))
        if matches:
            key = min(matches)[-1]
            other, rejected, length, _ = available.pop(key)
            yield {
                "kind": "first",
                "trial": trial,
                "rejected_trial": other,
                "target": code,
                "rejected": rejected,
                "target_tokens": size,
                "rejected_tokens": length,
            }
            limit -= 1


def _select(trials, max_ratio, limit):
    # A program with contradictory verdicts is unsuitable for either label.
    labels = defaultdict(set)
    annotated = []
    for row in trials:
        entries = []
        # A fresh problem-only sample cannot stand in for a feedback-conditioned repair.
        repair = row.get("repair") if row.get("retry_strategy", "repair") == "repair" else None
        for result in (row["first"], repair):
            sig = _signature(result["code"]) if result and result["status"] != "invalid" else None
            if sig:
                labels[sig[0]].add(result["status"] == "pass")
            entries.append(sig)
        annotated.append((row, *entries))

    positives, negatives, repairs, states = {}, {}, {}, {}
    for row, sig, fixed in annotated:
        if not sig or len(labels[sig[0]]) > 1:
            continue
        trial = row["trial"]
        first = row["first"]
        code = first["code"]
        key, length = sig
        if first["status"] == "pass" and first["public_ok"]:
            positives.setdefault(key, (trial, code, length))
            continue
        if first["status"] == "wrong_answer":
            negatives.setdefault(key, (trial, code, length, first["public_ok"]))

        # Hidden-only failures can be negatives but never supply repair input.
        if first["public_ok"] or first["status"] not in _PUBLIC_FAILURES:
            continue
        if not first["feedback"].strip():
            continue
        state = {"kind": "repair", "trial": trial, "code": code, "feedback": first["feedback"]}
        states.setdefault(key, state)
        repair = row.get("repair")
        if (
            fixed
            and fixed[0] != key
            and len(labels[fixed[0]]) == 1
            and repair["status"] == "pass"
            and repair["public_ok"]
        ):
            repairs.setdefault(key, dict(state, target=repair["code"]))

    firsts = ({"kind": "first", "trial": t, "target": c} for t, c, _ in positives.values())
    mixed = (
        item for pair in zip_longest(firsts, repairs.values()) for item in pair if item is not None
    )
    yield "sft", islice(mixed, limit)
    yield "dpo", _pairs(positives, negatives, max_ratio, limit)
    yield "grpo", islice(states.values(), limit)
    if not (positives or repairs):
        counts = Counter(row["first"]["status"] for row in trials)
        yield "review", [{"reason": "no_verified_solution", "first_statuses": dict(counts)}]


def build(rows, max_ratio=1.4, per_task=6):
    """Build four deterministic pools from validated trajectories, capped per task."""
    if type(max_ratio) not in (int, float) or not math.isfinite(max_ratio) or max_ratio < 1:
        raise ValueError("max_ratio must be finite and at least 1")
    if type(per_task) is not int or per_task < 1:
        raise ValueError("per_task must be a positive integer")

    grouped = defaultdict(list)
    for row in validate(list(rows)):
        if row["split"] == "train":
            grouped[row["id"]].append(row)

    pools = {key: [] for key in ("sft", "dpo", "grpo", "review")}
    for task in sorted(grouped):
        trials = sorted(grouped[task], key=lambda row: row["trial"])
        common = {"id": task, "problem": trials[0]["problem"], "split": "train"}
        if trials[0].get("cases_sha256"):
            common["cases_sha256"] = trials[0]["cases_sha256"]
        for name, items in _select(trials, max_ratio, per_task):
            pools[name].extend(dict(common, **item) for item in items)
    return pools
