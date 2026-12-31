"""Derive training data from judged Python trajectories without executing code."""

import ast
import math
import tokenize
from collections import Counter, defaultdict
from hashlib import sha256
from io import StringIO
from itertools import islice, zip_longest

from .io import dump, validate
from .pairs import DPO_CONTEXTS, RETRY_CONTEXTS, contextual_pairs, witnessed_pair

SFT_SOURCES = ("mixed", "first", "repair")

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


def _select(trials, max_ratio, limit, sft_source):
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
    if sft_source == "first":
        supervision = firsts
    elif sft_source == "repair":
        supervision = repairs.values()
    else:
        supervision = (
            item
            for pair in zip_longest(firsts, repairs.values())
            for item in pair
            if item is not None
        )
    yield "sft", islice(supervision, limit)
    yield "dpo", _pairs(positives, negatives, max_ratio, limit)
    yield "grpo", islice(states.values(), limit)
    if not (positives or repairs):
        counts = Counter(row["first"]["status"] for row in trials)
        yield "review", [{"reason": "no_verified_solution", "first_statuses": dict(counts)}]


def _with_retries(pairs, grouped, context, max_ratio):
    """Only expose public feedback from the exact matched initial attempt."""
    by_trial = {}
    signatures = {}
    outcomes = defaultdict(set)
    for task, trials in grouped.items():
        for row in trials:
            key = task, row["trial"]
            by_trial[key] = row
            for turn in ("first", "repair"):
                record = row.get(turn)
                if not record:
                    continue
                sig = _signature(record["code"])
                signatures[key, turn] = sig
                if sig:
                    outcomes[task, sig[0]].add((record["status"], record["public_ok"]))
    for pair in pairs:
        task = pair["id"]
        key = task, pair["rejected_trial"]
        candidate = witnessed_pair(pair, by_trial[key], context)
        if candidate["kind"] == "first":
            yield pair
            continue
        old = signatures[key, "first"]
        changed = signatures[key, "repair"]
        chosen = signatures[(task, pair["trial"]), "first"]
        if (
            not changed
            or changed[0] in (old[0], chosen[0])
            or any(len(outcomes[task, sig[0]]) != 1 for sig in (chosen, old, changed))
            or max(chosen[1], changed[1]) / min(chosen[1], changed[1]) > max_ratio
        ):
            yield pair
            continue
        if context == "observed":
            candidate.update(rejected_tokens=changed[1], rejected_turn="repair")
        yield candidate


def build(rows, max_ratio=1.4, per_task=6, *, sft_source="mixed", dpo_context="first"):
    """Build four deterministic pools from validated trajectories, capped per task."""
    if type(max_ratio) not in (int, float) or not math.isfinite(max_ratio) or max_ratio < 1:
        raise ValueError("max_ratio must be finite and at least 1")
    if type(per_task) is not int or per_task < 1:
        raise ValueError("per_task must be a positive integer")
    if sft_source not in SFT_SOURCES:
        raise ValueError("sft_source must be mixed, first or repair")

    if dpo_context not in DPO_CONTEXTS:
        raise ValueError("dpo_context must be one of " + ", ".join(DPO_CONTEXTS))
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
        for name, items in _select(trials, max_ratio, per_task, sft_source):
            pools[name].extend(dict(common, **item) for item in items)
    if pools["dpo"] and dpo_context in RETRY_CONTEXTS:
        pools["dpo"] = list(_with_retries(pools["dpo"], grouped, dpo_context, max_ratio))
    elif pools["dpo"] and dpo_context != "first":
        train = [row for rows in grouped.values() for row in rows]
        pools["dpo"] = contextual_pairs(pools["dpo"], train, dpo_context)
    return pools


def _audit(rows, pools, settings):
    """Count labels, prompt types and coverage. Keep IDs, programs and feedback private."""
    train = [r for r in rows if r["split"] == "train"]
    hidden = {
        (r["id"], r["trial"])
        for r in train
        if r["first"]["public_ok"] and r["first"]["status"] != "pass"
    }
    hidden_retries = {
        (r["id"], r["trial"])
        for r in train
        if r.get("repair") and r["repair"]["public_ok"] and r["repair"]["status"] != "pass"
    }
    repairs = [
        r["repair"]
        for r in train
        if r.get("repair") and r.get("retry_strategy", "repair") == "repair"
    ]
    first = [s for s in pools["sft"] if s["kind"] == "first"]
    fixed = [s for s in pools["sft"] if s["kind"] == "repair"]
    first_tasks = {s["id"] for s in first}
    fixed_tasks = {s["id"] for s in fixed}
    return {
        "settings": settings,
        "input": {
            "train_tasks": len({r["id"] for r in train}),
            "train_trials": len(train),
            "excluded_trials": len(rows) - len(train),
            "missing_case_hashes": sum(not r.get("cases_sha256") for r in train),
            "first_passes": sum(r["first"]["status"] == "pass" for r in train),
            "hidden_only_failures": len(hidden),
            "feedback_repairs": len(repairs),
            "passing_repairs": sum(r["status"] == "pass" for r in repairs),
        },
        "rows": {k: len(v) for k, v in pools.items()},
        "tasks": {k: len({r["id"] for r in v}) for k, v in pools.items()},
        "sft": {
            "first": len(first),
            "repair": len(fixed),
            "first_tasks": len(first_tasks),
            "repair_tasks": len(fixed_tasks),
            "both_tasks": len(first_tasks & fixed_tasks),
        },
        "dpo": {k: sum(row["kind"] == k for row in pools["dpo"]) for k in ("first", "repair")},
        "hidden_only_negatives": sum(
            (r["id"], r["rejected_trial"])
            in (hidden_retries if r.get("rejected_turn") == "repair" else hidden)
            for r in pools["dpo"]
        ),
    }


def describe_pools(audit):
    """Human-readable composition of the selected supervision, before training."""
    mix = audit["sft"]

    def count(n, noun):
        return f"{n:,} {noun}" if n == 1 else f"{n:,} {noun}s"

    lines = [
        f"SFT examples include {count(mix['first'], 'first answer')} and "
        f"{count(mix['repair'], 'repair')}. "
        f"{mix['both_tasks']:,} of {count(audit['tasks']['sft'], 'task')} contributed both."
    ]
    if audit["rows"]["sft"] and not mix["first"]:
        lines.append(
            "This pool teaches repairs only. Check first answers on dev before choosing a checkpoint."
        )
    if audit["input"]["missing_case_hashes"]:
        lines.append(
            f"Missing test fingerprints on {count(audit['input']['missing_case_hashes'], 'training trial')}."
        )
    return lines


def write_pools(
    rows, folder, *, max_ratio=1.4, per_task=6, sft_source="mixed", dpo_context="first", create=True
):
    """Write the same checked pools and anonymous audit for the CLI and experiments."""
    rows = list(rows)
    settings = dict(
        max_ratio=max_ratio, per_task=per_task, sft_source=sft_source, dpo_context=dpo_context
    )
    pools = build(rows, **settings)
    audit = _audit(rows, pools, settings)
    if not audit["input"]["train_trials"]:
        raise ValueError("No training tasks found. Check the input splits")
    if create:
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, items in pools.items():
        dump(folder / (name + ".jsonl"), items, lines=True)
    dump(folder / "counts.json", audit["rows"])
    dump(folder / "audit.json", audit)
    return audit["rows"]
