"""Compare paired training seeds, resampling entire tasks or user-defined groups."""

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .config import _unique
from .io import dump, read_jsonl, validate
from .metrics import _interval, report
from .protocol import check_fixed_adapters, first_fingerprint, read_protocol

OWN = ("first", "final", "first_timeouts")
FIXED = ("fixed", "fixed_copies", "fixed_timeouts")
SIDES = ("baseline", "current")


def arguments(parser):
    for flag, purpose in (("pair", "Own trajectories"), ("fixed", "Frozen-error replays")):
        parser.add_argument(
            "--" + flag,
            required=flag == "pair",
            action="append",
            nargs=3,
            metavar=("SEED", "BASELINE", "CURRENT"),
            help=f"{purpose}. Repeat once per training seed",
        )
    parser.add_argument("--groups", type=Path, help="JSON object mapping every task ID to a group")
    parser.add_argument("--bootstrap", type=int, default=2000, help="Paired draws, 100 to 10000")
    parser.add_argument(
        "--seed", type=int, default=17, help="Random seed for paired bootstrap draws"
    )
    parser.add_argument("--out", type=Path, required=True, help="New report directory")


def _files(triples):
    pairs = {}
    for label, left, right in triples or ():
        if not re.fullmatch(r"0|[1-9][0-9]{0,18}", label) or int(label) >= 2**63:
            raise ValueError("Use a nonnegative integer training seed below 2^63")
        if int(label) in pairs:
            raise ValueError("Duplicate training seed")
        pairs[int(label)] = (left, right)
    return pairs


def _group_map(rows, path):
    ids = {r["id"] for r in rows}
    if path is None:
        return {i: i for i in ids}
    groups = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if (
        not isinstance(groups, dict)
        or set(groups) != ids
        or not all(isinstance(g, str) and g.strip() for g in groups.values())
    ):
        raise ValueError("Map exactly the evaluated task IDs to nonempty string groups")
    return groups


def _trials(rows, meta):
    trials = defaultdict(set)
    for r in rows:
        trials[r["id"]].add(r["trial"])
    n = len(next(iter(trials.values())))
    if any(len(t) != n or min(t) != 0 or max(t) != n - 1 for t in trials.values()):
        raise ValueError("Use equal numbers of consecutive trials starting at zero for every task")
    if meta["first_decode"].get("batch", {}).get("trials", n) != n:
        raise ValueError("Incomplete trial schedule for the recorded batch")
    return n


def _read(path, reference):
    rows = validate(read_jsonl(path))
    meta = read_protocol(path)
    if {r["split"] for r in rows} not in ({"dev"}, {"test"}):
        raise ValueError("Use one dev or test split per comparison")
    if meta.get("strategy") not in ("repair", "none"):
        raise ValueError("Provide judged first-only or repair files with collection metadata")
    if meta["strategy"] == "none" and (meta["retry_decode"] or meta["retry_judge"]):
        raise ValueError("First-only runs must not contain retry settings")
    phases = ["first", "retry"] if meta["strategy"] == "repair" else ["first"]
    for stage in phases:
        if "lora" not in (meta[stage + "_decode"] or {}) or not meta[stage + "_judge"]:
            raise ValueError("Each stage needs adapter identity, decoding and judge settings")
    if meta["conditioned_on"] not in (None, first_fingerprint(rows)):
        raise ValueError("Mismatched feedback or first judgments")
    before, prior = reference or (rows, meta)
    report(rows, before, strict=True, protocols=(meta, prior))
    # Strict evaluation compares the retry budget only if a retry occurred.
    if meta["strategy"] == "repair":
        for key in ("retry_judge", "retry_decode"):
            a, b = meta[key], prior[key]
            if {k: v for k, v in a.items() if k != "lora"} != {
                k: v for k, v in b.items() if k != "lora"
            }:
                raise ValueError("Retry settings must match even when no retry was needed")
    return rows, meta


def _values(rows, fixed):
    answers = {}
    for row in rows:
        first, retry = row["first"], row.get("repair")
        solved = first["status"] == "pass"
        extra = retry is not None and retry["status"] == "pass"
        key = row["id"], row["trial"]
        if fixed:
            if retry is not None:
                answers[key] = (
                    extra,
                    first["code"].strip() == retry["code"].strip(),
                    retry["status"] == "timeout",
                )
        else:
            answers[key] = (solved, solved or extra, first["status"] == "timeout")
    return answers


def _accumulate(blocks, groups, left, right, fixed):
    if left.keys() != right.keys():
        raise ValueError("Retry masks differ on the same frozen errors")
    keys = FIXED if fixed else OWN
    denominator = "failures" if fixed else "attempts"
    counts = Counter()
    for key, a in left.items():
        b = right[key]
        block = blocks[groups[key[0]]]
        block[denominator] += 1
        counts[denominator] += 1
        for field, old, new in zip(keys, a, b):
            block[field] += new - old
            counts["baseline", field] += old
            counts["current", field] += new
            counts["gained", field] += new and not old
            counts["lost", field] += old and not new
    return counts


def _resample(blocks, keys, draws, seed):
    data = [
        (b["attempts"], b["failures"], *(b[k] for k in keys)) for _, b in sorted(blocks.items())
    ]
    rng = random.Random(seed)
    series = {k: [] for k in keys}
    for _ in range(draws):
        n, errors, *changes = map(sum, zip(*rng.choices(data, k=len(data))))
        for k, change in zip(keys, changes):
            den = errors if k in FIXED else n
            if den:
                series[k].append(100 * change / den)
    eligible = sum(b[1] > 0 for b in data)
    intervals = {
        k: _interval(values)
        for k, values in series.items()
        if (eligible if k in FIXED else len(data)) >= 2 and len(values) >= 2
    }
    return {
        "draws": draws,
        "seed": seed,
        "groups": len(data),
        "groups_with_fixed_errors": eligible,
        "usable_draws": {k: len(v) for k, v in series.items()},
        "ci95_pp": intervals,
    }


def _totals(counts, keys):
    out = {label: {k: counts[label, k] for k in keys} for label in (*SIDES, "gained", "lost")}
    out["attempts"] = counts["attempts"]
    out["fixed_errors"] = counts["failures"]
    out["delta_pp"] = {}
    for k in keys:
        den = counts["failures"] if k in FIXED else counts["attempts"]
        if den:
            out["delta_pp"][k] = 100 * (out["current"][k] - out["baseline"][k]) / den
    return out


def compare(args):
    pairs = _files(args.pair)
    fixed = _files(args.fixed)
    if not pairs or (fixed and fixed.keys() != pairs.keys()):
        raise ValueError("Supply own trajectories and match all fixed replays by training seed")
    if not 100 <= args.bootstrap <= 10000:
        raise ValueError("--bootstrap must be between 100 and 10000")
    blocks = defaultdict(Counter)
    keys = OWN + FIXED if fixed else OWN
    reference = frozen = None
    runs, identities = [], set()
    policies = {side: set() for side in SIDES}
    total = Counter()
    for seed in sorted(pairs):
        own, replays, identity = [], [], []
        for i, side in enumerate(SIDES):
            rows, meta = _read(pairs[seed][i], reference)
            if reference is None:
                reference = rows, meta
                groups = _group_map(rows, args.groups)
                trials = _trials(rows, meta)
            own.append(_values(rows, False))
            weights = tuple(
                (meta[phase]["lora"] or {}).get("weights")
                for phase in ("first_decode", "retry_decode")
                if meta[phase] is not None
            )
            policies[side].add(weights)
            identity.append(weights)
            if fixed:
                if meta["strategy"] != "repair":
                    raise ValueError("Fixed replays require repair runs")
                retries, info = _read(fixed[seed][i], reference)
                if frozen is None:
                    frozen = first_fingerprint(retries), info
                if frozen[0] != first_fingerprint(retries):
                    raise ValueError(
                        "Use the same frozen programs, verdicts and feedback for all seeds"
                    )
                check_fixed_adapters(frozen[1], meta, info)
                replays.append(_values(retries, True))
        if tuple(identity) in identities:
            raise ValueError("Repeated policy pair under different training seeds")
        identities.add(tuple(identity))
        counts = _accumulate(blocks, groups, *own, fixed=False)
        if fixed:
            counts.update(_accumulate(blocks, groups, *replays, fixed=True))
            if not counts["failures"]:
                raise ValueError("No eligible failures for fixed repair")
        total.update(counts)
        runs.append({"training_seed": seed, **_totals(counts, keys)})
    return {
        "version": 1,
        "split": reference[0][0]["split"],
        "strategy": reference[1]["strategy"],
        "tasks": len(groups),
        "trials_per_task": trials,
        "distinct_policies": {side: len(v) for side, v in policies.items()},
        "runs": runs,
        "pooled": _totals(total, keys),
        "bootstrap": {
            "unit": "group" if args.groups else "task",
            **_resample(blocks, keys, args.bootstrap, args.seed),
        },
    }


def markdown(data):
    boot, counts = data["bootstrap"], data["pooled"]

    def label(n, unit):
        return f"{n} {unit}" + ("" if n == 1 else "s")

    lines = [
        "# Paired model comparison",
        "",
        f"**{data['split']}** · {label(data['tasks'], 'task')} · "
        f"{label(data['trials_per_task'], 'trial')} per task · "
        f"{label(len(data['runs']), 'seed pair')} · {label(boot['groups'], boot['unit'])}",
        "",
        "Counts include every seed and trial. Gains and losses count events that appeared "
        "and disappeared on the same trial. An increase in timeouts or copies can be harmful.",
        "",
        "| Event | Baseline | Current | Gained | Lost | Change (pp) | Paired 95% interval (pp) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, change in counts["delta_pp"].items():
        den = counts["fixed_errors"] if k in FIXED else counts["attempts"]
        ci = boot["ci95_pp"].get(k)
        bounds = f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "—"
        lines.append(
            f"| {k} | {counts['baseline'][k]}/{den} | {counts['current'][k]}/{den} "
            f"| {counts['gained'][k]} | {counts['lost'][k]} | {change:+.2f} | {bounds} |"
        )
    lines.extend(
        [
            "",
            f"Resampled whole {boot['unit']}s {boot['draws']:,} times. The intervals measure variation "
            "across these units with all training seeds held together. At least two contributing "
            "units are required. Reused controls do not add independent evidence.",
            "",
            "## Change by training seed (percentage points)",
            "",
            "| Seed | " + " | ".join(counts["delta_pp"]) + " |",
            "| ---: |" + " ---: |" * len(counts["delta_pp"]),
        ]
    )
    for row in data["runs"]:
        lines.append(
            f"| {row['training_seed']} | "
            + " | ".join(f"{v:+.2f}" for v in row["delta_pp"].values())
            + " |"
        )
    return "\n".join(lines) + "\n"


def run(args):
    result = compare(args)
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    dump(args.out / "report.json", result)
    (args.out / "report.md").write_text(markdown(result), encoding="utf-8")
    return {"report": str(args.out / "report.md")}
