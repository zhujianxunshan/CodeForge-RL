"""Compare solver/repairer combinations using one first trial per Codeforces problem."""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from compare import _percentile

FIELDS = [
    "tasks",
    "first",
    "eligible",
    "hidden_only",
    "public_timeouts",
    "hidden_timeouts",
    "repaired",
    "copies",
    "retry_timeouts",
]


def _solver(key):
    if not isinstance(key, str) or not re.fullmatch(
        r"[a-z][a-z0-9_-]{0,47}/[a-z][a-z0-9_-]{0,47}", key
    ):
        raise ValueError("Label each run solver/repairer using lowercase names")
    return key.split("/")[0]


def export(files, split):
    """Validate trial-level inputs before reducing them to anonymous contest totals."""
    from codeforge.io import read_jsonl, validate
    from codeforge.metrics import report
    from codeforge.pipeline import eligible
    from codeforge.protocol import first_fingerprint, read_protocol

    if not files or split not in ("dev", "test"):
        raise ValueError("Provide scored files on one evaluation split")
    reference = None
    frozen = {}
    adapters = {}
    cells = {}
    for key, file in files.items():
        solver = _solver(key)
        rows = validate(read_jsonl(file))
        meta = read_protocol(file)
        if reference is None:
            reference = rows, meta
        report(rows, reference[0], protocols=(meta, reference[1]), strict=True)
        for label, phase in zip(key.split("/"), ("first_decode", "retry_decode")):
            decode = meta.get(phase) or {}
            if "lora" in decode and adapters.setdefault(label, decode["lora"]) != decode["lora"]:
                raise ValueError(f"Different LoRA files assigned to the same label {label}")
        fingerprint = first_fingerprint(rows)
        if fingerprint != frozen.setdefault(solver, fingerprint):
            raise ValueError(f"First programs, feedback or judgments changed for {solver}")
        if meta.get("conditioned_on") not in (None, fingerprint) or meta["strategy"] != "repair":
            raise ValueError("Use feedback-conditioned repair on the recorded first attempts")
        groups = defaultdict(lambda: [0] * len(FIELDS))
        for row in rows:
            match = re.fullmatch(r"cf/([0-9]+)/[^/]+", row["id"])
            first, retry = row["first"], row.get("repair")
            if (
                not match
                or row["trial"] != 0
                or row["split"] != split
                or eligible(first) != (retry is not None)
                or row.get("retry_strategy", "repair") != "repair"
            ):
                raise ValueError("Use one Codeforces trial and retry every observable failure")
            values = groups[match.group(1)]
            values[0] += 1
            values[1] += first["status"] == "pass"
            values[2] += retry is not None
            values[3] += first["public_ok"] and first["status"] != "pass"
            values[4] += first["status"] == "timeout" and not first["public_ok"]
            values[5] += first["status"] == "timeout" and first["public_ok"]
            if retry:
                values[6] += retry["status"] == "pass"
                values[7] += retry["code"].strip() == first["code"].strip()
                values[8] += retry["status"] == "timeout"
        cells[key] = groups
    # Sort the complete blocks together. Sorting each column would break the pairing.
    keys = sorted(cells)
    blocks = sorted([[cells[k][contest] for k in keys] for contest in cells[keys[0]]])
    return dict(version=1, split=split, fields=FIELDS, cells=keys, contests=blocks)


def totals(data):
    """Validate anonymous numeric records. No codeforge installation needed for replay."""
    if (
        not isinstance(data, dict)
        or set(data) != {"version", "split", "fields", "cells", "contests"}
        or type(data["version"]) is not int
        or data["version"] != 1
        or data["split"] not in ("dev", "test")
        or data["fields"] != FIELDS
        or not isinstance(data["cells"], list)
        or not data["cells"]
        or not isinstance(data["contests"], list)
        or not data["contests"]
    ):
        raise ValueError("Invalid matrix format")
    keys = data["cells"]
    solvers = [_solver(k) for k in keys]
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated solver/repairer combination")
    for block in data["contests"]:
        if not isinstance(block, list) or len(block) != len(keys):
            raise ValueError("Every contest must include all policies")
        shared = {}
        for solver, row in zip(solvers, block):
            if (
                not isinstance(row, list)
                or len(row) != len(FIELDS)
                or any(type(v) is not int or v < 0 for v in row)
            ):
                raise ValueError("Expected nonnegative integer counts")
            n, first, eligible, hidden, public_to, hidden_to, fixed, copies, retry_to = row
            if (
                n < 1
                or first + eligible + hidden > n
                or public_to > eligible
                or hidden_to > hidden
                or fixed + retry_to > eligible
                or copies > eligible
            ):
                raise ValueError("Impossible first or retry counts")
            if n != block[0][0] or row[:6] != shared.setdefault(solver, row[:6]):
                raise ValueError("Unpaired contest sizes or first trials")
    results = {}
    for i, key in enumerate(keys):
        counts = dict(zip(FIELDS, map(sum, zip(*(r[i] for r in data["contests"])))))
        counts["final"] = counts["first"] + counts["repaired"]
        counts["first_timeouts"] = counts["public_timeouts"] + counts["hidden_timeouts"]
        results[key] = counts
    return results


def contrast(data, candidate, reference, draws=10000, seed=17):
    """Paired percentage point changes. Retry deltas require the same frozen solver."""
    counts = totals(data)
    if candidate not in counts or reference not in counts or not 100 <= draws <= 10000:
        raise ValueError("Provide two matrix cells and 100 to 10000 paired draws")
    i, j = (data["cells"].index(k) for k in (candidate, reference))
    paired = _solver(candidate) == _solver(reference)
    blocks = []
    for block in data["contests"]:
        a, b = block[i], block[j]
        blocks.append((a[0], a[1] - b[1], a[6] - b[6], a[4] + a[5] - b[4] - b[5], a[2]))

    def delta(sample):
        n, first, retry, timeouts, available = map(sum, zip(*sample))
        out = dict(
            first=100 * first / n,
            final=100 * (first + retry) / n,
            first_timeouts=100 * timeouts / n,
        )
        if paired and available:
            out["repair"] = 100 * retry / available
        return out

    rng = random.Random(seed)
    samples = defaultdict(list)
    for _ in range(draws):
        for label, value in delta(rng.choices(blocks, k=len(blocks))).items():
            samples[label].append(value)
    intervals = {}
    for label, values in samples.items():
        units = sum(b[4] > 0 for b in blocks) if label == "repair" else len(blocks)
        if units >= 2:
            values.sort()
            intervals[label] = [_percentile(values, q) for q in (0.025, 0.975)]
    return dict(
        candidate=candidate,
        reference=reference,
        draws=draws,
        seed=seed,
        delta_pp=delta(blocks),
        ci95_pp=intervals,
        usable_draws={k: len(v) for k, v in samples.items()},
    )


def display(data):
    lines = [
        f"{data['split'].title()} · {len(data['contests'])} contests · one first attempt per task",
        "",
        "| Solver | Repairer | First | First timeouts | Repaired | Repeats | Retry timeouts | Final |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, c in totals(data).items():
        a, b = label.split("/")
        lines.append(
            f"| {a} | {b} | {c['first']}/{c['tasks']} | {c['first_timeouts']} | "
            f"{c['repaired']}/{c['eligible']} | {c['copies']} | {c['retry_timeouts']} | {c['final']}/{c['tasks']} |"
        )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--counts", type=Path, help="Previously exported anonymous contest totals")
    group.add_argument(
        "--run",
        action="append",
        metavar="SOLVER/REPAIRER=PATH",
        help="Repeat for each scored JSONL file, including its original metadata",
    )
    p.add_argument("--split", choices=("dev", "test"))
    p.add_argument("--out", type=Path)
    p.add_argument("--compare", nargs=2, metavar=("CANDIDATE", "REFERENCE"))
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    if args.counts:
        if args.split or args.out:
            p.error("Use --split and --out only with --run")
        data = json.loads(args.counts.read_text(encoding="utf-8"))
    else:
        if not args.split or not args.out:
            p.error("Export requires --split and --out")
        files = {}
        for entry in args.run:
            key, _, path = entry.partition("=")
            if not path or key in files:
                p.error("Provide one unique solver/repairer=path per run")
            files[key] = Path(path)
        data = export(files, args.split)
    info = totals(data)
    if args.compare:
        info = contrast(data, *args.compare)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            print(json.dumps(data, separators=(",", ":")), file=f)
    print(json.dumps(info, indent=2) if args.json or args.compare else display(data))


if __name__ == "__main__":
    main()
