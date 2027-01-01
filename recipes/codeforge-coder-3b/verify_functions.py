"""Recount complete-function outcomes. The anonymous rows retain task pairing across all 32 runs."""

import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

from compare import _percentile
from verify_stability import read, require

ROOT = Path(__file__).resolve().parent
DATA = "02e3403b3d8518a3cb30e14ac92d4bdae801a6e60d79d986e849551983889c7b"
RELEASED = "df4d3a042bea1f3fce10a0f3f1cab2bba6ff6a9d1a6ed35d8b23e0876ae0eb77"
PARENT = "f7f4e6e3d261ee68ca4aa483127f5febe2933779a1b8e735851abfd924296be2"
SEEDS = (17, 29, 43)
ARMS = ("single", "mean", "joint")
ANCHORS = ("q3", "q7", "released", "parent")
FAMILIES = ("official", "coder")
METHODS = ("base", "sft", "dpo", "rpo", "edits")
FITS = tuple(
    prefix + arm + str(seed) for seed in SEEDS for prefix in ("p10r", "p10d") for arm in ARMS
)
MODERN = tuple(family + method for family in FAMILIES for method in METHODS)
ORDER = ANCHORS + FITS + MODERN
CODES = dict(
    P="pass", T="timeout", R="runtime_error", O="output_limit", W="wrong_answer", I="invalid"
)
GROUPS = {
    **{name: (name,) for name in ORDER},
    **{
        prefix + arm: tuple(prefix + arm + str(s) for s in SEEDS)
        for prefix in ("p10r", "p10d")
        for arm in ARMS
    },
}
PAIRS = (
    [
        (p + a, p + b)
        for p in ("p10r", "p10d")
        for a, b in (("joint", "mean"), ("joint", "single"), ("mean", "single"))
    ]
    + [("p10r" + arm, "p10d" + arm) for arm in ARMS]
    + [(family + method, family + "sft") for family in FAMILIES for method in METHODS[2:]]
)
CONTROL = {
    "0": {"pass": 164},
    "1": {"wrong_answer": 4},
    "2": {"wrong_answer": 4},
    "3": {"invalid": 4},
}


def check_inputs(root, data):
    digest = hashlib.sha256(
        json.dumps(data, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    require(digest == DATA, "Changed catalog, code, prompt, model or overlap identity")
    path = root / "results/functions/protocol.md"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == data["protocol"], "Changed protocol")
    require(
        (path.parent / "prior-exposure.md").is_file(), "Prior benchmark reuse must be documented"
    )


def checkpoints(root):
    weights = {"q3": None, "q7": None, "released": RELEASED, "parent": PARENT}
    for kind, prefix in (("rpo", "p10r"), ("dpo", "p10d")):
        runs = read(root / "results/contrast" / kind / "training-counts.json")
        require(
            set(runs) == {name for name in FITS if name.startswith(prefix)},
            "Incomplete preference arms",
        )
        for k, v in runs.items():
            require(v["parent"] == PARENT, "Mismatched initial weights")
            weights[k] = v["weights"]
    newer = read(root / "results/modern/training-counts.json")
    for family in FAMILIES:
        weights[family + "base"] = None
        for method in METHODS[1:]:
            weights[family + method] = newer[family + "_" + method]["weights"]
    require(len(set(weights.values()) - {None}) == 28, "Repeated adapter in function study")
    return weights


def check_runs(records, weights):
    require(set(records) == set(ORDER) == set(weights), "Wrong inference arms")
    for m, rec in records.items():
        family = next(
            (item for item in FAMILIES if m.startswith(item)), "q7" if m == "q7" else "q3"
        )
        modern = family in FAMILIES
        require(
            rec["family"] == family
            and rec["profile"] == ("qwen35-direct" if modern else "fenced")
            and rec["transformers"] == ("5.5.4" if modern else "4.57.6"),
            "Unexpected inference profile",
        )
        lora = rec["lora"]
        if weights[m] is None:
            require(lora is None, "Unexpected adapter")
        else:
            require(
                isinstance(lora, dict)
                and set(lora) == {"config", "weights"}
                and lora["weights"] == weights[m]
                and all(
                    isinstance(item, str) and re.fullmatch("[0-9a-f]{64}", item)
                    for item in lora.values()
                ),
                "Unexpected weights",
            )
        require(
            type(rec["peak_bytes"]) is int
            and 0 < rec["peak_bytes"] < 41 * 1024**3
            and type(rec["elapsed_seconds"]) in (int, float)
            and math.isfinite(rec["elapsed_seconds"])
            and 0 < rec["elapsed_seconds"] < 7200
            and type(rec["reused_batches"]) is int
            and 0 <= rec["reused_batches"] <= 6
            and type(rec["invalid"]) is int
            and 0 <= rec["invalid"] <= 164,
            "Invalid measurement",
        )


def unpack(order, rows):
    require(tuple(order) == ORDER, "Model columns differ from the study plan")
    require(isinstance(rows, list) and len(rows) == 164, "Expected all 164 problems")
    require(
        all(isinstance(r, str) and re.fullmatch(r"(?:[PT][PTIROW]|[IROW]-){32}", r) for r in rows),
        "Every pass and timeout must have a repeat verdict",
    )
    require(rows == sorted(rows), "Sort complete rows before bootstrapping")
    return {m: [row[i * 2 : i * 2 + 2] for row in rows] for i, m in enumerate(order)}


def summarize(cells):
    before = Counter(x[0] for x in cells)
    after = Counter(x[1] for x in cells)
    return {
        "attempts": len(cells),
        **{k: before[c] for c, k in CODES.items()},
        "confirmed": cells.count("PP"),
        "replay_pass": after["P"],
        "lost_in_repeat": before["P"] - cells.count("PP"),
        "timeout_to_pass": cells.count("TP"),
        "changed": sum(x[1] != "-" and x[0] != x[1] for x in cells),
    }


def paired(source, a, b, *, draws=10000):
    left, right = GROUPS[a], GROUPS[b]
    require(len(left) == len(right), "Unequal training seeds")
    deltas = []
    gained = lost = 0
    for i in range(164):
        trial = [
            int(source[u][i][0] == "P") - int(source[v][i][0] == "P") for u, v in zip(left, right)
        ]
        gained += trial.count(1)
        lost += trial.count(-1)
        deltas.append(sum(trial))
    n = 164 * len(left)
    rng = random.Random(17)
    samples = sorted(
        100 * sum(deltas[rng.randrange(164)] for _ in range(164)) / n for _ in range(draws)
    )
    return {
        "delta_pp": 100 * sum(deltas) / n,
        "interval": [_percentile(samples, q) for q in (0.025, 0.975)],
        "gained": gained,
        "lost": lost,
        "ties": n - gained - lost,
        "tasks_up": sum(x > 0 for x in deltas),
        "tasks_down": sum(x < 0 for x in deltas),
        "tasks_tied": deltas.count(0),
    }


def rechecks(audit, source):
    require(
        set(audit["groups"]) == {"pass", "timeout"}
        and type(audit["overlap"]) is int
        and audit["overlap"] >= 0,
        "Malformed repeat summary",
    )
    unique = 0
    for symbol in ("P", "T"):
        entry = audit["groups"][CODES[symbol]]
        distinct = entry["unique"]
        repeat = entry["repeat"]
        require(
            type(distinct) is int
            and distinct >= 0
            and set(repeat) <= set(CODES.values())
            and all(type(v) is int and v >= 0 for v in repeat.values())
            and sum(repeat.values()) == distinct,
            "Malformed distinct-program outcomes",
        )
        unique += distinct
        same = 0
        # A program seen as both pass and timeout belongs to the pass group.
        # A single distinct program cannot be shared between different tasks.
        lower = Counter()
        upper = Counter()
        for i in range(164):
            results = [CODES[seq[i][1]] for seq in source.values() if seq[i][0] == symbol]
            lower.update(set(results))
            upper.update(results)
            same += len(results)
        moved = audit["overlap"] if symbol == "T" else 0
        require(
            distinct + moved <= same
            and sum(max(0, n - repeat.get(k, 0)) for k, n in lower.items()) <= moved
            and all(n <= upper[k] for k, n in repeat.items()),
            "Rechecks conflict with the response matrix",
        )
    require(
        type(audit["unique"]) is int and unique == audit["unique"], "Incorrect repeat denominator"
    )
    return audit


def verify(root=ROOT):
    payload = read(root / "results/functions/transfer.json")
    check_inputs(root, payload["data"])
    require(payload["controls"] == CONTROL, "Expected reference solutions and negative controls")
    check_runs(payload["runs"], checkpoints(root))
    source = unpack(payload["order"], payload["rows"])
    counts = {k: summarize([x for m in group for x in source[m]]) for k, group in GROUPS.items()}
    require(
        all(counts[m]["invalid"] == rec["invalid"] for m, rec in payload["runs"].items()),
        "Invalid completions changed",
    )
    audit = rechecks(payload["recheck"], source)
    return {
        "counts": counts,
        "recheck": audit,
        "contrasts": {a + "-" + b: paired(source, a, b) for a, b in PAIRS},
        "attempts": sum(counts[m]["attempts"] for m in ORDER),
    }


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(verify(), indent=2, sort_keys=True))
