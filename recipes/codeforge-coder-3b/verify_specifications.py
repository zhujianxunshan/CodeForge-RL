"""Check the fixed task catalog, strict paired outcomes and distinct-program rechecks."""

import hashlib
import json
import random
import re
from pathlib import Path

import verify_stability
from compare import _percentile

TOPICS = ("sequence", "parameter", "string", "grid")
GROUPS = {
    "base": ("base",),
    "released": ("released",),
    **{
        x: tuple(x + str(seed) for seed in (17, 29, 43))
        for x in ("rpo", "p3solver", "p7rnarrow", "p7rbroad", "p7rspread")
    },
}
NAMES = tuple(m for group in GROUPS.values() for m in group)
REVISION = "d8fac06a8c2ac069d834ccffefeebe543e39b523"
ORDERED = "0cbdde9db5a72af1ce05447507860a786a1a48e2ee7af7edd62e6c5f68b365ae"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def catalog(root):
    data = root / "results/specifications"
    meta = read(data / "catalog.json")
    code = root.parents[1] / "examples/paired_specs"
    expected_files = {
        "__init__.py",
        "__main__.py",
        "problems.py",
        "catalog.py",
        "solutions.py",
        "crosscheck.py",
    }
    if (
        meta["protocol"] != sha(data / "protocol.md")
        or meta["digest"] != ORDERED
        or meta["tasks"] != 64
        or meta["pairs"] != 32
        or meta["hidden"] != 16
        or meta["examples"] != 2
        or meta["disagree"] != 8
        or meta["classes"] != list(TOPICS)
        or meta["files"] != {name: sha(code / name) for name in expected_files}
    ):
        raise ValueError("The paired specification generator, protocol or catalog changed")
    return sha(data / "catalog.json")


def check_cell(code):
    # Two original statuses, two rechecked statuses, then a nonempty same-code flag.
    if not isinstance(code, str) or not re.fullmatch(r"[PTF]{4}[01]", code):
        raise ValueError("Expected two status pairs and a 0/1 source agreement flag")
    if any(code[i] == "F" and code[i + 2] != "F" for i in range(2)):
        raise ValueError("An unselected program cannot gain a pass or timeout")
    return code


def counts(cells):
    passed = [row[:2].count("P") for row in cells]
    return {
        "pairs": len(cells),
        "first": sum(passed),
        "both": passed.count(2),
        "one": passed.count(1),
        "neither": passed.count(0),
        "identical": sum(x[-1] == "1" for x in cells),
        "timeouts": sum(x[:2].count("T") for x in cells),
        "replay_first": sum(x[2:4].count("P") for x in cells),
        "replay_both": sum(x[2:4] == "PP" for x in cells),
        "confirmed_both": sum(x[:4] == "PPPP" for x in cells),
        "confirmed_first": sum(x[i] == x[i + 2] == "P" for x in cells for i in range(2)),
        "replay_timeouts": sum(x[2:4].count("T") for x in cells),
        "changed": sum(x[i] != x[i + 2] for x in cells for i in range(2)),
    }


def difference(source, a, b):
    """All three training seeds stay together with both versions of a rule."""
    left, right = GROUPS[a], GROUPS[b]
    if len(left) != 3 or len(right) != 3:
        raise ValueError("Use equal three-seed families")

    def bit(m, i):
        return int(source[m][i][:2] == "PP")

    contrasts = [sum(bit(x, i) - bit(y, i) for x, y in zip(left, right)) for i in range(32)]
    wins = sum(bit(x, i) > bit(y, i) for i in range(32) for x, y in zip(left, right))
    losses = sum(bit(x, i) < bit(y, i) for i in range(32) for x, y in zip(left, right))
    randomizer = random.Random(17)
    samples = sorted(
        sum(contrasts[randomizer.randrange(32)] for _ in range(32)) * 100 / 96 for _ in range(10000)
    )
    return {
        "gained": wins,
        "lost": losses,
        "delta_pp": sum(contrasts) * 100 / 96,
        "interval": [_percentile(samples, q) for q in (0.025, 0.975)],
    }


def summarize(obj):
    if set(obj) != set(NAMES):
        raise ValueError("Use the two controls and all 15 planned fitted checkpoints")
    cells = {}
    for name, rows in obj.items():
        if set(rows) != set(TOPICS) or any(
            not isinstance(values, list) or len(values) != 8 for values in rows.values()
        ):
            raise ValueError("Need exactly eight pairs for every topic and model")
        cells[name] = [check_cell(x) for topic in TOPICS for x in rows[topic]]
    panels = {}
    for name, models in {**{k: (k,) for k in NAMES}, **GROUPS}.items():
        panels[name] = {"all": counts([cell for model in models for cell in cells[model]])}
        for topic in TOPICS:
            panels[name][topic] = counts([x for model in models for x in obj[model][topic]])
    gaps = {
        a + "-" + b: difference(cells, a, b)
        for a, b in [("p7rbroad", "p7rnarrow"), ("p7rspread", "p7rbroad")]
    }
    return {"counts": panels, "contrasts": gaps}


def verify(root):
    folder = root / "results/specifications"
    obj = read(folder / "paired.json")
    if obj["revision"] != REVISION or obj["catalog"] != catalog(root):
        raise ValueError("Unexpected paired specification revision")
    results = summarize(obj["runs"])
    margins = {}
    for name in NAMES:
        n = results["counts"][name]["all"]
        key = "spec" + name + "-first"
        margins[key] = {
            "first": n["first"],
            "first_timeouts": n["timeouts"],
            "tasks": 64,
        }
        replay = obj["audit"]["sensitivity"][key]
        if (
            replay["first_replay"] != n["replay_first"]
            or replay["first_timeout_replay"] != n["replay_timeouts"]
            or replay["first_confirmed"] != n["confirmed_first"]
        ):
            raise ValueError("Rechecked statuses disagree with the pair records")
    results["audit"] = verify_stability.validate(obj["audit"], margins)
    return results


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(verify(Path(__file__).resolve().parent), indent=2))
