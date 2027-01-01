"""Recompute paired likelihood changes using only anonymous per-problem means."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

from compare import _percentile

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 29, 43)
ARMS = ("dpo", "rpo", "simpo", "public")
POLICIES = ("sft", *(a + str(s) for a in ARMS for s in SEEDS))
FIELDS = ("chosen", "rejected", "margin", "gain", "chosen_down", "gain_chosen_down")
VIEWS = ("problem", "repair", "additional")
MAIN = (
    "rpo_chosen_problem",
    "public_rejected_repair",
    "public_rejected_interaction",
    "public_chosen_interaction",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean(items):
    n = len(items)
    return [math.fsum(column) / n for column in zip(*items)]


def validate_row(row, size):
    if not isinstance(row, list) or len(row) != len(POLICIES):
        raise ValueError("Every problem needs one row per policy")
    for i, values in enumerate(row):
        if (
            not isinstance(values, list)
            or len(values) != len(FIELDS)
            or not all(type(x) in (int, float) and math.isfinite(x) for x in values)
        ):
            raise ValueError("Expected finite score records")
        a, b, margin, gain, decline, both = values
        if (
            a > 0
            or b > 0
            or not math.isclose(a - b, margin, abs_tol=1e-10, rel_tol=0)
            or any(x < 0 or x > 1 for x in values[3:])
            or any(abs(x * size - round(x * size)) > 1e-8 for x in values[3:])
            or not max(0, gain + decline - 1 - 1e-12) <= both <= min(gain, decline)
            or (i == 0 and any(values[3:]))
        ):
            raise ValueError("Inconsistent margin or sign counts")


def prepare(protocol, data):
    if (
        data["format"] != 1
        or tuple(data["policies"]) != POLICIES
        or tuple(data["fields"]) != FIELDS
        or set(data["samples"]) != {"training", "additional"}
        or hashlib.sha256(protocol).hexdigest() != data["plan"]
    ):
        raise ValueError("Wrong likelihood settings")
    outputs = {}
    for group, n, total in (("training", 440, 1696), ("additional", 31, 31)):
        records = data["samples"][group]
        views = VIEWS[:2] if group == "training" else VIEWS[2:]
        if len(records) != n or records != sorted(records):
            raise ValueError("Unexpected number or ordering of tasks")
        for entry in records:
            size = entry[0]
            if (
                len(entry) != 1 + len(views)
                or type(size) is not int
                or size < 1
                or (group == "additional" and size != 1)
            ):
                raise ValueError("Expected aligned problem and repair blocks")
            for key, items in zip(views, entry[1:]):
                validate_row(items, size)
                task = dict(zip(POLICIES, items))
                for name in ARMS:
                    task[name] = mean([task[name + str(s)] for s in SEEDS])
                outputs.setdefault(key, []).append(task)
        if sum(record[0] for record in records) != total:
            raise ValueError("Pair count changed")
    return outputs


def changes(task, system, measure):
    col = FIELDS.index(measure)
    return task[system][col] - task["dpo"][col]


def effects(problem, repair):
    def shift(field):
        return changes(repair, "public", field) - changes(problem, "public", field)

    return [
        changes(problem, "rpo", "chosen"),
        changes(repair, "public", "rejected"),
        shift("rejected"),
        shift("chosen"),
    ]


def bootstrap(columns, rows, draws=10000):
    """Keep the entire problem together, including seeds, answer sides and prompts."""
    if len(rows) < 2 or any(len(row) != len(columns) for row in rows):
        raise ValueError("Expected paired contrasts on two or more problems")
    rng = random.Random(17)
    point = mean(rows)
    sampled = [[] for _ in columns]
    for _ in range(draws):
        trial = mean(rng.choices(rows, k=len(rows)))
        for values, x in zip(sampled, trial):
            values.append(x)
    results = {}
    for name, x, values in zip(columns, point, sampled):
        values.sort()
        results[name] = {
            "change": x,
            "interval": [_percentile(values, p) for p in (0.025, 0.975)],
        }
    return results


def summarize(protocol, data):
    views = prepare(protocol, data)
    details = {}
    for key, records in views.items():
        info = {}
        for name in (*POLICIES, *ARMS):
            scores = dict(zip(FIELDS, mean([row[name] for row in records])))
            baseline = info.get("sft", scores)
            info[name] = {
                **scores,
                **{k + "_change": scores[k] - baseline[k] for k in FIELDS[:3]},
            }
        details[key] = info
    paired = [effects(a, b) for a, b in zip(views["problem"], views["repair"])]
    additional = [[changes(row, "rpo", "chosen")] for row in views["additional"]]
    return {
        "unit": "problem",
        "draws": 10000,
        "seed": 17,
        "means": details,
        "effects": {
            **bootstrap(MAIN, paired),
            **bootstrap(["rpo_chosen_additional"], additional),
        },
    }


def verify(root):
    folder = root / "results/likelihood"
    data = read(folder / "task-means.json")
    fits = read(folder / "fit-records.json")
    audit = fits["audit"]
    settings = fits["settings"]
    index = read(root / "protocols/study-snapshots.json")["runs"]
    parent = index["dpo17"]["parent"]
    if (
        settings["inputs"] != audit["inputs"]
        or settings["tokens"] != audit["tokens"]
        or settings["profile"] != "coder-3b"
        or settings["split"] != "train"
        or settings["dtype"] != "torch.bfloat16"
        or settings["micro_batch_tokens"] != 2560
        or settings["device"] != "cuda"
        or audit["revision"] not in (folder / "protocol.md").read_text(encoding="utf-8")
        or data["plan"] != audit["plan"]
        or [audit[k] for k in ("selected", "training_tasks", "additional", "rows", "tasks")]
        != [1696, 440, 31, 3423, 471]
        or set(fits["measurements"]) != set(POLICIES)
    ):
        raise ValueError("Scoring setup and training sources differ")
    for key, measure in fits["measurements"].items():
        digest = parent if key == "sft" else index[key]["weights"]
        if measure["weights"] != digest or (key != "sft" and index[key]["parent"] != parent):
            raise ValueError("Inconsistent adapter or parent")
    return summarize((folder / "protocol.md").read_bytes(), data)


def display(report):
    lines = ["Mean log probability changes per answer token relative to the SFT parent"]
    for context in VIEWS:
        lines.append(f"{context:12}      chosen   rejected    margin    up/down")
        for arm in ARMS:
            s = report["means"][context][arm]
            lines.append(
                f"  {arm:14} {s['chosen_change']:+.5f}   {s['rejected_change']:+.5f}"
                f"  {s['margin_change']:+.5f}   {100 * s['gain_chosen_down']:6.2f}%"
            )
    lines.append("Contrasts against problem-only DPO, 95% paired task intervals")
    for name, row in report["effects"].items():
        a, b = row["interval"]
        lines.append(f"  {name:31} {row['change']:+.5f} [{a:+.5f}, {b:+.5f}]")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = verify(ROOT)
    print(json.dumps(result, indent=2) if args.json else display(result))
