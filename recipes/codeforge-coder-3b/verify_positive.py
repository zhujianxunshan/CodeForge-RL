"""Recompute the development-only DPO-Positive study from anonymous records."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from likelihood_summary import bootstrap, mean
from verify_targets import history, read

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 29, 43)
ARMS = ("dpo", "rpo", "dpop")
POLICIES = tuple(a + str(s) for s in SEEDS for a in ARMS)
EFFECTS = (("dpop", "dpo"), ("rpo", "dpo"), ("dpop", "rpo"))
FIELDS = ("decline_pp", "gain_decline_pp", "chosen_nats", "rejected_nats")
REVISION = "ae5ececcffef1def4cd7431bbc5417bdc54f36f4"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summary(rows, draws=10000):
    """Convert per-problem sign counts to rates before averaging training seeds."""
    results = {n: [] for n in (*POLICIES, *ARMS)}
    count = 0
    for size, scores in rows:
        require(
            type(size) is int and size > 0 and len(scores) == len(POLICIES),
            "Unmatched training task",
        )
        count += size
        for label, (down, both, chosen, rejected) in zip(POLICIES, scores):
            require(
                type(down) is type(both) is int and 0 <= both <= down <= size,
                "Impossible training-pair counts",
            )
            require(
                all(type(x) in (float, int) and math.isfinite(x) for x in (chosen, rejected)),
                "Non-finite score change",
            )
            results[label].append((100 * down / size, 100 * both / size, chosen, rejected))
        for name in ARMS:
            results[name].append(mean([results[name + str(seed)][-1] for seed in SEEDS]))
    labels = [f"{a}-{b}/{k}" for a, b in EFFECTS for k in FIELDS]
    changes = [
        [x - y for a, b in EFFECTS for x, y in zip(results[a][i], results[b][i])]
        for i in range(len(rows))
    ]
    return {
        "pairs": count,
        "tasks": len(rows),
        "estimates": {k: dict(zip(FIELDS, mean(v))) for k, v in results.items()},
        "contrasts": bootstrap(labels, changes, draws),
    }


def training(root):
    folder = root / "results/positive"
    plan = (folder / "protocol.md").read_bytes()
    audit = read(folder / "inputs.json")
    reference = read(root / "protocols/study-snapshots.json")["runs"]
    old = reference["p3solver17"]
    require(
        audit["plan"] == hashlib.sha256(plan).hexdigest() and audit["revision"] == REVISION,
        "Unexpected plan",
    )
    require(
        all(v.encode() in plan for v in (REVISION, old["input_sha256"], old["parent"])),
        "Unexpected training inputs",
    )
    require(old["parent"] == reference["p3sft17"]["weights"] == audit["parent"], "Incorrect parent")
    require(audit["tasks"] == 458 and audit["rows"] == 1840, "Incorrect pair pool")
    meta = audit["training"]
    require(
        meta["normalized_rows_sha256"] == audit["inputs"]
        and meta["pair_tokens_sha256"] == audit["tokens"],
        "Inconsistent input digests",
    )
    require(
        meta["kinds"] == {"first": 1840} and meta["tasks"] == 458 and meta["rows"] == 1840,
        "Wrong prompts",
    )
    require(
        all(
            meta["preference_tokens"][name] == audit["tokens_per_answer"][name] > 0
            for name in ("target", "rejected")
        ),
        "Unequal token counts",
    )
    histories = read(folder / "history.json")
    records = read(folder / "training-counts.json")
    require(set(histories) == set(records) == {"p6" + m for m in POLICIES}, "Incomplete grid")
    total_seconds = 0
    batches = {}
    for label in POLICIES:
        name = "p6" + label
        row = records[name]
        seed = int(label[-2:])
        objective = label[:-2]
        expected = {
            "beta": 0.1,
            "preference_loss": objective,
            "micro_batch_tokens": 2560,
            "batch": 16,
            "deterministic": True,
            "cublas_workspace_config": ":4096:8",
        }
        if objective == "rpo":
            expected.update(rpo_alpha=0.2, rpo_anchor="pair")
        elif objective == "dpop":
            expected["dpop_lambda"] = 5.0
        require(
            row["settings"] == expected and row["settings"]["deterministic"] is True,
            "Incorrect objective or options",
        )
        require(
            row["seed"] == seed
            and row["input_sha256"] == old["input_sha256"]
            and row["parent"] == old["parent"],
            "Unexpected seed, input or parent",
        )
        require(
            row["token_digest"] == audit["tokens"] and row["data"] == audit["inputs"],
            "Unmatched training pairs",
        )
        require(
            row["steps"] == 115 and row["rows"] == 1840 and row["trainable"] == 3686400,
            "Incorrect fit budget",
        )
        require(
            type(row["seconds"]) is int
            and row["seconds"] > 0
            and re.fullmatch(r"[0-9a-f]{64}", row["weights"]),
            "Invalid training record",
        )
        history(histories[name], row)
        grouping = [x[2] for x in histories[name]]
        require(
            grouping == batches.setdefault(seed, grouping), "Different grouping in a paired seed"
        )
        require(
            all(x[1] == 4e-5 and 1 <= x[2] <= 16 for x in histories[name]),
            "Unmatched learning rate or batch grouping",
        )
        total_seconds += row["seconds"]
    return {
        "fits": len(records),
        "steps": sum(v["steps"] for v in records.values()),
        "seconds": total_seconds,
    }


def verify(root):
    result = training(root)
    folder = root / "results/positive"
    counts = read(folder / "training-counts.json")
    audit = read(folder / "inputs.json")
    evidence = read(folder / "pair-counts.json")
    require(
        evidence["policies"] == list(POLICIES)
        and evidence["fields"] == ["decline", "gain_decline", "chosen_nats", "rejected_nats"],
        "Unexpected score labels",
    )
    require(
        evidence["lengths_sha256"] == audit["lengths_sha256"]
        and evidence["tokens"] == audit["tokens"],
        "Scores use different inputs",
    )
    expected = {"parent": audit["parent"], **{m: counts["p6" + m]["weights"] for m in POLICIES}}
    require(set(evidence["passes"]) == set(expected), "Missing score runs")
    for name, weights in expected.items():
        obs = evidence["passes"][name]
        require(
            obs["weights"] == weights
            and re.fullmatch(r"[0-9a-f]{64}", obs["sha256"])
            and type(obs["seconds"]) is int
            and obs["seconds"] > 0,
            "Unexpected scoring adapter",
        )
    rows = evidence["rows"]
    require(
        len(rows) == 458 and sum(row[0] for row in rows) == 1840 and rows == sorted(rows),
        "Changed pair coverage or order",
    )
    result["likelihood"] = summary(rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(training(ROOT) if args.training_only else verify(ROOT), indent=2))
