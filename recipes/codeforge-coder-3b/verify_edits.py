"""Verify chosen-token penalties, frozen-parent calibration and contest pairing."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import contexts
import matrix
import verify_positive
from verify_stability import read, require
from verify_targets import history

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 29, 43)
ORIGINAL = ("all", "shifted", "edits")
MATCHED = ("rpo", "shifted", "edits")
REVISION = "6764afcdee0cfa26e626aa62b648d40b463a946e"
UPDATE = "76fa5e526c7f3d3e2caa5a701aeefa2ba006278e"
RPO_ENCODING = "d4246609d2c42015dfaccb9d1752e7bd89972acc11fe14813c6546ac91d02369"
CALIBRATION = "da1c73ac6eecf7fdea24c01212fd96f1d6ecbe4abc40b6c5225790530ddc4ee7"


def inputs(root, matched):
    source = root / "results"
    folder = source / ("matched" if matched else "edits")
    plan = (folder / "protocol.md").read_bytes()
    audit = read(folder / "inputs.json")
    original = read(source / "positive/inputs.json")
    require(
        audit["revision"] == (UPDATE if matched else REVISION)
        and audit["plan"] == hashlib.sha256(plan).hexdigest(),
        "Wrong trainer or changed plan",
    )
    require(
        all(
            audit[k] == original[k]
            for k in (
                "parent",
                "rows",
                "tasks",
                "inputs",
                "tokens",
                "tokens_per_answer",
                "training",
                "lengths_sha256",
            )
        ),
        "Preference data differ from the original study",
    )
    require(
        audit["parent"].encode() in plan and audit["rows"] == 1840 and audit["tasks"] == 458,
        "Invalid parent or data size",
    )
    masks = audit["masks"]
    require(set(masks) == set(ORIGINAL), "Missing mask")
    for label, mask in masks.items():
        item = mask["info"]
        require(
            item["edit_starts"] == 24067
            and item["shift_overlap"] == 2675
            and item["weight"] == 0.5
            and item["tolerance"] == 0.1
            and item["positions_per_epoch"] == (212014 if label == "all" else 24067)
            and re.fullmatch(r"[0-9a-f]{64}", mask["encoded"])
            and re.fullmatch(r"[0-9a-f]{64}", item["positions_sha256"]),
            "Invalid mask",
        )
    require(len({v["info"]["positions_sha256"] for v in masks.values()}) == 3, "Masks must differ")
    if matched:
        require(masks == read(source / "edits/inputs.json")["masks"], "Position sets changed")
    return audit


def calibration(root):
    folder = root / "results/edits"
    report = read(folder / "calibration.json")
    require(report["script"] == CALIBRATION, "Unrecognized calibration job")
    records = report["records"]
    require(set(records) == set(map(str, SEEDS)), "Unmatched calibration seeds")
    audit = inputs(root, False)
    logs = read(folder / "training-counts.json")
    traces = read(folder / "history.json")
    totals = {k: {m: 0 for m in ORIGINAL} for k in ("global", "matched")}
    for seed, record in records.items():
        require(
            record["seed"] == int(seed)
            and record["rows"] == 1840
            and record["updates"] == 0
            and record["data"] == audit["inputs"]
            and record["parent"] == audit["parent"]
            and record["pair_tokens"] == audit["tokens"]
            and record["batch"] == 16
            and record["micro_batch_tokens"] == 2560
            and record["dtype"] == "torch.bfloat16"
            and type(record["seconds"]) is int
            and record["seconds"] > 0,
            "Unmatched parent or inputs",
        )
        for mode in totals:
            batches = record[mode]["batches"]
            require(
                len(batches) == 115 and all(set(b) == set(ORIGINAL) for b in batches),
                "Incomplete calibration",
            )
            for arm in ORIGINAL:
                name = "p8" + arm + seed
                items = [b[arm] for b in batches]
                selected = record[mode]["summary"][arm]
                require(len(traces[name]) == len(items), "Incomplete update list")
                for batch, step in zip(items, traces[name]):
                    require(
                        type(batch["active"]) is int
                        and 0 <= batch["active"] <= batch["positions"] == step[4]
                        and batch["pairs"] == 16
                        and math.isfinite(batch["cost"])
                        and batch["cost"] >= 0
                        and (batch["cost"] == 0) == (batch["active"] == 0),
                        "Calibration and update masks differ",
                    )
                require(
                    selected["active"] == sum(x["active"] for x in items)
                    and selected["positions"]
                    == sum(x["positions"] for x in items)
                    == audit["masks"][arm]["info"]["positions_per_epoch"]
                    and abs(selected["mean_cost"] - math.fsum(x["cost"] for x in items) / 115)
                    < 1e-10,
                    "Calibration totals differ",
                )
                if mode == "global":
                    require(
                        items[0]["active"] == traces[name][0][3]
                        and abs(items[0]["cost"] - logs[name]["first_loss_excess"]) < 2e-7,
                        "Unexplained first-batch penalty",
                    )
                totals[mode][arm] += selected["active"]
    require(
        totals["global"] == {"edits": 615, "shifted": 184, "all": 1759}
        and not any(totals["matched"].values()),
        "Published frozen totals changed",
    )
    return dict(active=totals, seconds=sum(x["seconds"] for x in records.values()), updates=0)


def training(root, matched=False):
    verify_positive.training(root)
    source = root / "results"
    folder = source / ("matched" if matched else "edits")
    records = read(folder / "training-counts.json")
    curves = read(folder / "history.json")
    audit = inputs(root, matched)
    older = read(source / "positive/training-counts.json")
    schedules = read(source / "positive/history.json")
    origin = "p9" if matched else "p8"
    labels = MATCHED if matched else ORIGINAL
    names = {origin + label + str(seed) for label in labels for seed in SEEDS}
    require(
        set(records) == set(curves) == names and len({v["weights"] for v in records.values()}) == 9,
        "Expected nine distinct fits",
    )
    counts = {label: dict(active=0, observed=0) for label in labels if label != "rpo"}
    for name, row in records.items():
        seed = name[-2:]
        arm = name[2:-2]
        old = "p6rpo" + seed
        comp = older[old]
        settings = dict(comp["settings"])
        if matched:
            settings.update(reference_batching="optimizer")
            require(
                row["original"] == (old if arm == "rpo" else "p8" + arm + seed), "Wrong paired run"
            )
        if arm != "rpo":
            settings.update(rpo_token_guard=arm)
        ctl = "p9rpo" + seed if matched else old
        ref = records[ctl] if matched else comp
        require(row["control"] == ctl and row["settings"] == settings, "Wrong objective")
        require(
            all(
                row[k] == comp[k]
                for k in (
                    "data",
                    "input_sha256",
                    "micro_batches",
                    "parent",
                    "rows",
                    "seed",
                    "steps",
                    "token_digest",
                    "trainable",
                )
            )
            and row["input_sha256"].encode() in (folder / "protocol.md").read_bytes()
            and re.fullmatch(r"[a-f0-9]{64}", row["weights"])
            and type(row["seconds"]) is int
            and row["seconds"] > 0,
            "Different data or training budget",
        )
        h = curves[name]
        require(
            all(
                len(x) == 5 and type(x[3]) is int and type(x[4]) is int and 0 <= x[3] <= x[4]
                for x in h
            ),
            "Out-of-range token count",
        )
        history([x[:3] for x in h], row)
        require(
            [v[1:3] for v in h] == [v[1:] for v in schedules[old]],
            "Shuffled batch schedule mismatch",
        )
        excess = row["initial_loss"] - ref["initial_loss"]
        require(
            excess == row["first_loss_excess"] >= 0 and (h[0][3] or excess == 0),
            "First-batch difference is inconsistent",
        )
        if matched:
            require(h[0][3] == 0 and excess == 0, "Initial parent should match for this experiment")
        if arm == "rpo":
            require(row["guard"] is None and not sum(x[4] for x in h), "Unexpected extra penalty")
            require(row["encoded"] == RPO_ENCODING, "Control tokenization mismatch")
            continue
        mask = audit["masks"][arm]
        active = sum(x[3] for x in h)
        observed = sum(x[4] for x in h)
        require(
            row["guard"] == dict(mask["info"], active=active, observed=observed)
            and row["encoded"] == mask["encoded"]
            and observed == mask["info"]["positions_per_epoch"],
            "Token totals or position digest mismatch",
        )
        if matched:
            prev = read(source / "edits/history.json")["p8" + arm + seed]
            require(
                [x[4] for x in h] == [x[4] for x in prev], "Changed masks in matched experiment"
            )
        counts[arm]["active"] += active
        counts[arm]["observed"] += observed
    return dict(
        fits=9,
        steps=sum(x["steps"] for x in records.values()),
        seconds=sum(x["seconds"] for x in records.values()),
        counts=counts,
    )


def paired(root):
    """Use a fresh joint export. Independently sorted single-study blocks cannot be zipped."""
    source = root / "results"
    data = read(source / "edits/with-rpo.json")
    result = contexts.summarize(data, arms=MATCHED)
    require(
        result["training_seeds"] == list(SEEDS) and result["contests"] == 144,
        "Unexpected evaluation grid",
    )

    def project(table, selected):
        idx = [table["cells"].index(k) for k in selected]
        return sorted([[block[i] for i in idx] for block in table["contests"]])

    for study, arms in (("positive", ("rpo",)), ("edits", ("edits", "shifted"))):
        other = read(source / study / "matrix.json")
        keys = sorted(k for k in data["cells"] if k.split("/")[1][:-2] in arms)
        require(len(keys) == 6 * len(arms), "Missing paired cells")
        require(
            project(data, keys) == project(other, keys), "Joint export changed the component blocks"
        )
    require(all(c["tasks"] == 176 for c in matrix.totals(data).values()), "Unexpected task count")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            dict(
                original=training(ROOT),
                matched=training(ROOT, True),
                calibration=calibration(ROOT),
                results=None if args.training_only else paired(ROOT),
            ),
            indent=2,
        )
    )
