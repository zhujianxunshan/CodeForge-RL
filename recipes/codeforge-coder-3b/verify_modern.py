"""Check both 4B parents, input encodings and all eight independent adapter histories."""

import hashlib
import json
import re
from pathlib import Path

from verify_scale import FAMILIES, OPTIONS
from verify_stability import read, require
from verify_targets import history

ROOT = Path(__file__).resolve().parent
SOURCE = "11e6a84d60bc1a5cf61f33789bbd92ac03e07257"
PLAN = "271fb30ffeb584c5def1487cfa6117dd795a00a9"
IDS = {
    "official": ("Qwen/Qwen3.5-4B", 248044),
    "coder": ("reaperdoesntknow/Qwen3.5-4B-Coder", 248055),
}
ENCODINGS = {
    "breadth/broad": "22f89140dc725fac9328d4205af081f0df3c22c469ee15c10adb4b8ece3e2aed",
    "breadth/spread": "9beae362aa49d171ee6feffc114dc75507be16692657a20e6125cbe15e23d999",
    "breadth/spreadedits": "be8cdc99aed8bc1f01b1b0872e5d948ba45ecdc72f7f1bdf7ecdc7f89a1ee242",
    "fixed": "b6f57dd65b2647f9f48c7af15cb14323f99f3027a5cffbb01eb6c81aa92c339c",
    "problems": "e118c7ef4ed06911dfb05aaa68f990fc8887322f9075324758d1d2ced04fa9c5",
}


def sha(x, n=64):
    return isinstance(x, str) and bool(re.fullmatch("[0-9a-f]{" + str(n) + "}", x))


def inputs(root):
    base = root / "results/modern"
    meta = read(base / "inputs.json")
    plan = (base / "protocol.md").read_bytes()
    require(
        meta["commit"] == SOURCE
        and SOURCE.encode() in plan
        and meta["plan"] == PLAN
        and meta["protocol"] == hashlib.sha256(plan).hexdigest(),
        "Changed protocol or implementation",
    )
    require(
        meta["environment"]
        == {
            "torch": "2.10.0",
            "transformers": "5.5.4",
            "peft": "0.19.1",
            "flash-linear-attention": "0.4.2",
        },
        "Unexpected 4B runtime",
    )
    require(set(meta["catalog"]) == set(FAMILIES), "Missing model family")
    for tag, item in meta["catalog"].items():
        require(
            (item["id"], item["pad"]) == IDS[tag]
            and item["eos"] == 248046
            and sha(item["revision"], 40)
            and sha(item["base"]),
            "Wrong checkpoint description",
        )
        require(
            any(
                all(item[k].encode() in line for k in ("id", "revision", "base"))
                for line in plan.splitlines()
            ),
            "Unpinned checkpoint",
        )
    data = meta["data"]
    require(set(data) == set(ENCODINGS), "Expected five input tables")
    for key, encoding in ENCODINGS.items():
        row = data[key]
        require(
            row["encoded"] == encoding
            and sha(row["file"])
            and sha(row["normalized"])
            and 0 < row["max_len"] <= 4096
            and row["max_len"] <= row["total_len"] <= row["max_len"] * row["rows"],
            "Unexpected encoding or length",
        )
        if key.startswith("breadth/"):
            sft = key.endswith("/broad")
            group, name, size, n = (
                ("sft", "p7sbroad17", 3360, 1542) if sft else ("rpo", "p7rspread17", 1840, 1278)
            )
            original = read(root / "results/breadth" / group / "training-counts.json")[name]
            require(
                row["normalized"] == original["data"] and row["file"].encode() in plan,
                "Training inputs do not match the coverage study",
            )
        else:
            size = n = 176 if key == "problems" else 149
        require(
            (row["rows"], row["unique"]) == (size, n)
            and row["masks"] == (24026 if key.endswith("edits") else 0),
            "Changed input coverage",
        )
    a, b = data["breadth/spread"], data["breadth/spreadedits"]
    require(
        dict(a, encoded=b["encoded"], masks=b["masks"]) == b,
        "Mask changes non-mask inputs",
    )
    return meta


def validate_run(meta, records, curves, name):
    family, arm = name.split("_")
    rec = records[name]
    sft = arm == "sft"
    guarded = arm == "edits"
    key = "breadth/broad" if sft else ("breadth/spreadedits" if guarded else "breadth/spread")
    table = meta["data"][key]
    require(
        rec["base"] == meta["catalog"][family]["base"]
        and rec["trainable"] == 1835008
        and sha(rec["weights"])
        and rec["parent"] == (None if sft else records[family + "_sft"]["weights"]),
        "Wrong base, parent or LoRA size",
    )
    require(
        rec["data"] == table["file"]
        and rec["normalized"] == table["normalized"]
        and rec["encoded"] == table["encoded"]
        and rec["rows"] == table["rows"],
        "Different training rows",
    )
    batch, lr = (32, 0.0001) if sft else (16, 0.00004)
    require(
        type(rec["seconds"]) is int and rec["seconds"] > 0 and rec["steps"] * batch == rec["rows"],
        "Wrong update budget",
    )
    cfg = dict(
        profile="qwen35-direct",
        batch=batch,
        lr=lr,
        seed=17,
        max_length=4096,
        micro_batch_tokens=2560,
        rank=16,
        target_modules=["q_proj", "v_proj"],
        betas=[0.9, 0.999],
        epochs=1,
        schedule="constant",
        weight_decay=0.0,
    )
    if sft:
        cfg.update(copy_penalty=0.02, edit_weight=4.0)
        tokens = rec["tokens"]
        require(
            rec["kinds"] == {"first": 1536, "repair": 1824}
            and sha(tokens["target_tokens_sha256"])
            and tokens["input_tokens"] == 1723664
            and tokens["supervised_tokens"] == 417262
            and tokens["input_tokens"] + tokens["supervised_tokens"] == table["total_len"],
            "Unexpected SFT mix",
        )
    else:
        cfg.update(preference_loss="dpo" if arm == "dpo" else "rpo", beta=0.1)
        if arm != "dpo":
            cfg.update(rpo_alpha=0.2, rpo_anchor="pair")
        if guarded:
            cfg["rpo_token_guard"] = "edits"
        tokens = rec["tokens"]
        needed = {"response_pairs_sha256", "pair_tokens_sha256"}
        if arm != "dpo":
            needed.add("chosen_prompt_sha256")
        require(
            rec["kinds"] == {"first": 1840}
            and set(tokens) == needed | {"preference_tokens"}
            and all(sha(tokens[k]) for k in needed),
            "Different preference examples",
        )
        counts = tokens["preference_tokens"]
        require(
            set(counts) == {"target", "prefix", "rejected"}
            and all(type(v) is int and v >= 1840 for v in counts.values())
            and counts["prefix"] + max(counts["rejected"], counts["target"])
            <= table["total_len"]
            <= sum(counts.values()),
            "Unexpected token budget",
        )
    require(rec["settings"] == cfg, "Changed optimizer or objective")
    trace = curves[name]
    require(
        all(
            len(x) == 5
            and x[1] == lr
            and x[2] <= batch
            and type(x[3]) is type(x[4]) is int
            and 0 <= x[3] <= x[4]
            for x in trace
        ),
        "Malformed loss or guard step",
    )
    history([x[:3] for x in trace], rec)
    observed = sum(x[4] for x in trace)
    require(observed == table["masks"], "Wrong number of protected tokens")
    if guarded:
        mask = rec["guard"]
        require(
            mask["observed"] == mask["positions_per_epoch"] == mask["edit_starts"] == observed
            and mask["weight"] == 0.5
            and mask["tolerance"] == 0.1
            and sha(mask["positions_sha256"])
            and mask["active"] == sum(x[3] for x in trace),
            "Guard counts changed",
        )
    else:
        require(rec["guard"] is None, "Penalty outside the edits arm")


def training(root):
    meta = inputs(root)
    dst = root / "results/modern"
    records = read(dst / "training-counts.json")
    traces = read(dst / "history.json")
    names = {tag + "_" + arm for tag in FAMILIES for arm in OPTIONS[1:]}
    require(
        set(records) == set(traces) == names
        and len({rec["weights"] for rec in records.values()}) == 8,
        "Incomplete 4B grid",
    )
    anchors = {}
    shapes = {}
    for name, rec in records.items():
        validate_run(meta, records, traces, name)
        group = "sft" if name.endswith("_sft") else "dpo"
        comparable = {k: v for k, v in rec["tokens"].items() if k != "chosen_prompt_sha256"}
        require(anchors.setdefault(group, comparable) == comparable, "Token batches differ")
        if "chosen_prompt_sha256" in rec["tokens"]:
            key = rec["tokens"]["chosen_prompt_sha256"]
            require(
                anchors.setdefault("rpo_anchor", key) == key,
                "Different RPO supervision",
            )
        shape = [v[2] for v in traces[name]]
        require(shapes.setdefault(group, shape) == shape, "Different microbatch counts")
    guards = [records[f + "_edits"]["guard"] for f in FAMILIES]
    require(
        dict(guards[0], active=guards[1]["active"]) == guards[1],
        "Position masks differ",
    )
    return dict(
        fits=len(records),
        steps=sum(x["steps"] for x in records.values()),
        seconds=sum(x["seconds"] for x in records.values()),
        active={f: records[f + "_edits"]["guard"]["active"] for f in FAMILIES},
        observed_per_fit=24026,
    )


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(training(ROOT), indent=2))
