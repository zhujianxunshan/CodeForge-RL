"""Reproduce the matched first-answer KL comparison from development counters only."""

import json
import math
import re
from pathlib import Path

import verify_scale as paired
import verify_stops as stops
from verify_breadth import digest, sha
from verify_stability import read, require, valid_counts

ROOT = Path(__file__).resolve().parent
COMMIT = "9aacb254c1ac94d23f606cae104e637df71fb91c"
PLAN = "a5dd95e2f7a49c2a74ce33899e8f3791aa3068b8b72f858167c47a94f8e30b4c"
INPUTS = "6b4ca37f5bc1147fe443fd5bd6081d645126fc979d292d79c236f92143fdf246"
ARMS = ("gentle", "dft", "uniform", "prefix")
KL = ARMS[-2:]


def position_budget(a):
    rows = a["rows_per_epoch"]
    locations = a["positions_per_epoch"]
    require(
        rows == 1536
        and a["changed_rows"] == 1504
        and locations == 24487
        and 0 < a["distinct_per_arm"] <= a["changed_rows"] * 15
        and a["shared"] >= rows
        and a["shared"] + a["distinct_per_arm"] == locations,
        "Inconsistent first-answer masks",
    )
    plan = a["batch_plan"]
    require(
        len(plan) == 105
        and all(
            valid_counts(step)
            and 1 <= step["micro_batches"] <= 32
            and 0 <= step["reference_forwards"] <= min(step["micro_batches"], step["kl_rows"])
            and (step["reference_forwards"] > 0) == (step["kl_rows"] > 0)
            and step["kl_rows"] <= 32
            and step["kl_rows"] <= step["kl_positions"] <= step["kl_rows"] * 16
            for step in plan
        )
        and sum(step["micro_batches"] for step in plan) == a["micro_batches"] == 1080
        and sum(step["reference_forwards"] for step in plan) == a["reference_forwards"] == 775
        and sum(step["kl_rows"] for step in plan) == rows
        and sum(step["kl_positions"] for step in plan) == locations,
        "Changed position or forward budget",
    )


def inputs(root):
    folder = root / "results/retention"
    a = read(folder / "inputs.json")
    sft = read(root / "results/modern/training-counts.json")["official_sft"]
    require(
        a["commit"] == COMMIT
        and a["plan"] == PLAN == sha(folder / "protocol.md")
        and sha(folder / "inputs.json") == INPUTS
        and a["base"] == sft["base"]
        and a["data"] == sft["data"]
        and a["order"] == sft["normalized"]
        and a["encoded"]["plain"] == sft["encoded"]
        and set(a["encoded"]) == {"plain", *KL}
        and len(set(a["encoded"].values())) == 3
        and all(digest(h) for h in a["encoded"].values())
        and a["labels"] == sft["tokens"]["target_tokens_sha256"]
        and a["input_tokens"] == sft["tokens"]["input_tokens"]
        and a["supervised_tokens"] == sft["tokens"]["supervised_tokens"]
        and a["micro_batches"] == sft["micro_batches"],
        "The registered comparison or the shared 4B training inputs changed",
    )
    position_budget(a)
    return a, sft


def history(a, arm, rows, result):
    kl = arm in KL
    require(arm in ARMS and len(rows) == 105, "Incomplete SFT trajectory")
    for i, (step, expected) in enumerate(zip(rows, a["batch_plan"]), 1):
        require(
            step["batch"] == step["steps"] == i
            and step["epoch"] == 1
            and step["lr"] == 0.00001
            and math.isfinite(step["loss"])
            and step["loss"] >= 0
            and step["micro_batches"] == expected["micro_batches"],
            "Unexpected SFT update",
        )
        if kl:
            require(
                all(step[k] == value for k, value in expected.items())
                and math.isfinite(step["kl_sum"])
                and step["kl_sum"] >= 0
                and (step["kl_rows"] > 0 or step["kl_sum"] == 0),
                "KL logs do not match the position plan",
            )
        else:
            require(
                not {"kl_rows", "kl_positions", "reference_forwards", "kl_sum"}.intersection(step),
                "Control used a frozen reference",
            )
    require(kl == ("first_kl" in result), "Reference report in the wrong arm")
    if kl:
        mean = math.fsum(step["kl_sum"] for step in rows) / a["rows_per_epoch"]
        detail = result["first_kl"]
        require(
            all(
                detail[k] == a[k]
                for k in ("rows_per_epoch", "positions_per_epoch", "reference_forwards")
            )
            and mean > 0
            and math.isclose(mean, detail["mean_kl"], rel_tol=1e-12),
            "Different KL denominator or forward count",
        )


def training(root):
    a, sft = inputs(root)
    folder = root / "results/retention"
    fits = read(folder / "training-counts.json")
    logs = read(folder / "history.json")
    require(
        set(fits) == set(logs) == set(ARMS)
        and len({sft["weights"], *(row["adapter_sha256"] for row in fits.values())}) == 5,
        "Expected four new LoRAs and the original SFT",
    )
    for arm, result in fits.items():
        layout = arm if arm in KL else "plain"
        opts = dict(sft["settings"], lr=1e-5, sft_loss="ce" if arm == "gentle" else "dft")
        if arm in KL:
            opts.update(first_kl=1.0, first_kl_mode=arm, first_kl_tokens=16)
        require(
            result["options"] == opts
            and result["method"] == "sft"
            and result["version"] == "0.3.0"
            and result["dtype"] == "torch.bfloat16"
            and result["model_type"] == "qwen3_5_text"
            and result["trainable"] == 1835008
            and result["dependencies"] == dict(torch="2.10.0", transformers="5.5.4", peft="0.19.1")
            and result["parent_adapter_sha256"] is None
            and digest(result["adapter_sha256"])
            and result["normalized_rows_sha256"] == a["order"]
            and result["encoded_rows_sha256"] == a["encoded"][layout]
            and all(
                result[k] == sft["tokens"][k]
                for k in ("target_tokens_sha256", "input_tokens", "supervised_tokens")
            )
            and result["rows"] == 3360
            and result["steps"] == 105
            and result["kinds"] == dict(first=1536, repair=1824)
            and type(result["seconds"]) is int
            and 0 < result["seconds"] < 7210
            and re.fullmatch(r"[a-z0-9]+", result["attempt"]),
            "Settings, tokenizer, weights or examples do not match",
        )
        history(a, arm, logs[arm], result)
    return dict(
        fits=len(fits),
        steps=sum(x["steps"] for x in fits.values()),
        seconds=sum(x["seconds"] for x in fits.values()),
        kl={k: fits[k]["first_kl"] for k in KL},
        positions=a["positions_per_epoch"],
        shared=a["shared"],
        changed=a["changed_rows"],
        micro_batches=a["micro_batches"],
    )


def shared(data, control):
    """Compare anonymous contest multisets, including paired SFT wins over the base."""

    def project(obj, prefix):
        names = [prefix + "base", prefix + "sft"]
        indexes = [obj["models"].index(x) for x in names]
        i = obj["pairs"].index(names[::-1])
        return sorted(
            [hdr, rows[indexes[0]], rows[indexes[1]], wins[i]]
            for hdr, rows, wins in obj["contests"]
        )

    require(project(data, "") == project(control, "official_"), "Shared official controls changed")


def generation(obj, n):
    diag = obj["diagnostics"]
    seen = diag["stops"]
    bad = diag["invalid_by_stop"]
    require(
        digest(obj["outputs"])
        and re.fullmatch(r"[a-z0-9]+", obj["attempt"])
        and valid_counts({k: obj[k] for k in ("reused", "batches", "invalid")})
        and obj["reused"] <= obj["batches"]
        and math.ceil(n / 32) <= obj["batches"] <= n
        and valid_counts(seen)
        and valid_counts(bad)
        and sum(seen.values()) == n
        and set(bad) <= set(seen) <= {"fence", "limit", "eos", "other"}
        and all(v > 0 and v >= bad.get(k, 0) for k, v in seen.items())
        and all(v > 0 for v in bad.values())
        and sum(bad.values()) == obj["invalid"]
        and all(seen.get(k, 0) == bad.get(k, 0) for k in ("limit", "eos", "other")),
        "Invalid direct-code generation records",
    )
    stops.token_count(seen, diag["output_tokens"])
    stops.token_count(bad, diag["invalid_tokens"])
    stops.token_count(
        {k: v - bad.get(k, 0) for k, v in seen.items()},
        diag["output_tokens"] - diag["invalid_tokens"],
    )


def decision(summary):
    contrasts = summary["contrasts"]
    primary = contrasts["prefix-uniform"]["first"]
    base = contrasts["prefix-base"]

    def positive(row):
        return row["ci95_pp"][0] > 0

    return dict(
        placement_gain=positive(primary),
        dual_gain=positive(base["first"])
        and positive(base["fixed"])
        and summary["runs"]["prefix"]["final"] >= summary["runs"]["base"]["final"],
    )


def sensitivity_rows(summary, previous, current):
    """Align the two reused controls and the four new policies without pooling the repeats."""
    report = {}
    for arm in ("base", "sft", *ARMS):
        prefix = ("p14" if arm in ARMS else "m35official") + arm + "17"
        source = current if arm in ARMS else previous
        own = source[prefix + "-own"]
        fixed = source[prefix + "-fixed"]
        row = summary["runs"][arm]
        require(
            own["first_original"] == row["first"]
            and own["final_original"] == row["final"]
            and fixed["retry_original"] == row["fixed"],
            "Recheck inputs do not match the original policy",
        )
        report[arm] = dict(
            first=own["first_replay"],
            final_low=own["final_replay_lower"],
            final_high=own["final_replay_upper"],
            unknown=own["unknown_retries"],
            fixed=fixed["retry_replay_on_original_inputs"],
        )
    return report


def verify(root=ROOT, modern=None):
    if modern is None:
        modern = paired.verify(root, "modern", "dev")
    folder = root / "results/retention"
    train = training(root)
    public = paired.verify(root, "retention", "dev")
    summary = public["summary"]
    require(summary["catalog"] == modern["summary"]["catalog"], "Different development sets")
    shared(read(folder / "dev-counts.json"), read(root / "results/modern/dev-counts.json"))
    gens = read(folder / "dev-diagnostics.json")
    require(set(gens) == set(ARMS), "Missing newly trained policies")
    for arm, phases in gens.items():
        costs = public["costs"][arm]
        require(set(phases) == set(costs), "Incomplete diagnostics")
        for phase, record in phases.items():
            generation(record, costs[phase]["requests"])
        programs = phases["first"]["programs"]
        stops.profile(programs)
        row = summary["runs"][arm]
        require(
            programs["invalid"] == phases["first"]["invalid"]
            and programs["invalid"] + row["first"] + row["eligible"] <= 176
            and phases["own"]["invalid"] + row["repaired"] + row["retry_timeouts"]
            <= row["eligible"]
            and phases["fixed"]["invalid"] + row["fixed"] + row["fixed_timeouts"] <= 149,
            "Invalid programs cannot be passes, timeouts or retry inputs",
        )
    replay = sensitivity_rows(
        summary,
        read(root / "results/modern/dev-stability.json")["sensitivity"],
        read(folder / "dev-stability.json")["sensitivity"],
    )
    return dict(
        public, training=train, decision=decision(summary), generations=gens, sensitivity=replay
    )


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(verify(), indent=2))
