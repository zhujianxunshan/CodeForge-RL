"""Check 4B runtime placements and the failed cross-site replication gates."""

import json
import math
from pathlib import Path

from verify_breadth import digest, sha
from verify_scale import FAMILIES, OPTIONS
from verify_stability import read, require, valid_counts

ROOT = Path(__file__).resolve().parent
PLANS = {
    "platform": "ac2db985d9e087891ac7b52eb8156db6f54a5650e278df0dbb19680e61e3a683",
    "crossover": "2173c2695ba78247795068acb0237c33472188d5b6edc58f380c0c768e8fc688",
    "native": "7f2e46a55a83f56ca54490ba98c7a99761f54258e6b5c72f316cf4955737d121",
}
TABLES = {
    8: "ce3266162245a5e18d19ea80ad3a86ed560d4bead5de84be69f33306ff1f7ffb",
    16: "b1d8ea3f2e39c2737673b4684f6c2e21432584554df04d05505d33ddaff077dc",
}
SCALARS = ("loss", "norm", "updated_loss")
ORDER = ("a", "b", "ab", "ba", "c1", "c2", "c3")


def compare_probe(item, original):
    require(
        all(
            item[k] == original[k]
            for k in ("base", "prefix", "family", "layers", "packages", "trainable")
        )
        and item["valid"] == 2
        and item["repeated"] is True
        and digest(item["outputs"])
        and 0 < item["peak"] < 41 * 2**30
        and type(item["seconds"]) is int
        and item["seconds"] > 0
        and all(math.isfinite(item[k]) and item[k] > 0 for k in SCALARS)
        and item["updated_loss"] < item["loss"],
        "Inconsistent synthetic probe payload",
    )
    return dict(
        generation=item["outputs"] == original["outputs"],
        numerical=all(abs(item[k] - original[k]) < 1.0e-5 for k in SCALARS),
    )


def probes(root):
    folder = root / "results/modern"
    for key, stamp in PLANS.items():
        require(sha(folder / (key + ".md")) == stamp, "Runtime plan changed")
    env = read(folder / "inputs.json")
    inputs = read(folder / "probes.json")
    require(set(inputs) == set(FAMILIES), "Missing platform probes")
    results = {}
    prefix = None
    for family in FAMILIES:
        original = inputs[family]["original"]
        require(
            original["base"] == env["catalog"][family]["base"]
            and original["family"] == family
            and original["layers"] == 8
            and original["trainable"] == 1835008
            and original["packages"] == env["environment"]
            and digest(original["prefix"])
            and prefix in (None, original["prefix"]),
            "Unmatched base or synthetic inputs",
        )
        prefix = original["prefix"]
        compare_probe(original, original)
        repeats = inputs[family]["cold"]
        require(len(repeats) == 3, "Missing cold-cache repeat")
        checks = [compare_probe(row, original) for row in repeats]
        results[family] = dict(
            outputs=[r["generation"] for r in checks],
            strict=[r["numerical"] for r in checks],
            ranges={k: [min(t[k] for t in repeats), max(t[k] for t in repeats)] for k in SCALARS},
        )
    official = results["official"]
    require(
        all(official["outputs"]) and not official["strict"][0],
        "The original numerical failure was not preserved",
    )
    require(results["coder"]["outputs"] == [True, True, False], "Missing community mismatch")
    coder = inputs["coder"]
    variants = coder["interventions"]
    require(set(variants) == set(ORDER), "Unbalanced crossover")
    observed = {}
    for variant in ORDER:
        item = variants[variant]
        control = compare_probe(item, coder["original"])
        target = 16 if variant.endswith("b") else 8
        total = 1 if variant.startswith("c") else 16
        require(
            item["timing"]
            == dict(
                variant=variant,
                loaded=total,
                used=total,
                block=16,
                warps=target,
                stages=3,
                target_hit=True,
                target_sha256=TABLES[target],
            ),
            "Wrong timing table or unused configuration",
        )
        require(
            len(item["by_prompt"]) == len(item["lengths"]) == 2
            and all(digest(x) for x in item["by_prompt"])
            and all(type(n) is int and n > 0 for n in item["lengths"]),
            "Incomplete probe generations",
        )
        donor = coder["cold"][2 if target == 16 else 0]
        observed[variant] = dict(**control, donor=item["outputs"] == donor["outputs"])
    matched = all(observed[k]["donor"] for k in ORDER[:4])
    require(
        variants["a"]["by_prompt"][0] == variants["b"]["by_prompt"][0]
        and variants["a"]["by_prompt"][1] != variants["b"]["by_prompt"][1],
        "Unexpected difference in synthetic prompts",
    )
    for label, source in (("ab", "b"), ("ba", "a")):
        matched = matched and all(
            variants[label][col] == variants[source][col]
            for col in ("lengths", "by_prompt", "outputs")
        )
    limited = sum(observed[k]["generation"] for k in ORDER[4:])
    strict = sum(obs["numerical"] for obs in observed.values())
    require(matched and limited == 2 and strict == 0, "Reported crossover or replication changed")
    return dict(
        cold=results,
        crossover=matched,
        one_key_matches=limited,
        strict_matches=strict,
        seeded_runtime_permitted=matched and limited == 3,
    )


def verify(root=ROOT):
    result = probes(root)
    folder = root / "results/modern"
    runtime = read(folder / "placement.json")
    records = read(folder / "training-counts.json")
    costs = read(folder / "dev-costs.json")
    require(
        runtime["plan"] == "e157edee1aa8d818c92d1bd960764194b6e5d0d4"
        and runtime["initial_coder_sft"] != records["coder_sft"]["weights"]
        and digest(runtime["initial_coder_sft"])
        and runtime["new_coder_sft"] == records["coder_sft"]["weights"]
        and not result["seeded_runtime_permitted"],
        "Disjoint 4B fits required",
    )
    sites = runtime["runs"]
    require(
        set(sites) == set(costs) == {f + "_" + m for f in FAMILIES for m in OPTIONS},
        "Missing runtime assignments",
    )
    for name, placements in sites.items():
        family, stage = name.split("_")
        expected = {"first", "fixed", "own"} | (set() if stage == "base" else {"train"})
        require(set(placements) == expected, "Incomplete runtime coverage")
        for phase, row in placements.items():
            sec = records[name]["seconds"] if phase == "train" else costs[name][phase]["seconds"]
            require(
                row["seconds"] == sec and row["site"] in ("initial", "secondary"),
                "Unrecognized site or job duration",
            )
            if family == "coder":
                require(row["site"] == "secondary", "Community runs must use one site")
            if stage in ("rpo", "dpo", "edits") and phase == "train":
                require(
                    row["site"] == "secondary"
                    and records[name]["parent"] == records[family + "_sft"]["weights"],
                    "Unexpected continuation parent or site",
                )
    prior = runtime["exact_programs"]
    require(set(prior) == {"base", "sft"}, "Unreported earlier community checkpoint")
    for case in prior.values():
        require(set(case) == {"first", "fixed"}, "Missing program comparison")
        for phase, counts in case.items():
            total = 176 if phase == "first" else 149
            require(
                set(counts) == {"same", "changed", "both_empty", "previous_empty", "current_empty"}
                and valid_counts(counts)
                and counts["same"] + counts["changed"] == total
                and counts["both_empty"]
                <= min(counts["same"], counts["previous_empty"], counts["current_empty"])
                and counts["previous_empty"] + counts["current_empty"] - 2 * counts["both_empty"]
                <= counts["changed"],
                "Inconsistent equality counts",
            )
    return dict(**result, original_vs_fresh=prior)


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(verify(), indent=2))
