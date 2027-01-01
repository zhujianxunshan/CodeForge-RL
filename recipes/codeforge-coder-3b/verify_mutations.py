"""Check negative substitutions, shared supervision and paired task-level transitions."""

import json
import math
from collections import Counter
from pathlib import Path

import matrix
from contexts import MEASURES
from verify_breadth import ENGINE, digest, sha
from verify_stability import read, require, valid_counts

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 29, 43)
OBJECTIVES = ("rpo", "dpo")
ARMS = ("original", "observed", "edited")
PLAN = "995c7212117c8e99f7496a468ed4386b6901c40f"
CANDIDATES = "f6d74789bd80a429794612440c53cea0d8317fdf"
POOL = "ccfb25a474634e6e20aba972aa513f14e261c1a35d887561cda6aad09a2aae04"
# Commit b180c08 fixed both the accepted substitutions and the packed inputs before fitting.
INPUTS = "442ef9a19d5bfc14ac171a6e8261116134abb781782a2441d3200a44a41b1871"
PARENT = "498af847b053a3c7481be17accedf3924e7e7f8c5828b36e0f433975b05f215f"
MASKS = ("neither", "both", "target_only", "rejected_only")
ORDER = tuple(a + str(s) for a in ARMS for s in SEEDS)
COMPARISONS = (("edited", "observed"), ("edited", "original"), ("observed", "original"))


def profile(row, reference):
    require(
        all(type(row[k]) is int and row[k] >= 0 for k in MASKS)
        and sum(row[k] for k in MASKS) == row["n"] == reference["n"]
        and row["tasks"] == reference["tasks"]
        and row["target"] == reference["target"]
        and row["both"] + row["target_only"] == reference["both"] + reference["target_only"]
        and row["both"] >= reference["both"]
        and row["neither"] >= reference["neither"]
        and row["target_only"] <= reference["target_only"]
        and row["rejected_only"] <= reference["rejected_only"],
        "Inconsistent function-definition counts",
    )
    for key in ("target", "rejected"):
        value = row[key]
        require(
            type(value["characters"]) is int
            and value["characters"] > 0
            and 0 < value["median"] <= value["characters"],
            "Invalid program length",
        )


def screening(root=ROOT):
    folder = root / "results/mutations"
    a = read(folder / "candidates.json")
    require(
        sha(folder / "candidates.json") == POOL
        and a["plan"] == PLAN
        and a["protocol"] == sha(folder / "protocol.md"),
        "Different candidate pool",
    )
    b = read(folder / "verified.json")
    require(
        b["commit"] == CANDIDATES
        and b["manifest"] == POOL
        and all(digest(b[k]) for k in ("verdicts", "edited", "anchor")),
        "Missing verdict digest",
    )
    p = a["staging"]
    q = b["replacements"]
    require(
        all(v == q[k] for k, v in p.items() if k != "stage")
        and q["stage"] == "pairs"
        and not q["execution_verified"]
        and q["candidates"] == 2357
        and q["tasks_with_candidates"] == 808
        and digest(q["rows_sha256"])
        and valid_counts(q["outcomes"])
        and set(q["outcomes"])
        <= {"pass", "wrong_answer", "timeout", "runtime_error", "invalid", "output_limit"}
        and sum(q["outcomes"].values()) == 2357,
        "Candidate identities or verdict counts changed",
    )
    changed = q["changed"]
    wrong = q["outcomes"]["wrong_answer"]
    require(
        type(changed) is int
        and 200 <= changed <= min(808, wrong)
        and wrong <= changed * 3
        and q["unchanged"] + changed == 820
        and set(b["trials"]) <= {"0", "1", "2"}
        and valid_counts(b["trials"])
        and sum(b["trials"].values()) == changed
        and sum(int(k) * v for k, v in b["trials"].items()) + wrong <= 2357,
        "Inconsistent edited-pair denominator",
    )
    x, y = a["profiles"]["added"], a["profiles"]["observed"]
    profile(b["added"], x)
    profile(b["all"], y)
    require(
        all(b["added"][k] - x[k] == b["all"][k] - y[k] for k in MASKS)
        and b["added"]["target_only"] + b["added"]["rejected_only"] <= 820 - changed
        and b["added"]["rejected"]["characters"] - x["rejected"]["characters"]
        == b["all"]["rejected"]["characters"] - y["rejected"]["characters"],
        "Changed rows outside the selected positions",
    )
    return a, b


def inputs(root=ROOT):
    a, b = screening(root)
    folder = root / "results/mutations"
    require(sha(folder / "inputs.json") == INPUTS, "P13 input file changed after registration")
    c = read(folder / "inputs.json")
    require(
        c["parent"] == PARENT
        and c["plan"] == PLAN
        and c["method"] == ENGINE
        and c["screen"] == sha(folder / "verified.json")
        and set(c["arms"]) == set(ARMS[1:]),
        "Unexpected trainer or parent",
    )
    for arm, expected in (("observed", a["observed"]), ("edited", b["edited"])):
        item = c["arms"][arm]
        tokens = item["meta"]
        counts = tokens["preference_tokens"]
        require(
            item["data"] == expected
            and digest(item["anchor"])
            and tokens["rows"] == 1840
            and tokens["tasks"] == 1278
            and tokens["kinds"] == {"first": 1840}
            and all(
                digest(tokens[k])
                for k in (
                    "normalized_rows_sha256",
                    "pair_tokens_sha256",
                    "response_pairs_sha256",
                    "chosen_prompt_sha256",
                )
            )
            and set(counts) == {"prefix", "target", "rejected"}
            and valid_counts(counts)
            and all(v >= 1840 for v in counts.values())
            and tokens["problem_supervision"]
            == {"rows": 0, "extra_prefix_tokens": 0, "extra_answer_tokens": 0}
            and set(item["packed"]) == set(map(str, SEEDS))
            and all(
                len(trace) == 115 and all(type(v) is int and 1 <= v <= 16 for v in trace)
                for trace in item["packed"].values()
            ),
            "Unmatched training budgets or inputs",
        )
    x, y = (c["arms"][k] for k in ARMS[1:])
    require(
        x["anchor"] == y["anchor"]
        and x["meta"]["chosen_prompt_sha256"] == y["meta"]["chosen_prompt_sha256"]
        and all(
            x["meta"]["preference_tokens"][k] == y["meta"]["preference_tokens"][k]
            for k in ("prefix", "target")
        )
        and all(
            x["meta"][k] != y["meta"][k]
            for k in ("normalized_rows_sha256", "pair_tokens_sha256", "response_pairs_sha256")
        )
        and x["meta"]["pair_tokens_sha256"]
        == read(root / "results/coverage-replay/inputs.json")["training"]["dpo"][
            "pair_tokens_sha256"
        ],
        "Supervision, comparison data or altered negatives disagree",
    )
    return c


def settings(method, seed):
    cfg = dict(
        profile="coder-3b",
        seed=seed,
        epochs=1,
        batch=16,
        lr=4e-5,
        max_length=3650,
        beta=0.1,
        deterministic=True,
        cublas_workspace_config=":4096:8",
        micro_batch_tokens=2560,
        preference_loss=method,
        rank=16,
        target_modules=["q_proj", "v_proj"],
        betas=[0.9, 0.95],
        weight_decay=0.0,
        schedule="constant",
    )
    if method == "rpo":
        cfg.update(rpo_alpha=0.2, rpo_anchor="pair")
    return cfg


def training(root=ROOT):
    c = inputs(root)
    prior = read(root / "results/positive/training-counts.json")
    seconds = 0
    adapters = set()
    for method in OBJECTIVES:
        folder = root / "results/mutations" / method
        records = read(folder / "training-counts.json")
        trace = read(folder / "history.json")
        prefix = "p13" + method[0]
        controls = {"p6" + method + str(s) for s in SEEDS}
        expected = {prefix + name + str(s) for name in ARMS[1:] for s in SEEDS}
        require(
            set(trace) == expected
            and set(records) == expected | controls
            and all(records[k] == prior[k] and prior[k]["parent"] == PARENT for k in controls),
            "Mismatched original control or incomplete grid",
        )
        for key in expected:
            r = records[key]
            h = trace[key]
            arm, seed = key[4:-2], int(key[-2:])
            entry = c["arms"][arm]
            info = entry["meta"]
            require(
                r["parent"] == PARENT
                and digest(r["weights"])
                and r["weights"] != PARENT
                and r["data"] == info["normalized_rows_sha256"]
                and r["token_digest"] == info["pair_tokens_sha256"]
                and r["input_sha256"] == entry["data"]
                and r["seed"] == seed
                and r["settings"] == settings(method, seed)
                and r["trainable"] == 3686400
                and r["rows"] == 1840
                and len(h) == r["steps"] == 115
                and type(r["seconds"]) is int
                and r["seconds"] > 0,
                "Wrong adapter or configuration",
            )
            require(
                all(
                    math.isfinite(loss) and loss >= 0 and lr == 4e-5 and type(batches) is int
                    for loss, lr, batches in h
                )
                and r["initial_loss"] == h[0][0]
                and r["final_loss"] == h[-1][0]
                and [row[2] for row in h] == entry["packed"][str(seed)]
                and r["micro_batches"] == sum(row[2] for row in h),
                "Incorrect update history",
            )
            adapters.add(r["weights"])
            seconds += r["seconds"]
    require(
        len(adapters) == 12 and not adapters & {v["weights"] for v in prior.values()},
        "Unexpected copied weights",
    )
    return dict(fits=len(adapters), seconds=seconds, steps=115 * len(adapters))


# One state for the shared bare-model failure panel, then a four-character
# record per policy. Lowercase retry outcomes denote unchanged submissions.
def unpack(state):
    require(state in "PIETHU" and len(state) == 1, "Unknown attempt")
    return [
        1,
        int(state == "P"),
        int(state in "ET"),
        int(state in "HU"),
        int(state == "T"),
        int(state == "U"),
    ]


def cell(first, retry):
    fields = unpack(first)
    require(
        retry in "-WTwtPp" and len(retry) == 1 and (retry != "-") == bool(fields[2]),
        "Mismatched retry",
    )
    return [*fields, int(retry.upper() == "P"), int(retry.islower()), int(retry.upper() == "T")]


def decode(row):
    require(isinstance(row, str) and len(row) == 37, "Expected nine aligned attempts")
    base = row[0]
    unpack(base)
    result = {}
    for i, k in enumerate(ORDER):
        first, shape, own, fixed = row[1 + i * 4 : 5 + i * 4]
        require(shape in "XFN" and (first != "I" or shape == "X"), "Impossible syntax indicators")
        result[k] = cell(first, own), cell(base, fixed), shape
    return result


def export(table):
    require(
        table["order"] == list(ORDER) and len(table["contests"]) == 144,
        "Expected 144 source contests",
    )
    counts = {key: Counter() for key in ORDER}
    wins = {a + "-" + b: {k: [0, 0, 0] for k in MEASURES} for a, b in COMPARISONS}
    by_seed = {
        key: {str(s): {metric: [0, 0, 0] for metric in values} for s in SEEDS}
        for key, values in wins.items()
    }
    changed = {pair: Counter() for pair in wins}
    blocks = []
    keys = sorted(k + "/" + name for name in ORDER for k in (name, "base"))
    require(sum(len(b) for b in table["contests"]) == 176, "Unexpected task denominator")
    for group in table["contests"]:
        require(
            isinstance(group, list) and group and sorted(group) == group,
            "Incomplete or unsorted group",
        )
        total = {k: [0] * 9 for k in keys}
        for row in group:
            records = decode(row)
            flags = {}
            for k, (own, fixed, shape) in records.items():
                for name, values in ((k, own), ("base", fixed)):
                    pair = name + "/" + k
                    total[pair] = [a + b for a, b in zip(total[pair], values)]
                flags[k] = dict(
                    first=own[1],
                    final=own[1] + own[6],
                    fixed=fixed[6],
                    first_timeouts=own[4] + own[5],
                    fixed_copies=fixed[7],
                    fixed_timeouts=fixed[8],
                )
                counts[k].update(
                    dict(
                        tasks=1,
                        function=int(shape == "F"),
                        unparsed=int(shape == "X"),
                        first_function=own[1] * int(shape == "F"),
                        fixed_n=fixed[2],
                        **flags[k],
                    )
                )
            for a, b in COMPARISONS:
                tag = a + "-" + b
                for metric, value in wins[tag].items():
                    total_change = 0
                    if metric.startswith("fixed") and not unpack(row[0])[2]:
                        continue
                    for seed in SEEDS:
                        delta = flags[a + str(seed)][metric] - flags[b + str(seed)][metric]
                        bucket = {1: 0, -1: 1, 0: 2}[delta]
                        value[bucket] += 1
                        by_seed[tag][str(seed)][metric][bucket] += 1
                        total_change += delta
                    changed[tag][metric + "_up"] += int(total_change > 0)
                    changed[tag][metric + "_down"] += int(total_change < 0)
                    changed[tag][metric + "_tie"] += int(total_change == 0)
        blocks.append([total[key] for key in keys])
    projected = dict(
        cells=keys, contests=sorted(blocks), fields=matrix.FIELDS, split="dev", version=1
    )
    matrix.totals(projected)
    require(
        all(c["tasks"] == 176 and c["fixed_n"] == 149 for c in counts.values()),
        "Incorrect fixed or full denominator",
    )
    return projected, dict(
        runs={k: dict(q) for k, q in counts.items()},
        changes=wins,
        task_changes={k: dict(q) for k, q in changed.items()},
        per_seed=by_seed,
    )


def decision(contrasts):
    """Apply the planned RPO rule to both controls without rounding the intervals."""
    comparisons = [contrasts[k] for k in ("edited-observed", "edited-original")]
    first = [row["ci95_pp"]["first"][0] > 0 for row in comparisons]
    no_loss = all(row["delta_pp"][k] >= 0 for row in comparisons for k in ("final", "fixed"))
    return dict(
        primary_supported=first[0],
        first_over_both=all(first),
        final_and_fixed_no_observed_loss=no_loss,
        all_criteria=all(first) and no_loss,
    )


def verify(root=ROOT):
    fits = training(root)
    old = read(root / "results/positive/matrix.json")
    obj = {}
    for method in OBJECTIVES:
        direct = root / "results/mutations" / method
        projection, obj[method] = export(read(direct / "transitions.json"))
        require(projection == read(direct / "matrix.json"), "Changed paired task outcomes")
        labels = [k for k in projection["cells"] if k.split("/")[1].startswith("original")]

        def take(key, data, labels=labels):
            sel = [data["cells"].index(k.replace("original", key)) for k in labels]
            return sorted([[v[i] for i in sel] for v in data["contests"]])

        require(take("original", projection) == take(method, old), "Changed P6 control")
        reconcile(obj[method], read(direct / "paired-seeds.json"))
    changes = read(root / "results/mutations/verified.json")["replacements"]["changed"]
    return dict(training=fits, methods=obj, changed=changes)


def reconcile(report, evidence):
    """Compare gains and losses, including changes which cancel within a contest."""
    key = "edited-observed"
    by_seed = report["per_seed"][key]
    require(
        [row["training_seed"] for row in evidence["runs"]] == list(SEEDS), "Unexpected seed order"
    )
    for row in evidence["runs"]:
        changes = by_seed[str(row["training_seed"])]
        for k in MEASURES:
            won, lost, tied = changes[k]
            require(
                won + lost + tied == (149 if k.startswith("fixed") else 176)
                and won == row["gained"][k]
                and lost == row["lost"][k],
                "Paired changes disagree with task outcomes",
            )
    for k in MEASURES:
        total = report["changes"][key][k]
        require(
            total == [sum(a) for a in zip(*(v[k] for v in by_seed.values()))]
            and total[:2] == [evidence["pooled"][v][k] for v in ("gained", "lost")],
            "Inconsistent pooled changes",
        )


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(verify(), indent=2))
