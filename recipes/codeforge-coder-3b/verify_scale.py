"""Recompute cross-checkpoint comparisons from anonymous paired contest totals."""

import argparse
import json
import random
from pathlib import Path

from compare import _percentile
from verify_stability import read, require, valid_counts, validate

ROOT = Path(__file__).resolve().parent
META = ("tasks", "fixed_n", "base_first", "base_timeout", "base_public_timeout")
FIELDS = (
    "first",
    "first_timeouts",
    "public_timeouts",
    "eligible",
    "repaired",
    "copies",
    "retry_timeouts",
    "fixed",
    "fixed_copies",
    "fixed_timeouts",
)
METRICS = ("first", "final", "fixed", "first_timeouts")
FAMILIES = ("official", "coder")
OPTIONS = ("base", "sft", "dpo", "rpo", "edits")
SOLVERS = ("solver17", "solver29", "solver43")
CATALOGS = {"external": (416, 367, 285), "dev": (176, 149, 144)}


def design(study):
    if study == "reference7b":
        groups = {x: [x] for x in ("base", "released", "q7")}
        groups["solver"] = list(SOLVERS)
        contrasts = [(x, "q7") for x in ("base", "released", "solver")]
    elif study == "modern":
        groups = {tag + "_" + x: [tag + "_" + x] for tag in FAMILIES for x in OPTIONS}
        contrasts = [("coder_base", "official_base")]
        for family in FAMILIES:
            contrasts.extend(
                (family + "_" + a, family + "_" + b)
                for a, b in (
                    ("sft", "base"),
                    ("dpo", "sft"),
                    ("rpo", "dpo"),
                    ("edits", "dpo"),
                    ("edits", "rpo"),
                )
            )
    else:
        raise ValueError("Unknown comparison")
    return groups, contrasts


def verify_row(values, n, fixed):
    require(
        len(values) == len(FIELDS) and all(type(v) is int and v >= 0 for v in values),
        "Invalid total",
    )
    r = dict(zip(FIELDS, values))
    r["final"] = r["first"] + r["repaired"]
    require(
        r["eligible"] + r["first"] <= n
        and r["first_timeouts"] + r["first"] <= n
        and r["public_timeouts"] <= min(r["eligible"], r["first_timeouts"])
        and r["first_timeouts"] - r["public_timeouts"] <= n - r["eligible"] - r["first"]
        and max(r["repaired"] + r["retry_timeouts"], r["copies"]) <= r["eligible"]
        and max(r["fixed"] + r["fixed_timeouts"], r["fixed_copies"]) <= fixed,
        "Incompatible pass and timeout counts",
    )
    return r


def summarize(data, draws=10000, seed=17):
    groups, contrasts = design(data["study"])
    singles = [(a, b) for a, b in contrasts if len(groups[a]) == len(groups[b]) == 1]
    names = [v for values in groups.values() for v in values]
    expected, errors, blocks = CATALOGS[data["split"]]
    require(data["study"] != "modern" or data["split"] == "dev", "Development study only")
    require(
        data["models"] == names
        and data["fields"] == list(FIELDS)
        and data["meta"] == list(META)
        and data["metrics"] == list(METRICS)
        and data["pairs"] == [list(p) for p in singles]
        and len(data["contests"]) == blocks,
        "Wrong systems or blocks",
    )
    runs = {k: dict.fromkeys(FIELDS + ("final",), 0) for k in names}
    common = dict.fromkeys(META, 0)
    columns = {(a, b, k): [] for a, b in contrasts for k in METRICS}
    wins = {(a, b, k): [0, 0] for a, b in singles for k in METRICS}
    sizes = []
    for header, values, changes in data["contests"]:
        require(
            len(header) == len(META) and all(type(x) is int and x >= 0 for x in header),
            "Invalid contest",
        )
        n, f, bfirst, bslow, bpublic = header
        require(
            n > 0
            and bfirst + f <= n
            and bpublic <= min(f, bslow)
            and bslow - bpublic <= n - f - bfirst
            and len(values) == len(names)
            and len(changes) == len(singles),
            "Wrong denominator",
        )
        sizes.append((n, f))
        for k, v in zip(META, header):
            common[k] += v
        rows = {name: verify_row(item, n, f) for name, item in zip(names, values)}
        if data["study"] == "reference7b":
            base = rows["base"]
            require(
                [base[k] for k in ("eligible", "first", "first_timeouts", "public_timeouts")]
                == header[1:]
                and all(
                    base[a] == base[b]
                    for a, b in (
                        ("fixed", "repaired"),
                        ("fixed_copies", "copies"),
                        ("fixed_timeouts", "retry_timeouts"),
                    )
                ),
                "Bare 3B mismatch",
            )
        for name, row in rows.items():
            for k, v in row.items():
                runs[name][k] += v
        for (a, b), left_only in zip(singles, changes):
            require(len(left_only) == len(METRICS), "Missing paired changes")
            for k, up in zip(METRICS, left_only):
                require(type(up) is int, "Expected integer transitions")
                down = up - rows[a][k] + rows[b][k]
                limit = f if k == "fixed" else n
                require(
                    0 <= up <= rows[a][k] and 0 <= down <= rows[b][k] and up + rows[b][k] <= limit,
                    "Impossible transitions",
                )
                wins[a, b, k][0] += up
                wins[a, b, k][1] += down
        for (a, b, k), column in columns.items():
            left = sum(rows[x][k] for x in groups[a])
            right = sum(rows[x][k] for x in groups[b])
            column.append(left * len(groups[b]) - right * len(groups[a]))
    require((common["tasks"], common["fixed_n"]) == (expected, errors), "Catalog mismatch")
    rng = random.Random(seed)
    samples = {key: [] for key in columns}
    for _ in range(draws):
        indexes = rng.choices(range(blocks), k=blocks)
        n = sum(sizes[i][0] for i in indexes)
        f = sum(sizes[i][1] for i in indexes)
        for (a, b, k), col in columns.items():
            den = (f if k == "fixed" else n) * len(groups[a]) * len(groups[b])
            if den:
                samples[a, b, k].append(100 * sum(map(col.__getitem__, indexes)) / den)
    deltas = {}
    for (a, b, k), col in columns.items():
        den = (errors if k == "fixed" else expected) * len(groups[a]) * len(groups[b])
        series = sorted(samples[a, b, k])
        require(len(series) == draws, "Empty resampled comparison")
        item = dict(
            delta_pp=100 * sum(col) / den, ci95_pp=[_percentile(series, q) for q in (0.025, 0.975)]
        )
        if (a, b, k) in wins:
            item["left_only"], item["right_only"] = wins[a, b, k]
        deltas.setdefault(a + "-" + b, {})[k] = item
    return dict(
        catalog=common, runs=runs, contrasts=deltas, draws=draws, seed=seed, contests=blocks
    )


def recheck(summary, records, labels):
    base = summary["catalog"]
    counts = {}
    for name, prefix in labels.items():
        row = summary["runs"][name]
        counts[prefix + "-own"] = dict(row, tasks=base["tasks"])
        counts[prefix + "-fixed"] = dict(
            tasks=base["tasks"],
            first=base["base_first"],
            first_timeouts=base["base_timeout"],
            public_timeouts=base["base_public_timeout"],
            repaired=row["fixed"],
            eligible=base["fixed_n"],
            retry_timeouts=row["fixed_timeouts"],
            final=base["base_first"] + row["fixed"],
        )
    return validate(records, counts)


def check_cost(cost, summary, models, track_tokens=False):
    require(set(cost) == set(models), "Missing job costs")
    for model in models:
        phases = cost[model]
        require(set(phases) == {"first", "own", "fixed"}, "Missing generation phase")
        for phase in phases:
            r = phases[phase]
            n = {
                "first": summary["catalog"]["tasks"],
                "own": summary["runs"][model]["eligible"],
                "fixed": summary["catalog"]["fixed_n"],
            }[phase]
            require(valid_counts(r) and r["requests"] == n and r["seconds"] > 0, "Missing jobs")
            if track_tokens:
                require(n <= r["tokens"] <= 768 * n, "Incorrect token budget")


def verify(root, study, split):
    folder = root / "results" / study
    data = read(folder / (split + "-counts.json"))
    require(data["study"] == study and data["split"] == split, "Wrong study")
    proof = summarize(data)
    require(read(folder / (split + "-summary.json")) == proof, "Recomputed results differ")
    if study == "reference7b":
        labels = {"q7": "ref7ext" if split == "external" else "ref7dev"}
    else:
        labels = {
            m: "m35" + m.replace("_", "") + ("v17" if m.split("_")[1] in OPTIONS[2:] else "17")
            for m in proof["runs"]
        }
    stability = read(folder / (split + "-stability.json"))
    checks = recheck(proof, stability, labels)
    cost = read(folder / (split + "-costs.json"))
    check_cost(cost, proof, labels, study == "reference7b")
    if study == "reference7b":
        all_jobs = read(folder / (split + "-generation.json"))
        check_cost(all_jobs, proof, proof["runs"], True)
        require(
            all_jobs["q7"] == cost["q7"] and all_jobs["base"]["own"] == all_jobs["base"]["fixed"],
            "Mismatched job accounting",
        )
        cost = all_jobs
    return dict(summary=proof, checks=checks, costs=cost)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=("reference7b", "modern"))
    args = p.parse_args()
    for part in CATALOGS if args.study == "reference7b" else ["dev"]:
        print(json.dumps(verify(ROOT, args.study, part), indent=2))
