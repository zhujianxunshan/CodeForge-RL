"""Check extraction counts separately from the outcome of the frozen judge."""

import json
from pathlib import Path

from verify_breadth import digest, sha
from verify_scale import FAMILIES, OPTIONS
from verify_stability import read, require, valid_counts

ROOT = Path(__file__).resolve().parent
COMMIT = "fcd2ce591295bc78900da02231f6f8cc349b38da"
PLAN = "5d273f0e06baa8438ecd90a42c70398ed9484dc7e92d015bdd6ac2692312fa01"
N = 176
BUDGET = 768


def profile(row):
    require(
        valid_counts({k: row[k] for k in ("n", "invalid", "parse_errors", "parsed", "functions")})
        and row["n"] == N
        and row["invalid"] + row["parsed"] + row["parse_errors"] == N
        and row["functions"] <= row["parsed"],
        "Inconsistent extraction counts",
    )
    median = row["median_characters"]
    n = N - row["invalid"]
    require(
        (not n and median is None)
        or (
            n > 0
            and type(median) in (float, int)
            and 1 <= median <= 131072
            and (median * (2 if n % 2 == 0 else 1)) % 1 == 0
        ),
        "Unexpected program length",
    )


def token_count(stops, value):
    n = sum(stops.values())
    low = n + (BUDGET - 1) * stops.get("limit", 0)
    high = n * BUDGET - stops.get("other", 0)
    require(type(value) is int and low <= value <= high, "Token use outside permitted bounds")


def policy(obj):
    a, b = obj["primary"], obj["repeat"]
    for x in (a, b):
        profile(x)
    n = obj["exact"]
    common = obj["both_invalid"]
    require(
        digest(a["outputs"])
        and digest(obj["outputs"])
        and (a["outputs"] == obj["outputs"]) == (n == N)
        and valid_counts(
            {k: obj[k] for k in ("exact", "both_invalid", "lost", "gained", "reused", "seconds")}
        )
        and 0 < obj["seconds"] < 7200
        and obj["reused"] <= N
        and a["invalid"] == common + obj["gained"]
        and b["invalid"] == common + obj["lost"]
        and common <= n <= N - obj["lost"] - obj["gained"],
        "Inconsistent paired extraction outcomes",
    )
    if n == N:
        require(
            dict(b, outputs=obj["outputs"]) == a, "Same programs must have the same shape counts"
        )
    diag = obj["diagnostics"]
    seen = diag["stops"]
    invalid = diag["invalid_by_stop"]
    require(
        valid_counts(seen)
        and valid_counts(invalid)
        and set(invalid) <= set(seen) <= {"fence", "eos", "limit", "other"}
        and all(v > 0 and v >= invalid.get(k, 0) for k, v in seen.items())
        and sum(seen.values()) == N
        and sum(invalid.values()) == b["invalid"]
        and all(v > 0 for v in invalid.values())
        and all(seen.get(k, 0) == invalid.get(k, 0) for k in ("eos", "limit", "other")),
        "Unexpected stop counts for direct code",
    )
    token_count(seen, diag["output_tokens"])
    token_count(invalid, diag["invalid_tokens"])
    token_count(
        {k: v - invalid.get(k, 0) for k, v in seen.items()},
        diag["output_tokens"] - diag["invalid_tokens"],
    )


def verify(root=ROOT):
    folder = root / "results/modern"
    study = read(folder / "stop-counts.json")
    require(
        study["commit"] == COMMIT
        and study["plan"] == PLAN == sha(folder / "stops.md")
        and set(study["models"]) == {a + "_" + m for a in FAMILIES for m in OPTIONS}
        and study["seed"] == 71251,
        "Unexpected stop diagnostic design",
    )
    for obj in study["models"].values():
        policy(obj)
    return study["models"]


def align(records, summary):
    require(set(records) == set(summary["runs"]), "Missing model records")
    for name, entry in records.items():
        scores = summary["runs"][name]
        require(
            scores["first"] + scores["eligible"] + entry["primary"]["invalid"] <= N,
            "Invalid outputs cannot trigger a retry",
        )


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(verify(), indent=2))
