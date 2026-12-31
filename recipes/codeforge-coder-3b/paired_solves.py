"""Count which solves changed hands between the primary candidate and P1.

Tables contain no problem IDs, text, programs or case data. Rows denote P1,
columns denote the candidate. The three training seeds remain separate.
"""

import argparse
import json
from pathlib import Path

import heldout


def _stage(row, fixed):
    repair = row.get("repair")
    if fixed and repair is None:
        return None
    if repair is not None and repair["status"] == "pass":
        return 1
    if fixed:
        return 0
    return 0 if row["first"]["status"] == "pass" else 2


def pair(before, after, *, fixed=False):
    """Use scored, validated files for one seed. Match records independently of order."""
    n = 2 if fixed else 3
    grid = [[0] * n for _ in range(n)]
    old = {(r["id"], r["trial"]): r for r in before}
    if len(old) != len(before):
        raise ValueError("Repeated baseline attempt")
    for row in after:
        other = old.pop((row["id"], row["trial"]), None)
        if other is None or any(row[k] != other[k] for k in ("split", "problem", "cases_sha256")):
            raise ValueError("Unpaired attempt or test fingerprint")
        a, b = _stage(other, fixed), _stage(row, fixed)
        if fixed and (other["first"] != row["first"] or (a is None) != (b is None)):
            raise ValueError("Different frozen first answer or retry mask")
        if a is not None:
            grid[a][b] += 1
    if old:
        raise ValueError("Candidate is missing attempts")
    return grid


def _validate(grid, expected):
    n = len(expected[0])
    if not isinstance(grid, list) or len(grid) != n:
        raise ValueError("Wrong number of outcome rows")
    for row in grid:
        if (
            not isinstance(row, list)
            or len(row) != n
            or any(type(x) is not int or x < 0 for x in row)
        ):
            raise ValueError("Expected a square table of nonnegative integer counts")
    if [list(map(sum, grid)), list(map(sum, zip(*grid)))] != expected:
        raise ValueError("Paired outcome totals differ from contest counts")


def _changes(cells):
    return {
        "kept": cells[1][1],
        "gained": cells[0][1],
        "lost": cells[1][0],
        "neither": cells[0][0],
    }


def _binary(grid, passed):
    cells = [[0, 0], [0, 0]]
    for i, row in enumerate(grid):
        for j, x in enumerate(row):
            cells[int(i in passed)][int(j in passed)] += x
    return _changes(cells)


def summarize(data, plan, pairs):
    """Check both sets of margins against every seed in the original test matrix."""
    counts, _ = heldout._common_cells(data, plan)
    seeds = heldout.SEEDS
    families = plan["families"]
    main = plan["main"]
    if not isinstance(pairs, dict) or set(pairs) != {str(s) for s in seeds}:
        raise ValueError("Include all three seeds")
    records = {}
    for i, seed in enumerate(seeds):
        entry = pairs[str(seed)]
        if not isinstance(entry, dict) or set(entry) != {"own", "fixed"}:
            raise ValueError("Supply own and fixed outcomes separately")
        models = [families[x][i] for x in ("p1", main)]
        own = [counts[f"{m}/{m}"] for m in models]
        fixed = [counts[f"base/{m}"] for m in models]
        a, b = entry["own"], entry["fixed"]
        _validate(a, [[c["first"], c["repaired"], c["tasks"] - c["final"]] for c in own])
        _validate(b, [[c["eligible"] - c["repaired"], c["repaired"]] for c in fixed])
        records[str(seed)] = dict(
            first=_binary(a, {0}), final=_binary(a, {0, 1}), fixed=_binary(b, {1})
        )
    combined = {}
    for metric in ("first", "final", "fixed"):
        combined[metric] = {
            k: sum(x[metric][k] for x in records.values())
            for k in ("kept", "gained", "lost", "neither")
        }
    return {"candidate": main, "seeds": records, "combined": combined}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=Path(__file__).resolve().parent)
    root = parser.parse_args().recipe
    folder = root / "results" / "external"

    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    plan = read("checkpoints.json")
    heldout.verify_development(root, plan)
    print(json.dumps(summarize(read("matrix.json"), plan, read("paired-solves.json")), indent=2))


if __name__ == "__main__":
    main()
