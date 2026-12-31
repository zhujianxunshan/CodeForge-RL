"""Replay an independent comparison with all seeds retained in paired contest draws."""

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import matrix
from compare import _percentile

SEEDS = (17, 29, 43)
CONTROLS = ("base", "grpo", "released")
FAMILIES = ("p1", "p2", "p3", "p4")
METRICS = ("first", "final", "first_timeouts", "fixed", "fixed_copies", "fixed_timeouts")
TRANSFER = ("apps", "taco")


STUDIES = {
    "p1": ("preferences", ("dpo", "rpo", "simpo")),
    "p2": ("conditioning", ("dpo", "mixed", "public")),
    "p3": ("anchor", ("solver", "mixed", "anchor")),
    "p4": ("expansion", ("replay", "copy", "observed")),
}


def _projection(data, names, *, first_only=False):
    """Sort common contest projections together. Row order depends on all columns."""
    indexes = [data["cells"].index(k) for k in names]
    stop = 6 if first_only else len(matrix.FIELDS)
    return sorted([[block[i][:stop] for i in indexes] for block in data["contests"]])


def select_development(studies):
    """Derive all families, tie breaks and the single demo from dev counts alone."""
    if set(studies) != set(STUDIES):
        raise ValueError("Expected all four development studies")
    ranks, winners, examples = {}, {}, {}
    common = None
    for study, (_, arms) in STUDIES.items():
        data = studies[study]
        counts = matrix.totals(data)
        if study == "p4" and len(counts) == 2 * len(SEEDS):
            arms = ("replay",)
        expected = {
            solver + "/" + name
            for a in arms
            for name in [a + str(seed) for seed in SEEDS]
            for solver in (name, "base")
        }
        if data["split"] != "dev" or set(counts) != expected:
            raise ValueError(f"{study} requires the full development grid")
        fixed = _projection(data, ["base/" + arms[0] + str(SEEDS[0])], first_only=True)
        if common is None:
            common = fixed
        elif common != fixed:
            raise ValueError("Development contests or frozen first counts changed")

        def key(row):
            return [-row["final"], -row["first"], row["first_timeouts"]]

        scores = {
            model: key(counts[f"{model}/{model}"])
            for arm in arms
            for model in [arm + str(seed) for seed in SEEDS]
        }
        totals = {
            arm: list(map(sum, zip(*(scores[arm + str(seed)] for seed in SEEDS)))) for arm in arms
        }
        # min is stable. The declared arm order and ascending seeds resolve exact ties.
        winner = min(arms, key=totals.__getitem__)
        ranks[study] = totals[winner]
        names = [winner + str(seed) for seed in SEEDS]
        prefix = study if study in ("p3", "p4") else ""
        winners[study] = [prefix + name for name in names]
        examples[study] = prefix + min(names, key=scores.__getitem__)
    shared = sorted(
        s + "/" + name for name in ["dpo" + str(seed) for seed in SEEDS] for s in (name, "base")
    )
    if _projection(studies["p1"], shared) != _projection(studies["p2"], shared):
        raise ValueError("P1 and P2 must reuse the same DPO contest counts")
    main = min(("p3", "p4"), key=ranks.__getitem__)
    return dict(families=winners, main=main, demo=examples[main], rank=ranks)


def verify_development(root, plan):
    """Check the numeric selection and protocol bytes before opening the test matrix."""
    root = Path(root)
    studies = {
        study: json.loads(
            (root / "results" / directory / "matrix.json").read_text(encoding="utf-8")
        )
        for study, (directory, _) in STUDIES.items()
    }
    choice = select_development(studies)
    if any(plan.get(k) != v for k, v in choice.items()):
        raise ValueError("Locked decision differs from recomputed development selection")
    documents = [k for k, _ in STUDIES.values()] + ["heldout", "stability-plan"]
    fingerprints = {
        name: hashlib.sha256((root / "protocols" / (name + ".md")).read_bytes()).hexdigest()
        for name in documents
    }
    if plan.get("protocols") != fingerprints:
        raise ValueError("Protocol digest mismatch")
    for data in studies.values():
        reference = matrix.totals(data)[
            "base/" + next(k.split("/")[1] for k in data["cells"] if k.startswith("base/"))
        ]
        if (reference["tasks"], reference["eligible"], len(data["contests"])) != (176, 149, 144):
            raise ValueError("Expected 176 dev tasks, 149 public failures and 144 contests")
    return choice


def _groups(plan):
    """A repeated policy can contribute to two studies, but is never run twice."""
    if not isinstance(plan, dict) or not isinstance(plan.get("families"), dict):
        raise ValueError("Expected a checkpoint selection")
    families = plan["families"]
    if set(families) != set(FAMILIES) or plan.get("main") not in ("p3", "p4"):
        raise ValueError("Specify four studies and one preselected clean family")
    allowed = {
        "p1": {"dpo", "rpo", "simpo"},
        "p2": {"dpo", "mixed", "public"},
        "p3": {"p3solver", "p3mixed", "p3anchor"},
        "p4": {"p4replay", "p4copy", "p4observed"},
    }
    for key, items in families.items():
        if not any(items == [name + str(s) for s in SEEDS] for name in allowed[key]):
            raise ValueError("Each family must include all three seeds in order")
    if plan.get("demo") not in families[plan["main"]]:
        raise ValueError("The demo must belong to the preselected family")
    result = {name: [name] for name in CONTROLS}
    result.update({k: families[k] for k in FAMILIES})
    return result


def _models(groups):
    return sorted({m for names in groups.values() for m in names})


def _validate_draws(draws, seed):
    if type(draws) is not int or not 100 <= draws <= 10000 or type(seed) is not int:
        raise ValueError("Use an integer seed and 100 to 10000 paired draws")


def _common_cells(data, plan):
    groups = _groups(plan)
    models = _models(groups)
    counts = matrix.totals(data)
    needed = {f"{s}/{m}" for m in models for s in (m, "base")} | {"grpo/released"}
    if data["split"] != "test" or set(counts) != needed:
        raise ValueError(
            "Need the complete test grid with controls, frozen failures and stage switch"
        )
    columns = {key: i for i, key in enumerate(data["cells"])}
    pairs = {k: [(m, m) for m in members] for k, members in groups.items()}
    pairs["switch"] = [("grpo", "released")]
    positions = {
        name: [(columns[s + "/" + m], columns["base/" + m]) for s, m in members]
        for name, members in pairs.items()
    }
    return counts, positions


def _aggregate(block, indices):
    # Multiply single-checkpoint controls by three. This only puts all sums
    # on the same scale, and does not add observations or independent seeds.
    scale = len(SEEDS) // len(indices)
    values = [0] * len(METRICS)
    for own, base in indices:
        x = block[own]
        locked = block[base]
        for i, n in enumerate([x[1], x[1] + x[6], x[4] + x[5], locked[6], locked[7], locked[8]]):
            values[i] += n * scale
    return values


def _bounds(values):
    values.sort()
    return [_percentile(values, q) for q in (0.025, 0.975)]


def _rates(row):
    n, errors, *counts = row
    return {
        key: 100 * x / (errors if key.startswith("fixed") else n)
        for key, x in zip(METRICS, counts)
        if errors or not key.startswith("fixed")
    }


def _contrast(blocks, candidate, reference, draws, seed):
    # Compute deltas within each paired contest. Never treat a single seed
    # or a model's own public failures as independent bootstrap observations.
    rows = [
        (n, e, *(x - y for x, y in zip(block[candidate], block[reference])))
        for n, e, block in blocks
    ]
    result = _rates(list(map(sum, zip(*rows))))
    values = defaultdict(list)
    rng = random.Random(seed)
    for _ in range(draws):
        sample = rng.choices(rows, k=len(rows))
        for key, value in _rates(list(map(sum, zip(*sample)))).items():
            values[key].append(value)
    intervals = {}
    for key, series in values.items():
        units = sum(r[1] > 0 for r in rows) if key.startswith("fixed") else len(rows)
        if units >= 2:
            intervals[key] = _bounds(series)
    return dict(
        delta_pp=result, ci95_pp=intervals, usable_draws={k: len(v) for k, v in values.items()}
    )


def summarize(data, plan, draws=10000, seed=17):
    """Primary contrast is fixed by the selection file, independently of the test matrix."""
    _validate_draws(draws, seed)
    counts, positions = _common_cells(data, plan)
    main = plan["main"]
    base = data["cells"].index("base/base")
    blocks = [
        (
            r[0][0] * len(SEEDS),
            r[base][2] * len(SEEDS),
            {name: _aggregate(r, pairs) for name, pairs in positions.items()},
        )
        for r in data["contests"]
    ]
    points = {}
    for key in positions:
        points[key] = _rates(list(map(sum, zip(*[(n, e, *x[key]) for n, e, x in blocks]))))
    comparisons = {
        main + "-" + other: _contrast(blocks, main, other, draws, seed)
        for other in positions
        if other != main
    }
    primary = main + "-p1"
    delta = comparisons[primary]["delta_pp"]
    interval = comparisons[primary]["ci95_pp"].get("final")
    return dict(
        tasks=counts["base/base"]["tasks"],
        fixed_eligible=counts["base/base"]["eligible"],
        contests=len(blocks),
        draws=draws,
        seed=seed,
        primary=primary,
        selected_demo=plan["demo"],
        primary_positive_interval=bool(interval and interval[0] > 0),
        both_skill_point_estimates=(
            delta["final"] > 0
            and delta.get("fixed", 0) > 0
            and delta["first"] >= 0
            and delta["first_timeouts"] <= 0
        ),
        runs=counts,
        mean_percent=points,
        contrasts=comparisons,
    )


def export_transfer(files, plan):
    """Export per-source anonymous cluster counts from exactly one first answer per task."""
    from codeforge.io import read_jsonl, validate
    from codeforge.metrics import report
    from codeforge.protocol import read_protocol

    models = _models(_groups(plan))
    if sorted(files) != models:
        raise ValueError("One transfer run per distinct policy")
    combined = {source: defaultdict(list) for source in TRANSFER}
    reference = None
    for model in models:
        fn = files[model]
        rows = validate(read_jsonl(fn))
        meta = read_protocol(fn)
        if reference is None:
            reference = rows, meta
        report(rows, reference[0], protocols=(meta, reference[1]), strict=True)
        cells = defaultdict(lambda: [0, 0, 0])
        for row in rows:
            match = re.fullmatch(r"(apps|taco)/([0-9]+)/[0-9]+", row["id"])
            if (
                not match
                or row["split"] != "test"
                or row["trial"]
                or row.get("repair")
                or row["first"]["feedback"]
            ):
                raise ValueError("Use one sealed first-only transfer file per policy")
            values = cells[match[1], match[2]]
            values[0] += 1
            values[1] += row["first"]["status"] == "pass"
            values[2] += row["first"]["status"] == "timeout"
        for (source, cluster), values in cells.items():
            combined[source][cluster].append(values)
    return dict(
        version=1,
        models=models,
        fields=["tasks", "passes", "timeouts"],
        blocks={s: sorted(v.values()) for s, v in combined.items()},
    )


def transfer(data, plan, draws=10000, seed=17):
    """Keep the two historical transfer subsets separate from each other and the main test."""
    _validate_draws(draws, seed)
    groups = _groups(plan)
    models = _models(groups)
    if (
        not isinstance(data, dict)
        or set(data) != {"version", "models", "fields", "blocks"}
        or type(data["version"]) is not int
        or data["version"] != 1
        or data["models"] != models
        or data["fields"] != ["tasks", "passes", "timeouts"]
        or not isinstance(data["blocks"], dict)
        or set(data["blocks"]) != set(TRANSFER)
    ):
        raise ValueError("Unexpected transfer summary or policy list")
    positions = {name: [models.index(m) for m in members] for name, members in groups.items()}
    results = {}
    for source in TRANSFER:
        blocks = data["blocks"][source]
        if not isinstance(blocks, list) or not blocks:
            raise ValueError("Missing transfer source")
        for block in blocks:
            if not isinstance(block, list) or len(block) != len(models):
                raise ValueError("Unpaired transfer block")
            for item in block:
                if (
                    not isinstance(item, list)
                    or len(item) != 3
                    or not all(type(x) is int and x >= 0 for x in item)
                    or item[0] < 1
                    or item[0] != block[0][0]
                    or item[1] + item[2] > item[0]
                ):
                    raise ValueError("Invalid transfer count")
        n = sum(b[0][0] for b in blocks)
        records = {
            m: dict(passes=sum(b[i][1] for b in blocks), timeouts=sum(b[i][2] for b in blocks))
            for i, m in enumerate(models)
        }
        summaries = {}
        for name, ids in positions.items():
            cells = [(b[0][0] * len(ids), sum(b[i][1] for i in ids)) for b in blocks]
            fraction = 100 * sum(v for _, v in cells) / (len(ids) * n)
            samples = []
            if len(blocks) >= 2:
                rng = random.Random(seed)
                for _ in range(draws):
                    den, num = map(sum, zip(*rng.choices(cells, k=len(cells))))
                    samples.append(100 * num / den)
            summaries[name] = dict(
                mean_percent=fraction, ci95_percent=_bounds(samples) if samples else None
            )
        results[source] = dict(
            tasks=n, clusters=len(blocks), seed=seed, draws=draws, runs=records, first=summaries
        )
    return results


def display(summary, secondary=None):
    lines = [
        f"{summary['tasks']} problems in {summary['contests']} contests, {summary['fixed_eligible']} frozen base failures.",
        "",
        "| System | First % | Final % | First timeouts % | Fixed recovery % | Fixed copies % |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, stats in summary["mean_percent"].items():
        line = " | ".join(f"{stats[k]:.2f}" if k in stats else "—" for k in METRICS[:-1])
        lines.append(f"| {label} | {line} |")
    lines.extend(
        [
            "",
            "| Difference in final pass rate | pp | 95% paired interval |",
            "| --- | ---: | ---: |",
        ]
    )
    for label, rec in summary["contrasts"].items():
        ci = rec["ci95_pp"].get("final")
        bounds = f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "—"
        role = " (primary)" if label == summary["primary"] else ""
        lines.append(f"| {label}{role} | {rec['delta_pp']['final']:.2f} | {bounds} |")
    if secondary:
        for source, facts in secondary.items():
            lines.extend(
                [
                    "",
                    f"Exploratory {source.upper()} first answers on {facts['tasks']} tasks in {facts['clusters']} clusters.",
                    "",
                    "| System | First % | Descriptive 95% interval |",
                    "| --- | ---: | ---: |",
                ]
            )
            for label, rec in facts["first"].items():
                ci = rec["ci95_percent"]
                bounds = f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "—"
                lines.append(f"| {label} | {rec['mean_percent']:.2f} | {bounds} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--verify-dev",
        type=Path,
        metavar="RECIPE_DIR",
        help="Check the frozen selection against all four dev grids and the original protocol files",
    )
    p.add_argument("--counts", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--transfer", type=Path)
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--json", action="store_true")
    opt = p.parse_args()

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    plan = read(opt.selection)
    if opt.verify_dev:
        verify_development(opt.verify_dev, plan)
    result = summarize(read(opt.counts), plan, opt.draws, opt.seed)
    secondary = transfer(read(opt.transfer), plan, opt.draws, opt.seed) if opt.transfer else None
    if opt.json:
        print(json.dumps({"independent": result, "transfer": secondary}, indent=2, allow_nan=False))
    else:
        print(display(result, secondary))


if __name__ == "__main__":
    main()
