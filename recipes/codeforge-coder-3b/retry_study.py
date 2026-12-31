"""Compare three retry policies at two temperatures on a single frozen trial per task."""

import argparse
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

POLICIES = ("repair", "rewrite", "resample")
ARMS = [f"{p}-{t}" for t in ("greedy", "sample") for p in POLICIES]
COLUMNS = ["passes", "copies", "timeouts", "output_tokens"]
CONTRASTS = [(1, 0), (2, 0), (4, 3), (5, 3), (3, 0), (4, 1), (5, 2)]


def _model(settings):
    """Match weights, software and generation limits across the two stages."""
    hashes = ("base_files_sha256", "config_sha256", "adapter_sha256", "adapter_config_sha256")
    if not all(k in settings for k in hashes):
        raise ValueError("Incomplete model fingerprints")
    with_adapter = settings["adapter_sha256"] is not None
    if (settings["adapter_config_sha256"] is not None) != with_adapter or any(
        not isinstance(settings[k], str) or not re.fullmatch("[a-f0-9]{64}", settings[k])
        for k in (hashes if with_adapter else hashes[:2])
    ):
        raise ValueError("Invalid model fingerprints")
    keys = (*hashes, "codeforge_version", "dependencies", "device", "dtype", "budget")
    return {k: settings[k] for k in keys}


def _verify_first(predictions, base, initial):
    from replay import combine, decoding_protocol, problems

    from codeforge.io import read_jsonl

    folder = predictions / "first"
    inputs = read_jsonl(predictions / "problems.jsonl")
    settings = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    raw = combine(folder, inputs, "first")
    expected = decoding_protocol(settings, inputs)
    by_id = {r["id"]: r["first"] for r in raw}
    if expected and (initial.get("first_decode") or {}).get("lora") != (
        expected.get("first_decode") or {}
    ).get("lora"):
        raise ValueError("Models differ between first predictions and scored attempts")
    if (
        not expected
        or settings["trials"] != 1
        or not initial.get("first_judge")
        or initial != dict(expected, first_judge=initial["first_judge"])
        or sorted(inputs, key=lambda r: r["id"]) != sorted(problems(base), key=lambda r: r["id"])
        or any(by_id.get(r["id"]) != r["first"]["code"] for r in base)
    ):
        raise ValueError("Scored first attempts do not match the original inputs and predictions")
    return _model(settings)


def export(first, judged, predictions):
    """Check the six predictions and their actual verdicts before dropping private fields."""
    from replay import combine, decoding_protocol

    from codeforge.io import read_jsonl, validate
    from codeforge.metrics import report
    from codeforge.pipeline import eligible
    from codeforge.protocol import first_fingerprint, read_protocol

    base = validate(read_jsonl(first))
    initial = read_protocol(first)
    split = base[0]["split"]
    groups = defaultdict(lambda: [0, 0, 0] + [[0] * len(COLUMNS) for _ in ARMS])
    prompts = []
    for row in base:
        if (
            split not in ("dev", "test")
            or row["split"] != split
            or row["trial"] != 0
            or row.get("repair") is not None
            or not row.get("cases_sha256")
            or not re.fullmatch(r"cf/[0-9]+/[^/]+", row["id"])
        ):
            raise ValueError("Use one frozen first trial per Codeforces problem on dev or test")
        group = groups[row["id"].split("/")[1]]
        group[0] += 1
        group[1] += row["first"]["status"] == "pass"
        if eligible(row["first"]):
            group[2] += 1
            prompts.append(
                {k: row[k] for k in ("id", "trial", "split", "problem")}
                | {k: row["first"][k] for k in ("feedback", "code")}
            )
    if not prompts:
        raise ValueError("No observable failures")
    first_model = _verify_first(predictions, base, initial)
    frozen = first_fingerprint(base)
    original = {r["id"]: r for r in base}
    reference = None
    identity = None
    temperature = None
    for i, arm in enumerate(ARMS):
        policy, schedule = arm.split("-")
        folder = predictions / arm
        settings = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        raw = {r["id"]: r for r in combine(folder, prompts, "repair")}
        expected = decoding_protocol(settings, prompts)
        path = judged / (arm + ".jsonl")
        rows = validate(read_jsonl(path))
        protocol = read_protocol(path)
        if _model(settings) != first_model:
            raise ValueError(f"Models, dependencies or budgets differ between first and {arm}")
        if (
            not expected
            or settings.get("strategy") != policy
            or settings["trials"] != 1
            or protocol.get("strategy") != policy
            or not protocol.get("retry_decode")
            or protocol["retry_decode"] != expected["retry_decode"]
            or protocol.get("conditioned_on") != frozen
            or first_fingerprint(rows) != frozen
            or protocol.get("first_judge") != initial.get("first_judge")
            or protocol.get("retry_judge") != initial.get("first_judge")
            or protocol.get("first_decode") != initial.get("first_decode")
        ):
            raise ValueError(f"{arm} does not match the prediction settings or frozen first trials")
        temp = settings["temperature"]
        if schedule == "sample" and temperature is None:
            temperature = temp
        if (schedule == "greedy" and temp != 0) or (
            schedule == "sample" and (temp <= 0 or temp != temperature)
        ):
            raise ValueError("Expected one greedy and one common positive temperature per policy")
        # Check every setting except the two intended treatments (policy and temperature).
        match = {
            k: v for k, v in settings.items() if k not in ("strategy", "temperature", "schedule")
        }
        if identity is None:
            identity = match, protocol.get("retry_judge")
        if identity != (match, protocol.get("retry_judge")):
            raise ValueError("Models, inputs, budgets, batches, seeds and judge must match")
        if reference is None or i == 3:
            reference = rows, protocol
        report(rows, reference[0], protocols=(protocol, reference[1]), strict=True)
        for r in rows:
            if any(
                r.get(k) != original[r["id"]].get(k) for k in ("split", "problem", "cases_sha256")
            ):
                raise ValueError("Mismatched task or tests")
            if not eligible(r["first"]):
                continue
            predicted = raw.pop(r["id"])
            answer = r.get("repair")
            if (
                not answer
                or predicted["repair"] != answer["code"]
                or r.get("retry_strategy", "repair") != policy
            ):
                raise ValueError("The scored retry differs from the prediction")
            values = groups[r["id"].split("/")[1]][3 + i]
            values[0] += answer["status"] == "pass"
            values[1] += answer["code"].strip() == r["first"]["code"].strip()
            values[2] += answer["status"] == "timeout"
            values[3] += predicted["tokens_out"]
        if raw:
            raise ValueError("Unscored predictions remain")
    return dict(
        version=1,
        split=split,
        budget=identity[0]["budget"],
        temperature=temperature,
        columns=COLUMNS,
        arms=ARMS,
        contests=sorted(groups.values()),
    )


def summarize(data, draws=10000, seed=17):
    """Replay from counts with Python alone. Each draw resamples paired contests."""
    if (
        not isinstance(data, dict)
        or set(data) != {"version", "split", "budget", "temperature", "columns", "arms", "contests"}
        or type(data["version"]) is not int
        or data["version"] != 1
        or data["split"] not in ("dev", "test")
        or data["columns"] != COLUMNS
        or data["arms"] != ARMS
        or type(data["budget"]) is not int
        or not 1 <= data["budget"] <= 4096
        or type(data["temperature"]) not in (int, float)
        or not 0 < data["temperature"] < 1e100
        or not isinstance(data["contests"], list)
        or not data["contests"]
        or not 100 <= draws <= 10000
    ):
        raise ValueError("Invalid retry study format or bootstrap size")
    groups = data["contests"]
    blocks = []
    for row in groups:
        if (
            not isinstance(row, list)
            or len(row) != 3 + len(ARMS)
            or any(type(v) is not int or v < 0 for v in row[:3])
        ):
            raise ValueError("Invalid contest totals")
        n, first, eligible = row[:3]
        if n < 1 or first + eligible > n:
            raise ValueError("Impossible first counts")
        for a in row[3:]:
            if (
                not isinstance(a, list)
                or len(a) != len(COLUMNS)
                or any(type(v) is not int or v < 0 for v in a)
                or a[0] + a[2] > eligible
                or a[1] > eligible
                or not eligible <= a[3] <= eligible * data["budget"]
            ):
                raise ValueError("Invalid retry counts")
        blocks.append((n, eligible, *[a[0] for a in row[3:]]))
    questions, first, eligible = map(sum, zip(*(r[:3] for r in groups)))
    if not eligible:
        raise ValueError("No eligible retries")
    results = {}
    for i, name in enumerate(ARMS):
        stats = dict(zip(COLUMNS, map(sum, zip(*(r[3 + i] for r in groups)))))
        stats["final"] = first + stats["passes"]
        results[name] = stats
    rng = random.Random(seed)
    samples = [[] for _ in CONTRASTS]
    for _ in range(draws):
        n, m, *values = map(sum, zip(*rng.choices(blocks, k=len(blocks))))
        if m:
            for buffer, (a, b) in zip(samples, CONTRASTS):
                buffer.append(100 * (values[a] - values[b]) / m)
    contrasts = {}
    for buffer, (a, b) in zip(samples, CONTRASTS):
        buffer.sort()

        def quantile(values, q):
            z = (len(values) - 1) * q
            i = math.floor(z)
            return values[i] + (z - i) * (values[math.ceil(z)] - values[i])

        gain = results[ARMS[a]]["passes"] - results[ARMS[b]]["passes"]
        contrasts[ARMS[a] + " vs " + ARMS[b]] = dict(
            extra_passes=gain,
            retry_delta_pp=100 * gain / eligible,
            final_delta_pp=100 * gain / questions,
            retry_ci95_pp=[quantile(buffer, q) for q in (0.025, 0.975)]
            if sum(b[1] > 0 for b in blocks) >= 2 and buffer
            else None,
            usable_draws=len(buffer),
        )
    return dict(
        split=data["split"],
        tasks=questions,
        contests=len(groups),
        first=first,
        eligible=eligible,
        draws=draws,
        seed=seed,
        budget=data["budget"],
        temperature=data["temperature"],
        results=results,
        contrasts=contrasts,
    )


def display(data):
    names = {"repair": "Code and feedback", "rewrite": "Feedback only", "resample": "Problem only"}
    lines = [
        f"{data['split'].title()} · {data['tasks']} tasks · {data['first']} first passes · {data['eligible']} retries per policy",
        "",
        "| Retry input | Temperature | Extra passes | Final passes | Repeats | Timeouts | Mean tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, r in data["results"].items():
        policy, t = arm.split("-")
        temp = 0 if t == "greedy" else data["temperature"]
        lines.append(
            f"| {names[policy]} | {temp:g} | {r['passes']} | {r['final']} | {r['copies']} | {r['timeouts']} | {r['output_tokens'] / data['eligible']:.1f} |"
        )
    lines.extend(
        [
            "",
            "| Comparison | Extra passes | Retry change, pp | Paired 95% interval, pp |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for name, c in data["contrasts"].items():
        low_high = c["retry_ci95_pp"]
        bounds = "—" if low_high is None else f"[{low_high[0]:+.2f}, {low_high[1]:+.2f}]"
        lines.append(f"| {name} | {c['extra_passes']:+d} | {c['retry_delta_pp']:+.2f} | {bounds} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--counts", type=Path, help="Anonymous counts from a previous run")
    p.add_argument("--first", type=Path, help="Frozen first judgments")
    p.add_argument(
        "--predictions",
        type=Path,
        help="Directory with problems.jsonl, first/ and six retry folders",
    )
    p.add_argument("--judged", type=Path, help="Directory containing one judged JSONL per arm")
    p.add_argument("--out", type=Path, help="New file for anonymous contest counts")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    files = [a.first, a.predictions, a.judged, a.out]
    if a.counts:
        if any(files):
            p.error("Use --counts alone or provide all four export paths")
        data = json.loads(a.counts.read_text(encoding="utf-8"))
    else:
        if not all(files):
            p.error("Provide --first, --judged, --predictions and --out")
        data = export(a.first, a.judged, a.predictions)
    stats = summarize(data)
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            print(json.dumps(data, separators=(",", ":")), file=f)
    print(json.dumps(stats, indent=2) if a.json else display(stats))


if __name__ == "__main__":
    main()
