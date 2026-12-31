"""Stage training programs for the isolated judge. No submission runs at import time."""

import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .import_data import _get, _json, _rows
from .io import digest, dump, iter_jsonl, load_tasks
from .pipeline import identity
from .protocol import sidecar


def add_arguments(parser):
    parser.add_argument("--tasks", type=Path, required=True, help="Checked task catalog")
    parser.add_argument(
        "--input",
        action="append",
        type=Path,
        required=True,
        help="Records with supplied solutions. Repeat for shards",
    )
    parser.add_argument("--id-field", default="id", help="Task ID path")
    parser.add_argument("--problem-field", default="problem", help="Problem statement path")
    parser.add_argument("--code-field", default="solution", help="Python source or list of sources")
    parser.add_argument(
        "--attempts", type=Path, help="Optional raw first answers from generate --split train"
    )
    parser.add_argument(
        "--csv-array",
        action="store_true",
        help="Decode the CSV solution cell as a JSON array of strings",
    )
    parser.add_argument("--out", type=Path, required=True, help="New raw candidate JSONL for judge")


def _solutions(value, csv_array):
    if csv_array:
        value = _json(value) if isinstance(value, str) else value
        if not isinstance(value, list):
            raise ValueError("Expected a JSON array in the CSV solution field")
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError("Expected Python source, an array of source strings or null")
    return value


def run(args):
    """Append distinct candidates after any raw first answers. Preserve existing trial IDs."""
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f"Output already exists: {args.out}")
    if sidecar(args.out).exists() or sidecar(args.out).is_symlink():
        raise FileExistsError("Output has pre-existing generation metadata")
    paths = args.id_field, args.problem_field, args.code_field
    if len(set(paths)) != 3 or any(not key.strip() for path in paths for key in path.split(".")):
        raise ValueError("Specify three distinct, nonempty field paths")
    catalog = {t["id"]: identity(t, 0) for t in load_tasks(args.tasks)}
    counts = Counter(attempts=0, imported=0, duplicates=0, blank=0, excluded_rows=0)
    trials = set()
    seen = set()
    next_trial = Counter()

    def records():
        if args.attempts:
            for i, r in enumerate(iter_jsonl(args.attempts), 1):
                name = r.get("id")
                task = catalog.get(name) if isinstance(name, str) else None
                trial = r.get("trial")
                if (
                    not task
                    or task["split"] != "train"
                    or type(trial) is not int
                    or trial < 0
                    or (name, trial) in trials
                ):
                    raise ValueError(f"Attempt {i} requires a unique training trial")
                row = identity(task, trial)
                if (
                    any(r.get(k) != v for k, v in row.items())
                    or not isinstance(r.get("first"), str)
                    or r.get("repair") is not None
                    or "retry_strategy" in r
                ):
                    raise ValueError(
                        f"Attempt {i} requires a raw first answer matching the catalog"
                    )
                trials.add((name, trial))
                next_trial[name] = max(next_trial[name], trial + 1)
                counts["attempts"] += 1
                seen.add((name, digest(r["first"])))
                yield dict(row, first=r["first"])
        for path in args.input:
            csv_array = args.csv_array and path.suffix.lower() == ".csv"
            for i, item in enumerate(_rows(path), 1):
                try:
                    raw = _get(item, args.id_field)
                    name = str(raw).strip() if type(raw) in (int, str) else None
                    if name not in catalog:
                        raise ValueError("Unknown task ID")
                    base = catalog[name]
                    if base["split"] != "train":
                        counts["excluded_rows"] += 1
                        continue
                    if (
                        ("id" in item and str(item["id"]).strip() != name)
                        or _get(item, args.problem_field) != base["problem"]
                        or any(
                            item[k] != base[k]
                            for k in ("problem", "split", "cases_sha256")
                            if k in item
                        )
                    ):
                        raise ValueError(
                            "Training ID, problem, split or case fingerprint conflicts with catalog"
                        )
                    values = _solutions(_get(item, args.code_field), csv_array)
                    counts["blank"] += int(not values)
                    for program in values:
                        if not program.strip():
                            counts["blank"] += 1
                            continue
                        key = name, digest(program)
                        if key in seen:
                            counts["duplicates"] += 1
                            continue
                        seen.add(key)
                        row = dict(base, first=program, trial=next_trial[name])
                        next_trial[name] += 1
                        counts["imported"] += 1
                        yield row
                except ValueError as exc:
                    raise ValueError(f"{path}, record {i} — {exc}") from exc
        if not counts["imported"] and not counts["attempts"]:
            raise ValueError("No usable training programs")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        temp = Path(tmp) / "candidates.jsonl"
        dump(temp, records(), lines=True)
        temp.chmod(0o600)
        os.link(temp, args.out)
    return dict(counts, tasks=len(next_trial), out=str(args.out))
