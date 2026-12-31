"""Map local problem files into a checked stdin/stdout catalog."""

import csv
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .io import digest, dump, validate_tasks

_SPLITS = ("train", "dev", "test")
_PATHS = {"id", "problem", "split", "public", "hidden", "cases", "input", "output"}


def add_arguments(parser):
    parser.add_argument(
        "--input", type=Path, action="append", help="File with split labels. Repeat for more files"
    )
    for split in _SPLITS:
        parser.add_argument(
            f"--{split}",
            type=Path,
            action="append",
            help=f"File of {split} tasks. Repeat for shards",
        )
    parser.add_argument("--mapping", type=Path, help="JSON field paths and optional split aliases")
    parser.add_argument(
        "--public-count",
        type=int,
        help="First N cases in a mapped pool are public. Zero allows hidden-only dev/test",
    )
    parser.add_argument("--out", type=Path, required=True, help="New private task catalog JSONL")


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def _json(value):
    try:
        return json.loads(value, object_pairs_hook=_unique)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Invalid or excessively nested JSON") from exc


def _mapping(path, public_count):
    mapping = _json(path.read_text(encoding="utf-8-sig")) if path else {}
    if not isinstance(mapping, dict) or set(mapping) - _PATHS - {"split_values"}:
        raise ValueError("Expected a JSON mapping with known field names")
    aliases = mapping.pop("split_values", {})
    if not isinstance(aliases, dict) or any(
        not key.strip() or key in _SPLITS or value not in _SPLITS for key, value in aliases.items()
    ):
        raise ValueError("split_values must map new labels to train, dev or test")
    for value in mapping.values():
        if not isinstance(value, str) or not all(key.strip() for key in value.split(".")):
            raise ValueError("Expected nonempty dot-separated field paths")
    if "cases" in mapping:
        if "public" in mapping or "hidden" in mapping:
            raise ValueError("Map either 'cases' or separate public and hidden fields")
        if public_count is None or public_count < 0:
            raise ValueError("A single test pool requires an explicit nonnegative --public-count")
    elif public_count is not None:
        raise ValueError("--public-count requires an explicit 'cases' mapping")
    paths = {key: mapping.get(key, key) for key in _PATHS}
    if paths["input"] == paths["output"] or paths["public"] == paths["hidden"]:
        raise ValueError("Map different fields for inputs and outputs, and public and hidden cases")
    return paths, aliases, "split" in mapping


def _rows(path):
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        try:
            from pyarrow.parquet import ParquetFile
        except ImportError as exc:
            raise ValueError("Install codeforge-rl[parquet] to read Parquet") from exc
        with ParquetFile(path) as source:
            names = source.schema_arrow.names
            if len(names) != len(set(names)):
                raise ValueError("Duplicate Parquet column")
            for batch in source.iter_batches(batch_size=128):
                yield from batch.to_pylist()
        return
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if suffix in (".jsonl", ".ndjson"):
            for i, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        yield _json(line)
                    except ValueError as exc:
                        raise ValueError(f"{path}, line {i} — {exc}") from exc
        elif suffix == ".json":
            rows = _json(stream.read())
            if not isinstance(rows, list):
                raise ValueError("Expected a JSON array of task records")
            yield from rows
        elif suffix == ".csv":
            reader = csv.DictReader(stream, strict=True)
            try:
                fields = reader.fieldnames or []
                if any(not key.strip() for key in fields) or len(fields) != len(set(fields)):
                    raise ValueError("Expected distinct nonempty CSV headers")
                for row in reader:
                    if None in row or None in row.values():
                        raise ValueError(f"Wrong field count at CSV line {reader.line_num}")
                    for field in ("casefold", "output_kib"):
                        if field in row:
                            row[field] = _json(row[field])
                    yield row
            except csv.Error as exc:
                raise ValueError(f"Invalid CSV at line {reader.line_num}") from exc
        else:
            raise ValueError("Expected a .jsonl, .ndjson, .json, .csv or .parquet file")


def _get(row, path):
    for key in path.split("."):
        if isinstance(row, str):
            row = _json(row)
        if not isinstance(row, dict) or key not in row:
            raise ValueError(f"Missing field {path}")
        row = row[key]
    return row


def _cases(value, paths):
    if isinstance(value, str):
        value = _json(value)
    if isinstance(value, list):
        if any(not isinstance(c, dict) or c.get("fn_name") is not None for c in value):
            raise ValueError("Expected a list of stdin/stdout test objects")
        return [
            {"input": _get(case, paths["input"]), "output": _get(case, paths["output"])}
            for case in value
        ]
    if not isinstance(value, dict) or value.get("fn_name") is not None:
        raise ValueError("Expected stdin/stdout tests, function calls are unsupported")
    inputs, outputs = _get(value, paths["input"]), _get(value, paths["output"])
    if isinstance(inputs, str) and isinstance(outputs, str):
        return [{"input": inputs, "output": outputs}]
    if not isinstance(inputs, list) or not isinstance(outputs, list) or len(inputs) != len(outputs):
        raise ValueError("Expected equally sized input and output arrays")
    return [{"input": x, "output": y} for x, y in zip(inputs, outputs)]


def _split(label, aliases):
    if not isinstance(label, str):
        raise ValueError("Expected a string split label")
    return aliases.get(label, label)


def _convert(row, split, mapping, public_count):
    if not isinstance(row, dict):
        raise ValueError("Expected an object per task")
    if row.get("fn_name") is not None:
        raise ValueError("Expected stdin/stdout tests, function calls are unsupported")
    paths, aliases, split_mapped = mapping
    if split is None or split_mapped or "split" in row:
        label = _split(_get(row, paths["split"]), aliases)
        if "split" in row and _split(row["split"], aliases) != label:
            raise ValueError("Mapped split disagrees with the source split field")
        if split is not None and label != split:
            raise ValueError(f"Source split disagrees with --{split}")
        split = label
    name = _get(row, paths["id"])
    if type(name) is int:
        name = str(name)
    if isinstance(name, str):
        name = name.strip()
    task = {"id": name, "problem": _get(row, paths["problem"]), "split": split}
    if public_count is None:
        for group in ("public", "hidden"):
            task[group] = _cases(_get(row, paths[group]), paths)
    else:
        cases = _cases(_get(row, paths["cases"]), paths)
        task["public"], task["hidden"] = cases[:public_count], cases[public_count:]
    for key in ("casefold", "output_kib", "cases_sha256"):
        if key in row:
            task[key] = row[key]
    validate_tasks([task])
    return task


def run(args):
    """Keep the output private and publish it only once all sources validate."""
    sources = [(s, path) for s in _SPLITS for path in getattr(args, s) or ()]
    if bool(sources) == bool(args.input):
        raise ValueError("Choose --input or one or more of --train, --dev and --test")
    if args.input:
        sources = [(None, path) for path in args.input]
    mapping = _mapping(args.mapping, args.public_count)
    if args.out.exists():
        raise FileExistsError(f"Output already exists: {args.out}")
    ids, splits = set(), {}
    tasks, cases = Counter(), Counter()

    def records():
        for split, path in sources:
            count = 0
            for count, row in enumerate(_rows(path), 1):
                try:
                    task = _convert(row, split, mapping, args.public_count)
                    if task["id"] in ids:
                        raise ValueError("Duplicate task id")
                    ids.add(task["id"])
                    key = digest(" ".join(task["problem"].split()))
                    if splits.setdefault(key, task["split"]) != task["split"]:
                        raise ValueError("Same problem appears in different splits")
                except ValueError as exc:
                    raise ValueError(f"{path}, record {count} — {exc}") from exc
                tasks[task["split"]] += 1
                for group in ("public", "hidden"):
                    cases[group] += len(task[group])
                yield task
            if not count:
                raise ValueError(f"Empty input file {path}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        temp = Path(tmp) / "tasks.jsonl"
        dump(temp, records(), lines=True)
        temp.chmod(0o600)
        os.link(temp, args.out)
    return {"tasks": dict(tasks), "cases": dict(cases), "out": str(args.out)}
