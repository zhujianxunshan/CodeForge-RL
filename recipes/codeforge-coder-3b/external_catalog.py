"""Rebuild the independent Codeforces evaluation subset from the pinned public shards."""

import argparse
import json
from pathlib import Path

from codeforge.io import digest, dump, validate_tasks
from codeforge.protocol import file_hash

REVISION = "fbe3f6e903ee854eec2e69e9d96d0306cde59baf"
MANIFEST = Path(__file__).parent / "results" / "external" / "selection.json"
COLUMNS = [
    "id",
    "title",
    "description",
    "input_format",
    "output_format",
    "examples",
    "official_tests",
]


def _select(items, indices):
    if (
        not indices
        or any(type(i) is not int or not 0 <= i < len(items) for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("Invalid case selection")
    return [{"input": items[i]["input"], "output": items[i]["output"]} for i in indices]


def task(row, public, hidden, fold):
    """The projection never reads solutions, editorials, checkers or generated code."""
    if type(fold) is not int or fold not in (0, 1):
        raise ValueError("Expected case-folding flag 0 or 1")
    body = (
        row["title"]
        + "\n\n"
        + row["description"]
        + "\n\nInput\n"
        + row["input_format"]
        + "\n\nOutput\n"
        + row["output_format"]
    )
    for example in row["examples"]:
        body += "\n\nSample input\n" + example["input"] + "\nSample output\n" + example["output"]
    return dict(
        id="cf/" + row["id"].lower(),
        problem=body,
        split="test",
        public=_select(row["examples"], public),
        hidden=_select(row["official_tests"], hidden),
        casefold=bool(fold),
    )


def additional_indices(manifest, extra):
    if extra["original"] != manifest["catalog_sha256"]:
        raise ValueError("Expected the original task selection")
    positions = {}
    for index, picks in extra["selection"]:
        if (
            type(index) is not int
            or not 0 <= index < len(manifest["selection"])
            or index in positions
            or not isinstance(picks, list)
            or not 1 <= len(picks) <= 24
            or any(type(i) is not int or i < 0 for i in picks)
            or len(set(picks)) != len(picks)
            or set(picks) & set(manifest["selection"][index][3])
        ):
            raise ValueError("Invalid additional case selection")
        positions[index] = picks
    if not positions:
        raise ValueError("No additional cases")
    return positions


def rebuild(directory, manifest, extra=None):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Install the parquet extra to rebuild this catalog") from exc

    if manifest["dataset"] != "open-r1/codeforces" or manifest["revision"] != REVISION:
        raise ValueError("Expected the pinned Open-R1 revision")
    selection = manifest["selection"]
    cases = {(i, j): (p, h, fold) for i, j, p, h, fold in selection}
    if not cases or len(cases) != len(selection) or len(manifest["shards"]) != 11:
        raise ValueError("Invalid selection or repeated source row")
    positions = additional_indices(manifest, extra) if extra is not None else {}
    result = []
    additional = []
    for i, sha in enumerate(manifest["shards"]):
        file = directory / f"train-{i:05d}-of-00011.parquet"
        if file_hash(file) != sha:
            raise ValueError(f"Wrong source file for shard {i}")
        index = 0
        for batch in pq.ParquetFile(file).iter_batches(columns=COLUMNS, batch_size=16):
            for row in batch.to_pylist():
                if (i, index) in cases:
                    original = task(row, *cases[(i, index)])
                    if len(result) in positions:
                        selected = _select(row["official_tests"], positions[len(result)])
                        seen = {
                            " ".join(c["input"].split())
                            for part in ("public", "hidden")
                            for c in original[part]
                        }
                        for case in selected:
                            value = " ".join(case["input"].split())
                            if value in seen:
                                raise ValueError("Repeated additional case")
                            seen.add(value)
                        additional.append(dict(original, public=[], hidden=selected))
                    result.append(original)
                index += 1
    validate_tasks(result)
    if len(result) != len(cases) or digest(result) != manifest["catalog_sha256"]:
        raise ValueError("Rebuilt catalog differs from the recorded tasks or tests")
    if extra is not None:
        validate_tasks(additional)
        if len(additional) != len(positions) or digest(additional) != extra["catalog_sha256"]:
            raise ValueError("Rebuilt additional tests differ from the pinned selection")
        return additional
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Open-R1 data directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--additional-only",
        action="store_true",
        help="Write the separate, hidden-only catalog for audit-passes",
    )
    args = parser.parse_args()
    extra = None
    if args.additional_only:
        extra = json.loads(MANIFEST.with_name("extra-selection.json").read_text(encoding="utf-8"))
        if file_hash(MANIFEST.with_name("extra-protocol.md")) != extra["protocol"]:
            raise ValueError("Additional test protocol mismatch")
    tasks = rebuild(args.data, json.loads(MANIFEST.read_text(encoding="utf-8")), extra)
    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    dump(args.out, tasks, lines=True)
    print(json.dumps({"tasks": len(tasks), "sha256": file_hash(args.out)}))


if __name__ == "__main__":
    main()
