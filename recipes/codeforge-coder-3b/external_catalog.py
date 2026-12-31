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


def rebuild(directory, manifest):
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
    result = []
    for i, sha in enumerate(manifest["shards"]):
        file = directory / f"train-{i:05d}-of-00011.parquet"
        if file_hash(file) != sha:
            raise ValueError(f"Wrong source file for shard {i}")
        index = 0
        for batch in pq.ParquetFile(file).iter_batches(columns=COLUMNS, batch_size=16):
            for row in batch.to_pylist():
                if (i, index) in cases:
                    result.append(task(row, *cases[(i, index)]))
                index += 1
    validate_tasks(result)
    if len(result) != len(cases) or digest(result) != manifest["catalog_sha256"]:
        raise ValueError("Rebuilt catalog differs from the recorded tasks or tests")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Open-R1 data directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tasks = rebuild(args.data, json.loads(MANIFEST.read_text(encoding="utf-8")))
    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    dump(args.out, tasks, lines=True)
    print(json.dumps({"tasks": len(tasks), "sha256": file_hash(args.out)}))


if __name__ == "__main__":
    main()
