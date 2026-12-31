"""Rebuild a small, previously explored, first-answer-only APPS and TACO transfer set."""

import argparse
import json
from pathlib import Path

from codeforge.io import digest, dump, validate_tasks
from codeforge.protocol import file_hash

MANIFEST = Path(__file__).parent / "results" / "transfer" / "selection.json"
SOURCES = {
    "apps": ("codeparrot/apps", "21e74ddf8de1a21436da12e3e653065c5213e9d1", "test.jsonl"),
    "taco": (
        "BAAI/TACO",
        "d593ed0a2becbbc952230bb89be09189bf1056dc",
        "ALL/test-00000-of-00001.parquet",
    ),
}


def _records(source, path):
    if source == "apps":
        with path.open("rb") as file:
            for line in file:
                row = json.loads(line)
                yield row["question"], row["input_output"]
        return
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(
        columns=["question", "input_output"], batch_size=16
    ):
        for row in batch.to_pylist():
            yield row["question"], row["input_output"]


def task(source, index, cluster, fold, limit, indices, question, io_json):
    """Source indices count rows from zero. No reference program becomes a label."""
    if (
        source not in SOURCES
        or any(type(i) is not int or i < 0 for i in (index, cluster, fold))
        or fold > 1
        or limit != 64
    ):
        raise ValueError("Invalid source, task index, cluster or judge options")
    parsed = json.loads(io_json)
    inputs, outputs = parsed["inputs"], parsed["outputs"]
    if (
        not indices
        or len(inputs) != len(outputs)
        or any(type(i) is not int or not 0 <= i < len(inputs) for i in indices)
        or len(indices) != len(set(indices))
    ):
        raise ValueError("Invalid test selection")
    return {
        "id": f"{source}/{cluster}/{index}",
        "problem": question.replace("\r\n", "\n").strip(),
        "split": "test",
        "public": [],
        "hidden": [{"input": inputs[i], "output": outputs[i]} for i in indices],
        "casefold": bool(fold),
        "output_kib": limit,
    }


def rebuild(paths, manifest):
    cases = {(src, i): options for src, i, *options in manifest["selection"]}
    if len(cases) != len(manifest["selection"]) or not cases:
        raise ValueError("Missing or duplicate task")
    found = {}
    for src, expected in SOURCES.items():
        info = manifest[src]
        if tuple(info[key] for key in ("repo", "rev", "path")) != expected:
            raise ValueError("Unexpected release for " + src)
        if file_hash(paths[src]) != info["sha256"]:
            raise ValueError("Wrong source checksum for " + src)
        for index, (question, io) in enumerate(_records(src, paths[src])):
            key = src, index
            if key in cases:
                found[key] = task(src, index, *cases[key], question, io)
    if found.keys() != cases.keys():
        raise ValueError("Unresolved source index")
    result = validate_tasks([found[key] for key in cases])
    if digest(result) != manifest["catalog_digest"]:
        raise ValueError("Reconstructed transfer catalog differs from the declaration")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, (_, _, path) in SOURCES.items():
        parser.add_argument("--" + key, required=True, type=Path, help=path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tasks = rebuild(vars(args), json.loads(MANIFEST.read_text(encoding="utf-8")))
    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    dump(args.out, tasks, lines=True)
    print(json.dumps({"tasks": len(tasks), "sha256": file_hash(args.out)}))


if __name__ == "__main__":
    main()
