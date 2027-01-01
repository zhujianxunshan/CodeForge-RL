"""Build and verify the paired specification catalog on the trusted judge machine."""

import argparse
import json
from pathlib import Path

from codeforge.io import digest

from .catalog import generate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="Write the full private test JSONL to a new file")
    args = p.parse_args()
    tasks = generate()
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            for row in tasks:
                print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=stream)
    print(json.dumps({"tasks": len(tasks), "sha256": digest(tasks)}))


if __name__ == "__main__":
    main()
