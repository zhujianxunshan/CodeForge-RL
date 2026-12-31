"""Handle a fixed number of GRPO requests inside a private Docker judge.

The caller transports files. Publish requests atomically and transfer only completed replies.
"""

import argparse
import math
import time
from pathlib import Path

from codeforge import rewards


def handle(args):
    if args.batches < 1 or not math.isfinite(args.wait) or args.wait <= 0:
        raise ValueError("Set a positive number of batches and a finite wait")
    if not args.directory.is_dir() or args.directory.is_symlink():
        raise ValueError("Use an existing private directory on the judge")
    run = None
    total = 0
    for batch in range(1, args.batches + 1):
        prefix = f"{batch:06d}"
        request = args.directory / (prefix + ".request.json")
        out = args.directory / (prefix + ".reply.json")
        end = time.monotonic() + args.wait
        while not request.exists():
            remaining = end - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"Timed out waiting for {request.name}")
            time.sleep(min(0.25, remaining))
        obj = rewards._read(
            request, ("version", "run", "batch", "samples", "groups", "image", "timeout")
        )
        if obj["batch"] != batch or (run is not None and obj["run"] != run):
            raise ValueError("Requests must come from a single run in batch order")
        run = obj["run"]
        result = rewards.score(
            argparse.Namespace(
                tasks=args.tasks,
                request=request,
                out=out,
                workers=args.workers,
                image=args.image,
                timeout=args.timeout,
            )
        )
        total += result["rollouts"]
        print(f"{out.name} ready, {result['rollouts']} rollouts", flush=True)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument(
        "--directory", type=Path, required=True, help="Private incoming and outgoing files"
    )
    parser.add_argument("--batches", type=int, required=True, help="Epochs times batches per epoch")
    parser.add_argument("--wait", type=float, default=1800, help="Seconds to wait per request")
    parser.add_argument("--timeout", type=float, default=3.0, help="Seconds per test case")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--image", default="python:3.12-alpine", help="Local image matching the trainer setting"
    )
    total = handle(parser.parse_args())
    print(f"Checked {total} rollouts")


if __name__ == "__main__":
    main()
