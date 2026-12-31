"""Exchange one on-policy GRPO batch with a trusted, separately isolated judge."""

import json
import os
import re
import secrets
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from . import __version__
from .io import case_digest, digest, dump, load_tasks
from .judge import DockerJudge


def arguments(parser):
    parser.add_argument("--tasks", type=Path, required=True, help="Private catalog on the judge")
    parser.add_argument(
        "--request", type=Path, required=True, help="One raw GRPO batch from a trainer"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New JSON reply with binary rewards"
    )
    parser.add_argument("--image", default="python:3.12-alpine", help="Already local Docker image")
    parser.add_argument("--timeout", type=float, default=3.0, help="Seconds per test case")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent judge workers, 1 to 32")


def _publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        source = Path(tmp) / "transfer.json"
        dump(source, data)
        source.chmod(0o600)
        os.link(source, path)


def _read(path, fields):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular reward file")

    def record(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate field in reward file")
        return obj

    try:
        obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=record)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid reward JSON") from exc
    if not isinstance(obj, dict) or set(obj) != set(fields) or obj.get("version") != __version__:
        raise ValueError("Wrong reward file schema or package version")
    return obj


def _identity(name, problem, cases):
    return digest([name, "train", problem, cases])


def _request_jobs(request, tasks):
    groups = request["groups"]
    if (
        not isinstance(groups, list)
        or not groups
        or type(request["samples"]) is not int
        or request["samples"] < 2
        or type(request["batch"]) is not int
        or request["batch"] < 1
        or not isinstance(request["run"], str)
        or not re.fullmatch("[0-9a-f]{32}", request["run"])
    ):
        raise ValueError("Invalid batch header")
    jobs = []
    for group in groups:
        if not isinstance(group, dict) or set(group) != {"id", "task_sha256", "programs"}:
            raise ValueError("Invalid reward group")
        key = group["id"]
        task = tasks.get(key) if isinstance(key, str) else None
        if (
            not task
            or task["split"] != "train"
            or group["task_sha256"] != _identity(key, task["problem"], case_digest(task))
        ):
            raise ValueError("Reward request must match a training task and its tests")
        codes = group["programs"]
        if (
            not isinstance(codes, list)
            or len(codes) != request["samples"]
            or not all(isinstance(code, str) for code in codes)
        ):
            raise ValueError("Expected one source string per rollout")
        jobs.extend((task, code) for code in codes)
    return jobs


def score(args):
    """Judge all rollouts. No task text, test cases or failures leave the judge."""
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("Reward reply already exists")
    if not 1 <= args.workers <= 32:
        raise ValueError("Use 1 to 32 judge workers")
    request = _read(
        args.request, ("version", "run", "batch", "samples", "groups", "image", "timeout")
    )
    if (
        request["image"] != args.image
        or type(request["timeout"]) not in (int, float)
        or request["timeout"] != args.timeout
    ):
        raise ValueError("Trainer and judge must use the same image and timeout")
    tasks = {task["id"]: task for task in load_tasks(args.tasks)}
    jobs = _request_jobs(request, tasks)
    judge = DockerJudge(image=args.image, timeout=args.timeout)
    judge.preflight()

    def value(job):
        task, program = job
        return int(bool(program) and judge(task, program)["status"] == "pass")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rewards = list(pool.map(value, jobs))
    _publish(
        args.out,
        dict(
            version=__version__,
            request_sha256=digest(request),
            image_id=judge.image,
            workers=args.workers,
            rewards=rewards,
        ),
    )
    return dict(batch=request["batch"], rollouts=len(jobs), passes=sum(rewards), out=str(args.out))


class Exchange:
    """Hold the sampled tokens in memory. Accept only the corresponding ordered reward vector."""

    def __init__(self, args, rows):
        self.directory = args.reward_dir
        self.wait = args.reward_wait
        self.samples = args.samples
        self.image = args.image
        self.timeout = args.timeout
        self.run = secrets.token_hex(16)
        self.identities = {
            r["id"]: _identity(r["id"], r["problem"], r["cases_sha256"]) for r in rows
        }
        if not self.image or self.image.startswith("-") or any(c.isspace() for c in self.image):
            raise ValueError("Expected a local Docker image reference")
        self.protocol = None
        self.history = []
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=False)

    def submit(self, groups):
        batch = len(self.history) + 1
        records = [
            dict(id=name, task_sha256=self.identities[name], programs=programs)
            for name, programs in groups
        ]
        if not records or any(len(r["programs"]) != self.samples for r in records):
            raise ValueError("Incomplete GRPO batch")
        request = dict(
            version=__version__,
            run=self.run,
            batch=batch,
            samples=self.samples,
            groups=records,
            image=self.image,
            timeout=self.timeout,
        )
        name = f"{batch:06d}"
        reply = self.directory / (name + ".reply.json")
        if reply.exists() or reply.is_symlink():
            raise FileExistsError("Unexpected reward reply before publication")
        fingerprint = digest(request)
        _publish(self.directory / (name + ".request.json"), request)
        print(f"Waiting for {reply.name} from the judge", file=sys.stderr, flush=True)
        deadline = time.monotonic() + self.wait
        while not reply.exists():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"Timed out waiting for {reply.name}")
            time.sleep(min(0.25, remaining))
        data = _read(reply, ("version", "request_sha256", "image_id", "workers", "rewards"))
        rewards = data["rewards"]
        if (
            data["request_sha256"] != fingerprint
            or not isinstance(rewards, list)
            or len(rewards) != self.samples * len(records)
            or any(type(x) is not int or x not in (0, 1) for x in rewards)
            or any(
                v and not code.strip()
                for v, code in zip(rewards, (x for row in records for x in row["programs"]))
            )
        ):
            raise ValueError("Reward vector does not match the pending batch")
        if (
            not isinstance(data["image_id"], str)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", data["image_id"])
            or (self.image.startswith("sha256:") and self.image != data["image_id"])
            or type(data["workers"]) is not int
            or not 1 <= data["workers"] <= 32
        ):
            raise ValueError("Invalid judge settings in reward reply")
        settings = {"image_id": data["image_id"], "workers": data["workers"]}
        if self.protocol is not None and self.protocol != settings:
            raise ValueError("Judge image or concurrency changed during training")
        self.protocol = settings
        self.history.append([fingerprint, digest(data)])
        return [rewards[i : i + self.samples] for i in range(0, len(rewards), self.samples)]
