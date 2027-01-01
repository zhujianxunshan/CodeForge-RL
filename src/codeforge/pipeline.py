"""Generate first attempts, judge them and conditionally collect one repair."""

import json
import math
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import partial
from pathlib import Path

from . import __version__, coder, function_tasks
from .io import case_digest, check_trials, digest, dump, load_tasks, read_jsonl, validate
from .judge import DockerJudge
from .prompts import extract, prompt
from .protocol import first_fingerprint, manifest, sidecar, stage_protocol


def identity(task, trial):
    return {
        **({"python_entry": task["python_entry"]} if "python_entry" in task else {}),
        "id": task["id"],
        "split": task["split"],
        "problem": task["problem"],
        "trial": trial,
        "cases_sha256": task.get("cases_sha256") or case_digest(task),
    }


def generate_one(generate, row, seed, first=None, strategy="repair", profile="default"):
    request = {"kind": "first", "problem": row["problem"]}
    if first is not None and strategy == "repair":
        request.update(kind="repair", code=first["code"], feedback=first["feedback"])
    elif first is not None and strategy == "rewrite":
        request.update(kind="rewrite", feedback=first["feedback"])
    # Use a fresh draw for the second attempt, paired across retry strategies.
    key = [seed, row["id"], row["trial"], "first" if first is None else "repair"]
    if "python_entry" in row:
        if first is not None:
            raise ValueError("Function suites do not supply public feedback")
        message = function_tasks.message(row)
    else:
        message = coder.message(request) if profile == "coder-3b" else prompt(request)
    response = generate(message, int(digest(key)[:8], 16))
    try:
        return extract(response)
    except ValueError:
        return ""


def score(judge, task, code):
    if not isinstance(code, str):
        raise ValueError("Candidate code must be a string")
    if not code.strip():
        return {"code": "", "status": "invalid", "public_ok": False, "feedback": ""}
    return dict(code=code, **judge(task, code))


def eligible(first):
    return not first["public_ok"] and first["status"] != "invalid"


def collect(
    task,
    row,
    judge=None,
    generate=None,
    seed=17,
    strategy="repair",
    profile="default",
    *,
    retry_generate=None,
):
    """With a judge, never request another answer for a hidden-only failure."""
    result = identity(task, row["trial"])
    if isinstance(row.get("first"), dict):
        first = row["first"]
        if judge is not None:
            retry = row.get("repair")
            if (retry is not None) != eligible(first):
                raise ValueError("Expected exactly one retry per observable public failure")
            if retry is None:
                return dict(result, first=first, repair=None)
            return dict(
                result,
                first=first,
                repair=score(judge, task, retry),
                retry_strategy=row.get("retry_strategy", "repair"),
            )
        repair = (
            generate_one(generate, result, seed, first, strategy, profile)
            if eligible(first)
            else None
        )
        if repair is not None:
            result["retry_strategy"] = strategy
        return dict(result, first=first["code"], repair=repair)

    code = row["first"] if "first" in row else generate_one(generate, result, seed, profile=profile)
    if judge is None:
        return dict(result, first=code, repair=None)
    first = score(judge, task, code)
    retry = row.get("repair")
    if eligible(first) and generate is not None:
        retry = generate_one(retry_generate or generate, result, seed, first, strategy, profile)
        result["retry_strategy"] = strategy
    elif retry is not None:
        result["retry_strategy"] = row.get("retry_strategy", "repair")
    if retry is not None and not eligible(first):
        raise ValueError("Supplied repair has no corresponding public failure")
    repair = None if retry is None else score(judge, task, retry)
    return dict(result, first=first, repair=repair)


def frozen_jobs(tasks, first_rows, retries):
    """Join trusted, first-only verdicts to raw retries. Reject a partial or shifted mask."""
    index = {}
    for row in retries:
        trial = row.get("trial")
        key = row.get("id"), trial
        if not isinstance(key[0], str) or type(trial) is not int or trial < 0 or key in index:
            raise ValueError("Invalid or duplicate retry ID and trial")
        index[key] = row
    jobs = []
    for row in validate(first_rows):
        task = tasks.get(row["id"])
        if not task or any(row.get(k) != v for k, v in identity(task, row["trial"]).items()):
            raise ValueError("First verdict does not match the task catalog and case hash")
        if row.get("repair") is not None:
            raise ValueError("--first-verdicts requires first-only judgments")
        retry = index.pop((row["id"], row["trial"]), None)
        has_retry = retry is not None and retry.get("repair") is not None
        if has_retry != eligible(row["first"]):
            raise ValueError("Expected exactly one retry per observable public failure")
        job = dict(row)
        if retry is not None:
            if not has_retry and ("first" not in retry or "repair" not in retry):
                raise ValueError(
                    "A non-retried row must preserve the first program and a null repair"
                )
            for field in ("problem", "split", "cases_sha256"):
                if field in retry and retry[field] != row[field]:
                    raise ValueError(f"Conflicting {field} on retry")
            if "first" in retry and retry["first"] != row["first"]["code"]:
                raise ValueError("Conflicting first answer on retry")
        if has_retry:
            if not isinstance(retry.get("repair"), str):
                raise ValueError("Expected raw retry source, or an empty string for invalid output")
            job.update(repair=retry["repair"], retry_strategy=retry.get("retry_strategy", "repair"))
        jobs.append(job)
    if index:
        raise ValueError("Unknown retry ID or trial")
    return check_trials(jobs)


def _jobs(args, tasks):
    if args.command in ("judge", "repair"):
        rows = read_jsonl(args.input)
        if args.command == "judge" and getattr(args, "first_verdicts", None):
            return frozen_jobs(tasks, read_jsonl(args.first_verdicts), rows)
        for r in rows:
            task = tasks.get(r.get("id")) if isinstance(r.get("id"), str) else None
            if task is None:
                raise ValueError("Candidate refers to an unknown task")
            if r.get("python_entry", task.get("python_entry")) != task.get("python_entry"):
                raise ValueError("Candidate function conflicts with the task catalog")
            if "python_entry" in task:
                r["python_entry"] = task["python_entry"]
            elif "python_entry" in r:
                raise ValueError("Unexpected function in a standard-input task")
            for key in ("problem", "split", "cases_sha256"):
                if r.setdefault(key, task[key]) != task[key]:
                    raise ValueError(f"Candidate {key} conflicts with the task catalog")
            if args.command == "judge":
                if not isinstance(r.get("first"), str) or (
                    r.get("repair") is not None and not isinstance(r["repair"], str)
                ):
                    raise ValueError("judge expects raw answers as source strings")
            elif r.get("repair") is not None and not args.replace_repairs:
                raise ValueError(
                    "Input already has repairs. Pass --replace-repairs to regenerate them"
                )
        return validate(rows) if args.command == "repair" else check_trials(rows)
    if args.samples <= 0:
        raise ValueError("--samples must be positive")
    return [identity(t, i) for t in tasks.values() for i in range(args.samples)]


def _model_files(directory):
    if not directory:
        return None
    if not directory.is_dir():
        raise ValueError(f"Missing local model or adapter directory: {directory}")
    files = []
    for path in sorted(directory.iterdir()):
        if path.suffix in (".json", ".safetensors", ".txt", ".model", ".jinja") and path.is_file():
            stat = path.stat()
            files.append((path.name, stat.st_size, stat.st_mtime_ns))
    return [directory.resolve(), files]


def _checkpoint(args, tasks, jobs, judge, protocol):
    """Journal completed trials, publish only complete JSONL files."""
    target = Path(args.out)
    if target.exists():
        raise FileExistsError(f"Output already exists: {target}")
    directory = target.with_name(target.name + ".partial")
    options = {k: v for k, v in vars(args).items() if k not in ("resume", "out", "workers", "func")}
    if judge is not None:
        options["image"] = judge.image
    for key in ("model", "adapter", "retry_adapter"):
        if key in options:
            options[key] = _model_files(options[key])
    fingerprint = digest([__version__, options, tasks, jobs, protocol])
    marker = directory / "run.json"
    if args.resume:
        saved = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else None
        if not isinstance(saved, dict) or saved.get("fingerprint") != fingerprint:
            raise ValueError("Cannot resume without a matching input and configuration")
    else:
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        dump(marker, {"fingerprint": fingerprint, "version": __version__})
    return directory


def _run_jobs(work, count, workers):
    """Bound in-flight container jobs and stop submitting work on failure."""
    if workers == 1:
        return [work(i) for i in range(count)]
    rows = [None] * count
    indices = iter(range(count))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        while True:
            while len(pending) < workers:
                i = next(indices, None)
                if i is None:
                    break
                pending[pool.submit(work, i)] = i
            if not pending:
                return rows
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                rows[pending.pop(future)] = future.result()


def run_stage(args):
    if args.out.exists():
        raise FileExistsError(f"Output already exists: {args.out}")
    tasks = {t["id"]: t for t in load_tasks(args.tasks)}
    if getattr(args, "split", None):
        tasks = {k: t for k, t in tasks.items() if t["split"] == args.split}
        if not tasks:
            raise ValueError(f"No tasks in split {args.split}")
    for task in tasks.values():
        task["cases_sha256"] = case_digest(task)
    jobs = _jobs(args, tasks)
    if any("python_entry" in item for item in jobs) and (
        not all("python_entry" in item for item in jobs)
        or args.command == "repair"
        or getattr(args, "retry_adapter", None)
        or getattr(args, "first_verdicts", None)
        or any(item.get("repair") is not None for item in jobs)
    ):
        raise ValueError("Use a separate first-answer run for Python functions")
    metadata = sidecar(args.out)
    if metadata.is_symlink() or (metadata.exists() and not args.resume):
        raise FileExistsError(f"Output metadata already exists: {metadata}")
    workers = getattr(args, "workers", 1)
    if not 1 <= workers <= 32:
        raise ValueError("--workers must be between 1 and 32")
    judge = generate = None
    if args.command in ("judge", "run"):
        judge = DockerJudge(image=args.image, timeout=args.timeout)
        judge.preflight()
    if args.command != "judge" and (
        not math.isfinite(args.temperature) or args.temperature < 0 or args.max_new_tokens < 1
    ):
        raise ValueError("Invalid generation limits")
    protocol = stage_protocol(args, judge, jobs)
    directory = _checkpoint(args, tasks, jobs, judge, protocol)
    _recover_metadata(args, directory)
    if args.command != "judge" and any(
        not (directory / f"{i}.json").exists()
        and (args.command != "repair" or eligible(job["first"]))
        for i, job in enumerate(jobs)
    ):
        from .generation import load_generator

        try:
            generate = load_generator(args)
        except (ValueError, RuntimeError, OSError, ImportError):
            # No trial has started. Leave a previous run's journal untouched.
            if not args.resume:
                (directory / "run.json").unlink()
                directory.rmdir()
            raise

    retry_generate = (
        partial(generate, retry=True) if generate and getattr(args, "retry_adapter", None) else None
    )

    def work(index):
        job = jobs[index]
        path = directory / f"{index}.json"
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            row = saved.get("row") if isinstance(saved, dict) else None
            if (
                not isinstance(row, dict)
                or digest(row) != saved.get("sha256")
                or any(row.get(k) != v for k, v in identity(job, job["trial"]).items())
            ):
                raise ValueError(f"Corrupted checkpoint at {path}")
            return row
        row = collect(
            tasks[job["id"]],
            job,
            judge,
            generate,
            getattr(args, "seed", 17),
            getattr(args, "strategy", "repair"),
            getattr(args, "profile", "default"),
            retry_generate=retry_generate,
        )
        temp = path.with_suffix(".tmp")
        temp.write_text(
            json.dumps({"sha256": digest(row), "row": row}, ensure_ascii=False), encoding="utf-8"
        )
        os.replace(temp, path)
        return row

    rows = _run_jobs(work, len(jobs), workers)
    if judge is not None:
        validate(rows)
        if protocol["conditioned_on"] and first_fingerprint(rows) != protocol["conditioned_on"]:
            raise ValueError(
                "First judgments changed. Use --first-verdicts with the original failures"
            )
    else:
        check_trials(rows)
    return _publish_rows(args, rows, protocol, directory, len(rows))


def _recover_metadata(args, directory):
    metadata = sidecar(args.out)
    if metadata.exists():
        # An interruption can occur between the two publication links. Only undo the
        # first link for this exact journal, after verifying the requested inputs.
        marker = directory / "complete.meta.json"
        if (
            not args.resume
            or directory.is_symlink()
            or marker.is_symlink()
            or not marker.is_file()
            or not marker.samefile(metadata)
        ):
            raise ValueError("Unrecognized metadata for pending trials")
        metadata.unlink()


def _publish_rows(args, rows, protocol, directory, parts):
    metadata = sidecar(args.out)
    temp = directory / "complete.jsonl"
    if temp.exists():
        temp.unlink()
    dump(temp, rows, lines=True)
    # Publish metadata first so readers never observe new trajectories without it.
    marker = directory / "complete.meta.json"
    if marker.exists():
        marker.unlink()
    dump(marker, manifest(temp, protocol))
    os.link(marker, metadata)
    try:
        os.link(temp, args.out)
    except OSError:
        if metadata.samefile(marker):
            metadata.unlink()
        raise
    marker.unlink()
    temp.unlink()
    for index in range(parts):
        (directory / f"{index}.json").unlink()
    (directory / "run.json").unlink()
    directory.rmdir()
    return {"trials": len(rows), "out": str(args.out)}
