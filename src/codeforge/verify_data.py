"""Verify imported examples against a local training catalog before fitting a model."""

import json
import math
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from . import __version__
from .io import case_digest, digest, dump, load_tasks, read_jsonl, validate
from .judge import DockerJudge
from .pipeline import run_stage
from .protocol import file_hash, read_protocol
from .recheck import _verdicts
from .training import _read_training

METHODS = ("sft", "dpo", "grpo")


def arguments(parser):
    parser.add_argument("--tasks", type=Path, required=True, help="Original task JSONL with tests")
    parser.add_argument(
        "--paired-negatives",
        action="store_true",
        help="Require a second negative with a runtime error or timeout in each DPO row",
    )
    for method in METHODS:
        parser.add_argument("--" + method, type=Path, help="Prepared training JSONL")
    parser.add_argument("--out", type=Path, required=True, help="New private output directory")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent judge workers, 1 to 32")
    parser.add_argument("--image", default="python:3.12-alpine")
    parser.add_argument("--timeout", type=float, default=3.0, help="Seconds per test case")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Check joins without executing code")
    mode.add_argument("--resume", action="store_true", help="Continue a matching verification")


def _prepare(args):
    if not 1 <= args.workers <= 32 or not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("Use 1 to 32 workers and a positive finite timeout")
    paired = getattr(args, "paired_negatives", False)
    if paired and not args.dpo:
        raise ValueError("--paired-negatives requires a --dpo input")
    catalog = {t["id"]: t for t in load_tasks(args.tasks)}
    pools = {}
    codes = {}
    for method in METHODS:
        path = getattr(args, method)
        if path is None:
            continue
        settings = SimpleNamespace(method=method, data=path, tasks=args.tasks)
        if paired and method == "dpo":
            settings.paired_negatives = "mean"
        rows, _ = _read_training(settings)
        pools[method] = rows
        for row in rows:
            task = catalog[row["id"]]
            fingerprint = case_digest(task)
            fields = ["code", "target", "rejected"]
            if paired and method == "dpo":
                fields.append("rejected_alt")
            for field in fields:
                if (
                    field == "code"
                    and row["kind"] != "repair"
                    or field == "target"
                    and method == "grpo"
                    or field == "rejected"
                    and method != "dpo"
                ):
                    continue
                item = (row["id"], fingerprint, row[field])
                codes.setdefault(item, len(codes))
    if not pools:
        raise ValueError("Supply at least one of --sft, --dpo or --grpo")
    raw = [
        dict(id=task, cases_sha256=sha, first=program, trial=index)
        for (task, sha, program), index in codes.items()
    ]
    return pools, catalog, raw


def _filter_row(row, method, task, evidence):
    result = {k: row[k] for k in ("id", "split", "problem", "kind")}
    result["cases_sha256"] = sha = case_digest(task)

    def outcome(field):
        return evidence[row["id"], sha, row[field]]

    if method != "grpo":
        if outcome("target")["status"] != "pass":
            return "target_failed", None
        result["target"] = row["target"]
    if method == "dpo":
        rejected = outcome("rejected")
        if rejected["status"] != "wrong_answer":
            return "rejected_" + rejected["status"], None
        result["rejected"] = row["rejected"]
        if "rejected_alt" in row:
            alternate = outcome("rejected_alt")
            if alternate["status"] not in ("timeout", "runtime_error"):
                return "rejected_alt_" + alternate["status"], None
            result["rejected_alt"] = row["rejected_alt"]
    if row["kind"] == "repair":
        bug = outcome("code")
        if bug["public_ok"] or not bug["feedback"].strip():
            return "no_public_failure", None
        if bug["status"] not in ("wrong_answer", "runtime_error"):
            return "unreliable_failure", None
        result.update(code=row["code"], feedback=bug["feedback"])
    return "kept", result


def clean(pools, catalog, evidence):
    """Only copy training fields. Always replace supplied feedback with a public observation."""
    filtered, summary = {}, {}
    for name, rows in pools.items():
        counts, kept = Counter(), []
        for row in rows:
            reason, result = _filter_row(row, name, catalog[row["id"]], evidence)
            counts[reason] += 1
            if result is not None:
                kept.append(result)
        filtered[name] = kept
        summary[name] = {
            "rows": len(rows),
            "kept": len(kept),
            "removed": len(rows) - len(kept),
            "reasons": {k: v for k, v in counts.items() if k != "kept"},
        }
    return filtered, summary


def _publish(directory, filtered, summary):
    target = directory / "verified"
    if target.exists():
        saved = json.loads((target / "audit.json").read_text(encoding="utf-8"))
        if saved != summary or any(
            read_jsonl(target / (name + ".jsonl")) != rows for name, rows in filtered.items()
        ):
            raise ValueError("The existing verification outputs have changed")
        return
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        pending = Path(tmp) / "verified"
        pending.mkdir(mode=0o700)
        for method, rows in filtered.items():
            dump(pending / (method + ".jsonl"), rows, lines=True)
        dump(pending / "audit.json", summary)
        pending.rename(target)


def verify(args):
    """Use the exact same isolated judge and per-trial journal as evaluation."""
    from .cli import configure

    pools, catalog, raw = _prepare(args)
    summary = {
        "unique_programs": len(raw),
        "rows": {name: len(rows) for name, rows in pools.items()},
        "missing_case_hashes": sum(
            "cases_sha256" not in row for rows in pools.values() for row in rows
        ),
    }
    if args.dry_run:
        return summary
    judge = DockerJudge(image=args.image, timeout=args.timeout)
    if raw:
        judge.preflight()
    identity = {
        "version": __version__,
        "judge": dict(image=judge.image, workers=args.workers, timeout=args.timeout),
        "tasks": file_hash(args.tasks),
        "source": {name: file_hash(getattr(args, name)) for name in pools},
        "programs": digest(raw),
    }
    plan, inputs, target = (
        args.out / name for name in ("inputs.json", "programs.jsonl", "verdicts.jsonl")
    )
    if args.resume:
        if json.loads(plan.read_text(encoding="utf-8")) != identity or read_jsonl(inputs) != raw:
            raise ValueError("Cannot resume with different data or judge settings")
    else:
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        dump(inputs, raw, lines=True)
        dump(plan, identity)
    checked = []
    if raw:
        if not target.exists():
            command = [
                "judge",
                "--tasks",
                str(args.tasks),
                "--input",
                str(inputs),
                "--image",
                judge.image,
                "--out",
                str(target),
                "--workers",
                str(args.workers),
                "--timeout",
                str(args.timeout),
            ]
            if args.resume and (args.out / "verdicts.jsonl.partial").is_dir():
                command.append("--resume")
            run_stage(configure().parse_args(command))
        protocol = read_protocol(target)
        if protocol.get("first_judge") != dict(identity["judge"], version=__version__):
            raise ValueError("The judge record differs from the verification plan")
        checked = validate(read_jsonl(target))
        if any(
            row["split"] != "train" or catalog[row["id"]]["problem"] != row["problem"]
            for row in checked
        ):
            raise ValueError("Verdict does not match the training catalog")
    evidence = _verdicts(raw, checked)
    filtered, counts = clean(pools, catalog, evidence)
    summary.update(
        pools=counts,
        outcomes=dict(Counter(v["status"] for v in evidence.values())),
        plan_sha256=digest(identity),
    )
    _publish(args.out, filtered, summary)
    return summary
