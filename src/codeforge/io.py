"""Strict JSONL boundaries shared by the pipeline and training commands."""

import hashlib
import json
import re
from pathlib import Path

RETRY_STRATEGIES = ("repair", "rewrite", "resample")


def iter_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            yield row


def read_jsonl(path):
    return list(iter_jsonl(path))


def dump(path, data, *, lines=False):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in data if lines else [data]:
            print(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                    indent=None if lines else 2,
                ),
                file=stream,
            )


def digest(data):
    fingerprint = hashlib.sha256()
    for piece in json.JSONEncoder(ensure_ascii=False, sort_keys=True, default=str).iterencode(data):
        fingerprint.update(piece.encode())
    return fingerprint.hexdigest()


def judge_options(task):
    """The task catalog, never the submission, controls comparison and output limits."""
    fold, limit = task.get("casefold", False), task.get("output_kib", 64)
    if type(fold) is not bool or type(limit) is not int or not 64 <= limit <= 512:
        raise ValueError("Expected boolean casefold and integer output_kib in [64, 512]")
    return fold, limit


def case_digest(task):
    cases = [
        [{k: c[k] for k in ("input", "output")} for c in task[group]]
        for group in ("public", "hidden")
    ]
    fold, limit = judge_options(task)
    if "python_entry" in task:
        return digest({"python_entry": task["python_entry"], "cases": cases})
    # Keep the original fingerprint for every catalog using the defaults.
    if not fold and limit == 64:
        return digest(cases)
    return digest({"cases": cases, "casefold": fold, "output_kib": limit})


def identities(rows):
    if not rows:
        raise ValueError("Expected at least one record")
    tasks, problems = {}, {}
    for i, row in enumerate(rows, 1):
        for key in ("id", "problem", "split"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Record {i} requires a nonempty string {key}")
        name, text, split = row["id"], row["problem"], row["split"]
        if split not in ("train", "dev", "test"):
            raise ValueError(f"Unknown split for {name}")
        cases = row.get("cases_sha256")
        if "cases_sha256" in row and (
            not isinstance(cases, str) or not re.fullmatch("[0-9a-f]{64}", cases)
        ):
            raise ValueError(f"Invalid cases_sha256 for {name}")
        if tasks.setdefault(name, (text, split, cases)) != (text, split, cases):
            raise ValueError(f"Conflicting task identity for {name}")
        if problems.setdefault(" ".join(text.split()), split) != split:
            raise ValueError("Same problem appears in different splits")


def load_tasks(path):
    return validate_tasks(read_jsonl(path))


def validate_tasks(rows):
    """Validate a complete catalog, including any claimed case fingerprints."""
    identities(rows)
    if len({t["id"] for t in rows}) != len(rows):
        raise ValueError("Duplicate task id")
    for task in rows:
        _, limit = judge_options(task)
        seen = {}
        for key in ("public", "hidden"):
            cases = task.get(key)
            if key == "public" and cases == [] and task["split"] in ("dev", "test"):
                # An explicitly empty list is a first-answer-only evaluation.
                continue
            if not isinstance(cases, list) or not cases:
                raise ValueError(f"{task['id']} requires nonempty {key} cases")
            for case in cases:
                if not isinstance(case, dict) or not all(
                    isinstance(case.get(k), str) for k in ("input", "output")
                ):
                    raise ValueError(f"{task['id']} expects input/output strings")
                if (
                    len(case["input"].encode()) > 1048576
                    or len(case["output"].encode()) > 1024 * limit
                ):
                    raise ValueError(f"Test case exceeds judge size limits for {task['id']}")
                previous = seen.get(case["input"])
                if previous is not None:
                    reason = "Repeated" if previous == case["output"] else "Conflicting"
                    raise ValueError(f"{reason} test input in {task['id']}")
                seen[case["input"]] = case["output"]
        if "python_entry" in task:
            from .function_tasks import validate_function

            validate_function(task)
        if "cases_sha256" in task and task["cases_sha256"] != case_digest(task):
            raise ValueError("Catalog cases_sha256 does not match its tests and judge options")
    return rows


def check_trials(rows):
    identities(rows)
    seen = set()
    for row in rows:
        key = row["id"], row.get("trial")
        if type(key[1]) is not int or key[1] < 0 or key in seen:
            raise ValueError(f"Invalid or duplicate trial {key}")
        strategy = row.get("retry_strategy", "repair")
        if strategy not in RETRY_STRATEGIES or (strategy != "repair" and row.get("repair") is None):
            raise ValueError(f"Invalid retry strategy for {key}")
        seen.add(key)
    return rows


def _verdict(result):
    if not isinstance(result, dict):
        raise ValueError("Missing verdict")
    if result.get("status") not in (
        "pass",
        "wrong_answer",
        "timeout",
        "runtime_error",
        "output_limit",
        "invalid",
    ):
        raise ValueError("Unknown verdict")
    if (
        type(result.get("public_ok")) is not bool
        or not isinstance(result.get("feedback"), str)
        or not isinstance(result.get("code"), str)
    ):
        raise ValueError("Expected public_ok, feedback and code")
    if result["status"] != "invalid" and not result["code"].strip():
        raise ValueError("Missing judged source")
    if result["public_ok"] and result["feedback"]:
        raise ValueError("Only public failures may carry feedback")
    if (result["status"] == "pass" and not result["public_ok"]) or (
        result["status"] == "invalid" and result["public_ok"]
    ):
        raise ValueError("Inconsistent public check flag")


def validate(rows):
    for row in check_trials(rows):
        _verdict(row.get("first"))
        if row.get("repair") is not None:
            if row["first"]["public_ok"] or row["first"]["status"] == "invalid":
                raise ValueError("A repair requires an observable public failure")
            _verdict(row["repair"])
    return rows
