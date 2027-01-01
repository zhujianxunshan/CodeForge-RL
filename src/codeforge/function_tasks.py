"""Import first-answer Python function tasks. Only the isolated judge runs source text."""

import ast
import gzip
import json
import keyword
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .io import case_digest, digest, dump, validate_tasks

FORMAT = "python-function-v1"
MAX_TEST_BYTES = 65536


def arguments(commands):
    parser = commands.add_parser(
        "import-functions",
        help="Build an evaluation catalog from HumanEval-style Python function tests",
    )
    parser.add_argument("--input", type=Path, required=True, help="JSONL or JSONL.GZ")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="New private task JSONL")


def entry_name(name):
    if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError("Expected a valid Python function name")
    return name


def message(row):
    name = entry_name(row["python_entry"])
    return (
        f"Implement the Python 3 function `{name}` specified below. "
        "Return one Python code block defining the complete function, including any imports. "
        "Use only the standard library. Do not read standard input or print the result. "
        "Keep the signature and return the requested value.\n\n" + row["problem"]
    )


def _marker(name, problem, tests):
    return digest([FORMAT, name, problem, tests])


def _definitions(source):
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, OverflowError) as error:
        raise ValueError("Invalid Python in the function prompt or test") from error
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def validate_function(task):
    """Fail closed on incomplete or modified test harnesses, including direct catalog edits."""
    name = entry_name(task["python_entry"])
    if task["split"] not in ("dev", "test") or task["public"] != [] or len(task["hidden"]) != 1:
        raise ValueError("Function tasks need a single hidden suite and an evaluation split")
    if task.get("casefold", False) or task.get("output_kib", 64) != 64:
        raise ValueError("Function suites use fixed comparison options")
    item = task["hidden"][0]
    prompt = task["problem"]
    tests = item["input"]
    if not all(0 < len(v.encode("utf-8")) <= MAX_TEST_BYTES for v in (prompt, tests)):
        raise ValueError("Function prompt and test must each fit in 64 KiB")
    if item["output"] != _marker(name, prompt, tests):
        raise ValueError("Function prompt, name or test does not match the expected marker")
    if name not in _definitions(prompt):
        raise ValueError("The function stub must define the requested entry point")
    check = _definitions(tests).get("check")
    if (
        not check
        or len(check.args.posonlyargs) + len(check.args.args) != 1
        or check.args.kwonlyargs
        or check.args.vararg
        or check.args.kwarg
        or not any(isinstance(node, ast.Assert) for node in ast.walk(check))
    ):
        raise ValueError("Expected a check(candidate) function containing assertions")


def task_from(row, split):
    keys = ("task_id", "entry_point", "prompt", "test")
    if not isinstance(row, dict) or any(
        not isinstance(row.get(k), str) or not row[k].strip() for k in keys
    ):
        raise ValueError("Expected task_id, entry_point, prompt and test")
    name = entry_name(row["entry_point"])
    prompt, tests = row["prompt"], row["test"]
    task = dict(
        id=row["task_id"],
        split=split,
        problem=prompt,
        python_entry=name,
        public=[],
        hidden=[dict(input=tests, output=_marker(name, prompt, tests))],
    )
    task["cases_sha256"] = case_digest(task)
    return task


def run(args):
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("Output already exists")
    opener = gzip.open if args.input.suffix == ".gz" else open
    tasks = []
    with opener(args.input, "rt", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                tasks.append(task_from(json.loads(line), args.split))
            except ValueError as error:
                raise ValueError(f"Invalid function record {i}") from error
    validate_tasks(tasks)
    args.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=args.out.parent) as directory:
        path = Path(directory) / "tasks.jsonl"
        dump(path, tasks, lines=True)
        path.chmod(0o600)
        os.link(path, args.out)
    return dict(
        tasks=len(tasks),
        format=FORMAT,
        split=args.split,
        sha256=digest(tasks),
        execution_verified=False,
    )


# The following Python source is data for DockerJudge._run_case. Never evaluate
# a prompt, test, reference or submission on the coordinating host. The two
# namespaces avoid accidental shadowing. They are not a security boundary.
_HARNESS = """import contextlib, os, random
entry, prompt, submission, tests, marker = {payload}
public = {{"__name__":"__task__"}}
private = {{"__name__":"__tests__"}}
with open(os.devnull,"w") as sink, contextlib.redirect_stdout(sink):
    exec(compile(prompt, "prompt.py", "exec"), public)
    del public[entry]
    exec(compile(submission, "submission.py", "exec"), public)
    candidate = public[entry]
    if not callable(candidate):
        raise TypeError("Expected a function")
    exec(compile(prompt, "prompt.py", "exec"), private)
    private[entry] = candidate
    random.seed(17)
    exec(compile(tests, "tests.py", "exec"), private)
    try:
        private["check"](candidate)
    except AssertionError:
        marker = "assertion_failed"
print(marker)
"""


def harness(task, code):
    """Return bytes for the container. Never put hidden tests on the candidate's stdin."""
    validate_function(task)
    test = task["hidden"][0]
    fields = (task["python_entry"], task["problem"], code, test["input"], test["output"])
    return _HARNESS.format(payload=repr(fields)).encode("utf-8")
