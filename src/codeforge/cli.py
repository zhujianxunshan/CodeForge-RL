"""Command-line entry points. The default installation needs only Python."""

import argparse
import json
import shutil
import sys
from pathlib import Path

from . import __version__, training
from .build import build
from .catalog import import_contests
from .io import dump, load_tasks, read_jsonl
from .metrics import markdown, report
from .pipeline import run_stage
from .protocol import read_protocol


def new_directory(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=False)


def write_data(rows, where, max_ratio=1.4, per_task=6):
    pools = build(rows, max_ratio=max_ratio, per_task=per_task)
    if not any(pools.values()):
        raise ValueError("No training tasks found. Check the input splits")
    new_directory(where)
    for name, pool in pools.items():
        dump(where / (name + ".jsonl"), pool, lines=True)
    counts = {name: len(pool) for name, pool in pools.items()}
    dump(where / "counts.json", counts)
    return counts


def write_report(rows, where, baseline=None, *, bootstrap=0, seed=17, protocols=None, strict=False):
    results = report(
        rows, baseline, bootstrap=bootstrap, seed=seed, protocols=protocols, strict=strict
    )
    new_directory(where)
    dump(where / "report.json", results)
    (where / "report.md").write_text(markdown(results), encoding="utf-8")
    return str(where / "report.md")


def demo(args):
    fixtures = Path(__file__).parent / "fixtures"
    rows = read_jsonl(fixtures / "trajectories.jsonl")
    new_directory(args.out)
    for filename in ("tasks.jsonl", "candidates.jsonl", "trajectories.jsonl"):
        shutil.copyfile(fixtures / filename, args.out / filename)
    return {
        "source": "bundled examples with recorded verdicts",
        "trials": len(rows),
        "training_rows": write_data(rows, args.out / "train"),
        "report": write_report(rows, args.out / "evaluation"),
    }


def configure():
    parser = argparse.ArgumentParser(
        prog="codeforge", description="Post-train Python code models with execution feedback."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser(
        "demo", help="Replay bundled examples offline, without a model or Docker"
    )
    example.add_argument("--out", type=Path, default=Path("runs/demo"), help="New demo directory")
    check = commands.add_parser("validate", help="Validate a problem catalog and show split sizes")
    check.add_argument("--tasks", type=Path, required=True)
    convert = commands.add_parser(
        "import-codecontests", help="Convert local CodeContests JSONL exports"
    )
    for split in ("train", "dev", "test"):
        convert.add_argument(
            f"--{split}", type=Path, help=f"Local source JSONL for the {split} split"
        )
    convert.add_argument(
        "--include-generated", action="store_true", help="Also use generated tests"
    )
    convert.add_argument("--limit", type=int, help="Take at most this many usable tasks per split")
    convert.add_argument("--out", type=Path, required=True, help="New task catalog JSONL")
    for name, description in (
        ("generate", "Generate independent first answers from a local model"),
        ("judge", "Score Python submissions in Docker"),
        ("repair", "Generate one repair for each public failure in judged data"),
        ("run", "Generate, judge, repair public failures and judge again"),
    ):
        p = commands.add_parser(name, help=description, description=description)
        p.add_argument("--tasks", type=Path, required=True, help="Task catalog JSONL")
        p.add_argument("--out", type=Path, required=True, help="New output JSONL")
        p.add_argument(
            "--resume", action="store_true", help="Reuse completed trials after an interruption"
        )
        if name == "repair":
            p.add_argument(
                "--replace-repairs",
                action="store_true",
                help="Discard earlier repairs and keep first answers fixed",
            )
        if name in ("repair", "run"):
            p.add_argument(
                "--strategy",
                choices=("repair", "resample"),
                default="repair",
                help="Use public feedback or sample a fresh answer to the original problem",
            )
        if name in ("repair", "judge"):
            p.add_argument(
                "--input",
                type=Path,
                required=True,
                help="Judged JSONL" if name == "repair" else "Raw source JSONL",
            )
        else:
            p.add_argument("--samples", type=int, default=1, help="Independent trials per task")
            p.add_argument(
                "--split", choices=("train", "dev", "test"), help="Limit collection to one split"
            )
        if name != "judge":
            p.add_argument(
                "--profile",
                choices=("default", "coder-3b"),
                default="default",
                help="Use the original 3B evaluation prompt and stop rules",
            )
            p.add_argument("--model", type=Path, required=True, help="Local HF chat model")
            p.add_argument("--adapter", type=Path, help="Optional PEFT adapter directory")
            p.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
            p.add_argument(
                "--temperature", type=float, default=0.75, help="Set to zero for greedy decoding"
            )
            p.add_argument("--max-new-tokens", type=int, default=768)
            p.add_argument("--seed", type=int, default=17)
        if name in ("judge", "run"):
            p.add_argument("--image", default="python:3.12-alpine", help="Pre-pulled Docker image")
            p.add_argument(
                "--timeout", type=float, default=3.0, help="Per-case time limit in seconds"
            )
        if name == "judge":
            p.add_argument(
                "--first-verdicts",
                type=Path,
                help="Freeze trusted first judgments and score one retry per public failure",
            )
            p.add_argument(
                "--workers", type=int, default=1, help="Concurrent judge workers, 1 to 32"
            )

    data = commands.add_parser(
        "build-data", help="Select train-only SFT, DPO, GRPO and review rows"
    )
    data.add_argument("--input", type=Path, required=True, help="Judged trajectories JSONL")
    data.add_argument("--out", type=Path, required=True, help="New data directory")
    data.add_argument("--per-task", type=int, default=6, help="Cap per training pool and problem")
    data.add_argument(
        "--max-ratio", type=float, default=1.4, help="Maximum lexical length ratio for DPO"
    )
    evaluation = commands.add_parser(
        "evaluate", help="Write a split-wise Markdown and JSON evaluation"
    )
    evaluation.add_argument("--input", type=Path, required=True, help="Judged trajectories JSONL")
    evaluation.add_argument("--baseline", type=Path, help="Comparable judged trajectories")
    evaluation.add_argument(
        "--strict",
        action="store_true",
        help="Require paired runs with matched settings, test hashes and retry budgets",
    )
    evaluation.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        help="Paired task bootstrap draws for 95%% intervals (0 or 100 to 10000)",
    )
    evaluation.add_argument("--seed", type=int, default=17, help="Paired bootstrap seed")
    evaluation.add_argument("--out", type=Path, required=True, help="New report directory")
    training.add_arguments(
        commands.add_parser("train", help="Fit a local SFT, DPO or GRPO LoRA adapter")
    )
    return parser


def dispatch(args):
    if args.command == "demo":
        return demo(args)
    if args.command == "validate":
        tasks = load_tasks(args.tasks)
        return {s: sum(t["split"] == s for t in tasks) for s in ("train", "dev", "test")}
    if args.command == "import-codecontests":
        sources = {s: getattr(args, s) for s in ("train", "dev", "test") if getattr(args, s)}
        return import_contests(sources, args.out, args.include_generated, args.limit)
    if args.command == "build-data":
        return write_data(read_jsonl(args.input), args.out, args.max_ratio, args.per_task)
    if args.command == "evaluate":
        baseline = read_jsonl(args.baseline) if args.baseline else None
        return {
            "report": write_report(
                read_jsonl(args.input),
                args.out,
                baseline,
                bootstrap=args.bootstrap,
                seed=args.seed,
                strict=args.strict,
                protocols=(
                    read_protocol(args.input),
                    read_protocol(args.baseline) if args.baseline else {},
                ),
            )
        }
    if args.command == "train":
        return training.train(args)
    return run_stage(args)


def main(argv=None):
    args = configure().parse_args(argv)
    try:
        print(json.dumps(dispatch(args), ensure_ascii=False, sort_keys=True))
    except (ValueError, RuntimeError, OSError, FloatingPointError) as exc:
        print(f"codeforge: {exc}", file=sys.stderr)
        return 1
    return 0
