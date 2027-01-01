"""Command-line entry points. The default installation needs only Python."""

import argparse
import json
import shutil
import sys
from pathlib import Path

from . import (
    __version__,
    batch_inference,
    coder,
    failure_pairs,
    function_tasks,
    import_data,
    import_training,
    mutations,
    overlap,
    pair_scores,
    partition,
    rewards,
    seed_compare,
    solutions,
    training,
    verify_data,
)
from .build import SFT_SOURCES, write_pools
from .catalog import import_contests
from .io import RETRY_STRATEGIES, dump, load_tasks, read_jsonl
from .metrics import markdown, report
from .pairs import DPO_CONTEXTS
from .pipeline import run_stage
from .protocol import read_protocol


def new_directory(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=False)


def write_report(
    rows,
    where,
    baseline=None,
    *,
    bootstrap=0,
    seed=17,
    protocols=None,
    strict=False,
    include_code=False,
    pass_at=None,
):
    from .web_report import evaluation_page, repair_examples

    results = report(
        rows,
        baseline,
        bootstrap=bootstrap,
        seed=seed,
        protocols=protocols,
        strict=strict,
        pass_at=pass_at,
    )
    new_directory(where)
    dump(where / "report.json", results)
    (where / "report.md").write_text(markdown(results), encoding="utf-8")
    examples = repair_examples(rows) if include_code else []
    (where / "report.html").write_text(evaluation_page(results, examples), encoding="utf-8")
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
        "training_rows": write_pools(rows, args.out / "train"),
        "report": write_report(rows, args.out / "evaluation"),
    }


def configure():
    parser = argparse.ArgumentParser(
        prog="codeforge", description="Post-train Python code models with execution feedback."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser(
        "init", help="Create an offline example or a live training configuration"
    )
    init.add_argument("directory", type=Path, help="New project directory")
    source = init.add_mutually_exclusive_group()
    source.add_argument(
        "--live",
        action="store_true",
        help="Collect examples from a task catalog and train an adapter",
    )
    source.add_argument(
        "--prepared",
        action="store_true",
        help="Start from labeled rows with a field map and SFT then DPO stages",
    )
    init.add_argument(
        "--format", choices=("json", "yaml"), default="json", help="YAML uses the config extra"
    )
    study = commands.add_parser(
        "experiment", help="Collect, train and compare checkpoints from one config file"
    )
    study.add_argument("--config", type=Path, required=True, help="JSON or YAML experiment")
    study.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the plan without running a model or Docker",
    )
    study.add_argument(
        "--check-tokens",
        action="store_true",
        help="With --dry-run, tokenize each prepared stage using the local model configuration",
    )
    study.add_argument(
        "--tokenizer-only",
        action="store_true",
        help="With --dry-run --until train, check tokens without base or adapter weights",
    )
    study.add_argument(
        "--until",
        choices=("collect", "train", "report"),
        default="report",
        help="Stop after this stage",
    )
    study.add_argument(
        "--resume", action="store_true", help="Verify completed stages and continue unfinished work"
    )
    example = commands.add_parser(
        "demo", help="Replay bundled examples offline, without a model or Docker"
    )
    example.add_argument("--out", type=Path, default=Path("runs/demo"), help="New demo directory")
    check = commands.add_parser("validate", help="Validate a problem catalog and show split sizes")
    check.add_argument("--tasks", type=Path, required=True)
    partition.add_arguments(
        commands.add_parser("split-tasks", help="Reserve source groups together before training")
    )
    overlap.add_arguments(
        commands.add_parser(
            "audit-overlap", help="Flag similar questions or shared tests across splits"
        )
    )
    import_data.add_arguments(
        commands.add_parser(
            "import-data", help="Import JSON, JSONL, CSV or Parquet programming tasks"
        )
    )
    mutations.arguments(
        commands.add_parser(
            "mutate-pairs", help="Propose edited negatives and join judged wrong answers"
        )
    )
    failure_pairs.arguments(
        commands.add_parser(
            "pair-failures",
            help="Join a verified target with a wrong answer and an execution failure",
        )
    )
    import_training.add_arguments(
        commands.add_parser(
            "import-training", help="Map existing SFT or preference records to training JSONL"
        )
    )
    solutions.add_arguments(
        commands.add_parser(
            "import-solutions",
            help="Stage supplied training solutions and optional model attempts for judging",
        )
    )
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
                choices=RETRY_STRATEGIES,
                default="repair",
                help="Retry with code and feedback, feedback only, or just the original problem",
            )
        if name == "run":
            p.add_argument(
                "--retry-adapter",
                type=Path,
                help="Switch to this local LoRA only on observable first-answer failures",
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
                choices=coder.PROFILES,
                default="default",
                help="Chat, prefilled fence, plain LM, original 3B recipe or direct Qwen3.5 code",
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

    batch_inference.arguments(commands)
    function_tasks.arguments(commands)
    rewards.arguments(
        commands.add_parser(
            "judge-rewards", help="Judge one training-only GRPO batch from another host"
        )
    )
    verify_data.arguments(
        commands.add_parser(
            "verify-data", help="Rejudge prepared training labels and rebuild public feedback"
        )
    )
    diagnostic = commands.add_parser(
        "recheck", help="Rejudge distinct passes and timeouts in isolation using one worker"
    )
    diagnostic.add_argument("--tasks", type=Path, required=True, help="Original task catalog")
    diagnostic.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Named judged file with metadata. Repeat for more runs",
    )
    diagnostic.add_argument("--out", type=Path, required=True, help="New private directory")
    diagnostic.add_argument(
        "--status",
        choices=("pass", "timeout"),
        nargs="+",
        default=["pass", "timeout"],
        help="Original verdicts to rerun, defaulting to both",
    )
    diagnostic.add_argument("--first-only", action="store_true", help="Exclude all retries")
    diagnostic.add_argument(
        "--sensitivity",
        action="store_true",
        help="Estimate changes from reruns. Requires both pass and timeout",
    )
    mode = diagnostic.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Count programs without using Docker")
    mode.add_argument("--resume", action="store_true", help="Continue an interrupted recheck")

    audit = commands.add_parser(
        "audit-passes",
        help="Test passing programs on additional hidden cases without new generations",
    )
    audit.add_argument(
        "--tasks", type=Path, required=True, help="Original catalog with the tests used for scoring"
    )
    audit.add_argument(
        "--extra-tasks",
        type=Path,
        required=True,
        help="New hidden cases for some or all of the same tasks",
    )
    audit.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Original judged run with metadata. Repeat to share checks",
    )
    audit.add_argument("--out", type=Path, required=True, help="New private directory")
    audit.add_argument("--first-only", action="store_true", help="Audit first passes only")
    mode = audit.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="Count covered passes without running Docker"
    )
    mode.add_argument("--resume", action="store_true", help="Verify and continue a partial audit")

    data = commands.add_parser(
        "build-data", help="Select train-only SFT, DPO, GRPO and review rows"
    )
    data.add_argument("--input", type=Path, required=True, help="Judged trajectories JSONL")
    data.add_argument("--out", type=Path, required=True, help="New data directory")
    data.add_argument("--per-task", type=int, default=6, help="Cap per training pool and problem")
    data.add_argument(
        "--sft-source",
        choices=SFT_SOURCES,
        default="mixed",
        help="Select first answers, verified repairs or both before the per-task cap",
    )
    data.add_argument(
        "--dpo-context",
        choices=DPO_CONTEXTS,
        default="first",
        help="Choose first-answer, public-error or matched failed-retry comparisons",
    )
    data.add_argument(
        "--max-ratio", type=float, default=1.4, help="Maximum lexical length ratio for DPO"
    )
    pair_scores.arguments(
        commands.add_parser(
            "score-pairs", help="Measure chosen and rejected log probabilities without fitting"
        )
    )
    seed_compare.arguments(
        commands.add_parser("compare-seeds", help="Compare paired training seeds by task or group")
    )
    evaluation = commands.add_parser(
        "evaluate", help="Write split-wise HTML, Markdown and JSON reports"
    )
    evaluation.add_argument("--input", type=Path, required=True, help="Judged trajectories JSONL")
    evaluation.add_argument("--baseline", type=Path, help="Comparable judged trajectories")
    evaluation.add_argument(
        "--pass-at",
        type=int,
        nargs="+",
        metavar="K",
        help="Estimate pass@k on sampled first answers using the recorded decoding schedule",
    )
    evaluation.add_argument(
        "--include-code",
        action="store_true",
        help="Include a few source diffs in the local HTML file. Keep it private",
    )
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
        commands.add_parser("train", help="Fit a local SFT, preference or GRPO LoRA adapter")
    )
    export = commands.add_parser(
        "export-adapter", help="Prepare portable local PEFT files from a CodeForge training run"
    )
    export.add_argument("--adapter", type=Path, required=True, help="Trained adapter directory")
    export.add_argument("--base-id", required=True, help="Public model identifier, e.g. org/model")
    export.add_argument("--out", type=Path, required=True, help="New local adapter directory")
    return parser


def dispatch(args):
    if args.command == "init":
        from .config import initialize

        return initialize(args.directory, args.live, args.format, prepared=args.prepared)
    if args.command == "experiment":
        from .experiment import experiment

        return experiment(
            args.config,
            dry_run=args.dry_run,
            resume=args.resume,
            until=args.until,
            check_tokens=args.check_tokens,
            tokenizer_only=args.tokenizer_only,
        )
    if args.command == "demo":
        return demo(args)
    if args.command == "validate":
        tasks = load_tasks(args.tasks)
        return {s: sum(t["split"] == s for t in tasks) for s in ("train", "dev", "test")}
    if args.command == "prepare-requests":
        return batch_inference.prepare(args)
    if args.command == "predict":
        return batch_inference.predict(args)
    if args.command == "judge-rewards":
        return rewards.score(args)
    if args.command == "split-tasks":
        return partition.run(args)
    if args.command == "audit-overlap":
        return overlap.run(args)
    if args.command == "mutate-pairs":
        return mutations.run(args)
    if args.command == "pair-failures":
        return failure_pairs.run(args)
    if args.command == "import-training":
        return import_training.run(args)
    if args.command == "import-functions":
        return function_tasks.run(args)
    if args.command == "import-data":
        return import_data.run(args)
    if args.command == "import-solutions":
        return solutions.run(args)
    if args.command == "import-codecontests":
        sources = {s: getattr(args, s) for s in ("train", "dev", "test") if getattr(args, s)}
        return import_contests(sources, args.out, args.include_generated, args.limit)
    if args.command == "build-data":
        return write_pools(
            read_jsonl(args.input),
            args.out,
            max_ratio=args.max_ratio,
            per_task=args.per_task,
            sft_source=args.sft_source,
            dpo_context=args.dpo_context,
        )
    if args.command == "verify-data":
        return verify_data.verify(args)
    if args.command == "audit-passes":
        from .audit_passes import audit

        return audit(
            args.tasks,
            args.extra_tasks,
            args.run,
            args.out,
            first_only=args.first_only,
            dry_run=args.dry_run,
            resume=args.resume,
        )
    if args.command == "recheck":
        from .recheck import recheck

        return recheck(
            args.tasks,
            args.run,
            args.out,
            statuses=args.status,
            sensitivity=args.sensitivity,
            first_only=args.first_only,
            dry_run=args.dry_run,
            resume=args.resume,
        )
    if args.command == "score-pairs":
        return pair_scores.run(args)
    if args.command == "compare-seeds":
        return seed_compare.run(args)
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
                include_code=args.include_code,
                pass_at=args.pass_at,
                protocols=(
                    read_protocol(args.input),
                    read_protocol(args.baseline) if args.baseline else {},
                ),
            )
        }
    if args.command == "train":
        return training.train(args)
    if args.command == "export-adapter":
        from .export import export_adapter

        return export_adapter(args.adapter, args.base_id, args.out)
    return run_stage(args)


def main(argv=None):
    args = configure().parse_args(argv)
    try:
        print(json.dumps(dispatch(args), ensure_ascii=False, sort_keys=True))
    except (ValueError, RuntimeError, OSError, FloatingPointError) as exc:
        print(f"codeforge: {exc}", file=sys.stderr)
        return 1
    return 0
