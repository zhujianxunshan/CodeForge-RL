"""Run the same collection, training and evaluation primitives as the individual CLI commands."""

import gc
import json
import math
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from . import __version__, training
from .build import describe_pools, write_pools
from .config import load_config
from .io import digest, dump, identities, load_tasks, read_jsonl, validate
from .metrics import markdown, report
from .pipeline import _model_files, run_stage
from .protocol import check_fixed_adapters, file_hash, manifest, read_protocol, sidecar
from .selection import choose
from .training.coverage import describe as describe_prepared

_FIXTURES = Path(__file__).parent / "fixtures"


def _weights(path):
    """Hash relevant local files once per invocation, including restored timestamps."""
    directory, files = _model_files(path)
    return [directory, {name: file_hash(directory / name) for name, _, _ in files}]


def _input(path):
    if not path.is_file():
        raise ValueError(f"Input file is missing: {path}")
    return [file_hash(path), read_protocol(path)]


def _history(path):
    """Keep numeric training traces only. Imported logs may also contain private text."""
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Training history exceeds 64 MiB")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except RecursionError as exc:
        raise ValueError("Training history is nested too deeply") from exc
    if not isinstance(data, dict) or data.get("method") not in ("sft", "dpo", "grpo"):
        raise ValueError("Expected an SFT, DPO or GRPO training history")
    events = data.get("history")
    if not isinstance(events, list) or not events:
        raise ValueError("Missing batch history in training.json")
    history = []
    steps = 0
    for i, item in enumerate(events, 1):
        if not isinstance(item, dict) or type(item.get("batch")) is not int or item["batch"] != i:
            raise ValueError("Training history needs consecutively numbered batches")
        if data["method"] == "grpo":
            n, p = item.get("rollouts"), item.get("passes")
            if type(n) is not int or type(p) is not int or not 0 <= p <= n or not 0 < n < 10**12:
                raise ValueError("Invalid rollout counts in training history")
            entry = dict(rollouts=n, passes=p)
            increments = (0, 2)
        else:
            loss = item.get("loss")
            if type(loss) not in (int, float) or not 0 <= loss < 1e100 or not math.isfinite(loss):
                raise ValueError("Invalid loss in training history")
            entry = dict(loss=loss)
            increments = (1,)
        if type(item.get("steps")) is not int or item["steps"] - steps not in increments:
            raise ValueError("Inconsistent optimizer steps in training history")
        steps = item["steps"]
        history.append(dict(batch=i, steps=steps, **entry))
    if type(data.get("steps")) is not int or data["steps"] != steps or not steps:
        raise ValueError("Training history and final step count disagree")
    return dict(method=data["method"], steps=steps, history=history)


def _replay(config):
    """The teaching control repeats the exact failed code, using its recorded verdict."""
    if config["mode"] == "demo":
        rows = validate(read_jsonl(_FIXTURES / "trajectories.jsonl"))
        dev = [r for r in rows if r["split"] == "dev"]
        baseline = [dict(r, repair=r["first"]) if r.get("repair") else r for r in dev]
        return [r for r in rows if r["split"] == "train"], baseline, {"recorded": dev}
    records = validate(read_jsonl(config["records"])) if "records" in config else []
    if any(r["split"] != "train" for r in records):
        raise ValueError("Replay records must contain training trajectories only")
    split = config["evaluation"]["split"]
    base = validate(read_jsonl(config["baseline"]))
    candidates = {name: validate(read_jsonl(path)) for name, path in config["checkpoints"].items()}
    for rows in [base, *candidates.values()]:
        if any(r["split"] != split for r in rows):
            raise ValueError(f"Replay comparisons need {split}-only files")
        identities([*records, *rows])
    return records, base, candidates


def _weight_inputs(config):
    sources = {}
    sources["model"] = _weights(config["model"])
    if not any(name.endswith(".safetensors") for name in sources["model"][1]):
        raise ValueError("Use a local base model with safetensors weights")
    adapters = dict(config["checkpoints"])
    if "baseline_adapter" in config:
        adapters["baseline"] = config["baseline_adapter"]
    if "starting_adapter" in config:
        adapters["initial.adapter"] = config["starting_adapter"]
    for name, path in adapters.items():
        sources["adapter:" + name] = _weights(path)
        if not (path / "adapter_model.safetensors").is_file():
            raise ValueError(f"Missing adapter weights for {name}")
        if not (path / "adapter_config.json").is_file():
            raise ValueError(f"Missing adapter configuration for {name}")
    return sources


def _preflight(config, until, *, check_tokens=False, tokenizer_only=False):
    """Check inputs, contracts and expected stage sizes without loading weights or Docker."""
    mode = config["mode"]
    if check_tokens and (
        mode != "live"
        or until == "collect"
        or not config["stages"]
        or any("data" not in stage for stage in config["stages"])
    ):
        raise ValueError("--check-tokens needs prepared training files for every stage")
    prepared_stages = []
    token_budgets = {}
    encoding = None
    ev = config["evaluation"]
    sources = {}
    plan = []
    counts = {}
    if mode == "live":
        tasks = []
        if "tasks" in config:
            sources["tasks"] = file_hash(config["tasks"])
            tasks = load_tasks(config["tasks"])
        elif (
            until != "train"
            or "collect" in config
            or any(s["method"] == "grpo" for s in config["stages"])
        ):
            raise ValueError(
                "A task catalog is required except for prepared SFT or DPO with --until train"
            )
        counts = {
            split: sum(t["split"] == split for t in tasks) for split in ("train", "dev", "test")
        }
        if tokenizer_only:
            if not (config["model"] / "config.json").is_file():
                raise ValueError(
                    "--tokenizer-only requires a local config.json and tokenizer in model"
                )
        else:
            sources.update(_weight_inputs(config))
        if "collect" in config:
            if not counts["train"]:
                raise ValueError("Collection needs training tasks")
            plan.extend(("collect", "build-data"))
        prepared = []
        for stage in config["stages"]:
            if "data" in stage:
                sources["data:" + stage["name"]] = file_hash(stage["data"])
                if "rpo_replay" in stage:
                    sources["rpo_replay:" + stage["name"]] = file_hash(stage["rpo_replay"])
                args = _train_args(config, stage, stage["data"], None, config["output"])
                training.defaults(args)
                rows, _ = training._read_training(args)
                prepared.extend(rows)
                prepared.extend(r["_rpo_replay"] for r in rows if "_rpo_replay" in r)
                prepared_stages.append((stage, rows))
                if args.profile == "coder-3b" and (
                    len(rows) % args.batch
                    or (args.method == "grpo" and any(r["kind"] != "repair" for r in rows))
                ):
                    raise ValueError("coder-3b requires full batches and repair-only GRPO")
                if check_tokens:
                    from .training import preview

                    try:
                        if encoding is None:
                            encoding = preview.load_encoding(args)
                        token_budgets[stage["name"]] = preview.plan(args, rows, encoding=encoding)
                    except ImportError as exc:
                        raise RuntimeError(
                            "Install codeforge-rl[train] to check token lengths"
                        ) from exc
                    except ValueError as exc:
                        raise ValueError(f"Training stage {stage['name']} — {exc}") from exc
            plan.append("train/" + stage["name"])
        if prepared:
            identities(prepared)
            if not tasks:
                counts["train"] = len({r["id"] for r in prepared})
        names = [*config["checkpoints"], *[s["name"] for s in config["stages"]]]
        if until == "collect" and "collect" not in config:
            raise ValueError("No collection stage in this experiment")
        if until == "train" and not config["stages"]:
            raise ValueError("No training stages in this experiment")
        if until == "report" and (not names or not counts[ev["split"]]):
            raise ValueError(
                f"Provide a checkpoint and {ev['split']} tasks for evaluation or stop at an earlier stage with --until"
            )
    else:
        if mode == "demo":
            sources["demo"] = file_hash(_FIXTURES / "trajectories.jsonl")
        else:
            for key in ("baseline", "records"):
                if key in config:
                    sources[key] = _input(config[key])
            for name, path in config["checkpoints"].items():
                sources["checkpoint:" + name] = _input(path)
            for name, path in config["training"].items():
                sources["training:" + name] = file_hash(path)
                _history(path)
        records, base, items = _replay(config)
        names = list(items)
        if records:
            plan.append("build-data")
            counts["train"] = len({r["id"] for r in records})
        counts[ev["split"]] = len({r["id"] for r in base})
        if until == "train" or (until == "collect" and not records):
            raise ValueError("No such stage in this replay")
        preliminary = {
            name: _compare(config, name, rows, base, bootstrap=0) for name, rows in items.items()
        }
        fixed = {}
        for name, path in config.get("fixed", {}).items():
            sources["fixed:" + name] = _input(path)
            fixed[name] = _fixed_replay(config, name, base, bootstrap=0)
        if "select" in config:
            choose(preliminary, config["select"], fixed=fixed)
    if until == "collect":
        plan = plan[: plan.index("build-data") + 1]
    if until == "report":
        plan.extend("evaluate/" + name for name in names)
        if ev.get("fixed_repairs"):
            plan.extend("fixed/" + name for name in names)
        plan.extend("fixed/" + name for name in config.get("fixed", {}))
        if "select" in config:
            plan.append("select")
        plan.append("report")
    result = {
        "mode": mode,
        "output": str(config["output"]),
        "tasks": counts,
        "plan": plan,
        **({"prepared_data": describe_prepared(prepared_stages)} if prepared_stages else {}),
        **({"token_budgets": token_budgets} if check_tokens else {}),
    }
    if tokenizer_only:
        # A portable token preview can never be used as a resume identity.
        result.update(tokenizer_only=True, weights_checked=False)
    else:
        result["fingerprint"] = digest([__version__, config, sources])
    return result


def _files(folder):
    contents = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError("Unexpected symbolic link in experiment result")
        if path.is_file() and path != folder / ".complete.json":
            contents[path.relative_to(folder).as_posix()] = file_hash(path)
    return contents


class _Journal:
    """A step is reusable only after all output files were published together."""

    def __init__(self, config, plan, resume):
        self.root = config["output"]
        self.fingerprint = plan["fingerprint"]
        self.resume = resume
        marker = self.root / "run.json"
        if resume:
            if (
                not marker.is_file()
                or json.loads(marker.read_text(encoding="utf-8")).get("fingerprint")
                != self.fingerprint
            ):
                raise ValueError("Cannot resume after a change to settings, inputs or model files")
        else:
            self.root.mkdir(parents=True, mode=0o700, exist_ok=False)
            dump(marker, dict(plan, version=__version__))

    def step(self, name, fn, *, journal_trials=False):
        final = self.root / name

        def verify(folder):
            marker = folder / ".complete.json"
            if not self.resume or not marker.is_file():
                raise ValueError(f"Unrecognized output at {folder}")
            record = json.loads(marker.read_text(encoding="utf-8"))
            if record != {"step": name, "fingerprint": self.fingerprint, "files": _files(folder)}:
                raise ValueError(f"Modified experiment output at {folder}")

        if final.is_symlink():
            raise ValueError("Unexpected symbolic link in experiment output")
        if final.exists():
            verify(final)
            return final

        def publish(tmp):
            if (tmp / ".complete.json").exists():
                verify(tmp)
                tmp.rename(final)
                return
            fn(tmp)
            with tempfile.TemporaryDirectory(dir=self.root) as scratch:
                marker = Path(scratch) / "complete.json"
                dump(marker, dict(step=name, fingerprint=self.fingerprint, files=_files(tmp)))
                marker.rename(tmp / ".complete.json")
            tmp.rename(final)

        if journal_trials:
            pending = self.root / ("." + name + ".pending")
            if pending.is_symlink():
                raise ValueError("Unexpected symbolic link in trial journal")
            pending.mkdir(mode=0o700, exist_ok=self.resume)
            publish(pending)
        else:
            with tempfile.TemporaryDirectory(dir=self.root) as directory:
                tmp = Path(directory) / "result"
                tmp.mkdir(mode=0o700)
                publish(tmp)
        return final


@contextmanager
def _lock(folder):
    # The supported execution hosts are Linux and macOS.
    import fcntl

    with (folder / "run.json").open("rb") as marker:
        try:
            fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("This experiment is already running") from exc
        yield


def _args(command, **options):
    from .cli import configure

    argv = [command]
    for key, value in options.items():
        if value is None or value is False:
            continue
        argv.append("--" + key.replace("_", "-"))
        if value is not True:
            argv.append(str(value))
    return configure().parse_args(argv)


def _train_args(config, stage, data, adapter, out):
    options = {k: v for k, v in stage.items() if k not in ("name", "data", "checkpoint_every")}
    return _args(
        "train",
        model=config["model"],
        device=config["device"],
        profile=config["profile"],
        data=data,
        tasks=config.get("tasks"),
        adapter=adapter,
        out=out,
        **config["judge"],
        **options,
    )


def _collect(run, config, name, adapter=None, *, training_split=False, first=None, raw=None):
    section = config["collect" if training_split else "evaluation"]
    command = "judge" if raw else ("repair" if first else "run")
    options = {}
    if command != "repair":
        options.update(config["judge"])
    if command != "judge":
        options.update(
            model=config["model"],
            adapter=adapter,
            profile=config["profile"],
            device=config["device"],
        )
        for key in ("seed", "temperature", "max_new_tokens", "strategy"):
            if key in section:
                options[key] = section[key]
    if command == "run":
        options.update(
            samples=section.get("samples", 1), split="train" if training_split else section["split"]
        )
    elif command == "repair":
        options.update(input=first)
    else:
        options.update(input=raw, first_verdicts=first)

    def execute(folder):
        out = folder / "rows.jsonl"
        partial = folder / "rows.jsonl.partial"
        if run.resume:
            # The trial runner publishes the sidecar before the JSONL. A crash can
            # interrupt either link, cleanup, or the outer directory rename.
            if any(p.is_symlink() for p in (out, sidecar(out), partial)):
                raise ValueError("Unexpected symbolic link in pending trials")
            if out.exists():
                if not read_protocol(out):
                    raise ValueError("Missing metadata for completed pending trials")
                if partial.is_dir():
                    shutil.rmtree(partial)
                return
        args = _args(
            command,
            tasks=config["tasks"],
            out=out,
            resume=run.resume and partial.exists(),
            **options,
        )
        run_stage(args)
        gc.collect()

    return run.step(name, execute, journal_trials=True) / "rows.jsonl"


def _build(run, rows, settings):
    def execute(folder):
        write_pools(
            rows,
            folder,
            create=False,
            per_task=settings.get("per_task", 6),
            max_ratio=settings.get("max_ratio", 1.4),
            sft_source=settings.get("sft_source", "mixed"),
            dpo_context=settings.get("dpo_context", "first"),
        )

    folder = run.step("data", execute)
    return json.loads((folder / "audit.json").read_text(encoding="utf-8"))


def _fit(run, config, stage, adapter):
    data = stage.get("data", run.root / "data" / (stage["method"] + ".jsonl"))
    if not data.is_file() or not data.stat().st_size:
        raise ValueError(
            f"No {stage['method']} examples. Inspect data/counts.json and increase collection diversity"
        )

    key = "train-" + stage["name"]
    snapshot = run.root / ("." + key + ".safetensors")
    trained = False

    def execute(folder):
        nonlocal trained
        args = _train_args(config, stage, data, adapter, folder / "adapter")
        if "checkpoint_every" in stage:
            args.checkpoint_every = stage["checkpoint_every"]
            args.checkpoint_path = snapshot
            args.checkpoint_id = digest([run.fingerprint, key])
        training.train(args)
        trained = True
        gc.collect()

    result = run.step(key, execute) / "adapter"
    # Keep the recovery point until the entire stage has committed successfully.
    if trained and "checkpoint_every" in stage:
        snapshot.unlink(missing_ok=True)
    return result, json.loads((result / "training.json").read_text(encoding="utf-8"))


def _freeze(run, base):
    def execute(folder):
        path = folder / "first.jsonl"
        rows = [dict(r, repair=None) for r in read_jsonl(base)]
        for row in rows:
            row.pop("retry_strategy", None)
        dump(path, validate(rows), lines=True)
        protocol = dict(
            read_protocol(base),
            strategy="none",
            retry_decode=None,
            retry_judge=None,
            conditioned_on=None,
        )
        dump(sidecar(path), manifest(path, protocol))

    return run.step("frozen", execute) / "first.jsonl"


def _compare(config, name, rows, base, *, paths=None, bootstrap=None):
    ev = config["evaluation"]
    if config["mode"] == "replay" and not paths:
        paths = config["checkpoints"][name], config["baseline"]
    protocols = tuple(read_protocol(p) for p in paths) if paths else None
    return report(
        rows,
        base,
        strict=ev["strict"],
        seed=ev["seed"],
        protocols=protocols,
        pass_at=ev.get("pass_at"),
        bootstrap=ev["bootstrap"] if bootstrap is None else bootstrap,
    )


def _fixed_replay(config, name, base, *, bootstrap=None):
    file = config["fixed"][name]
    baseline = read_protocol(config["baseline"])
    candidate = read_protocol(config["checkpoints"][name])
    fixed = read_protocol(file)
    check_fixed_adapters(baseline, candidate, fixed)
    if "max_fixed_repair_drop_pp" in config.get("select", {}):
        # A candidate may solve everything on its own, leaving no own retry to identify it.
        # Its first-answer identity is still required to verify the fixed repairer.
        for record in (baseline, candidate, fixed):
            if "lora" not in (record.get("first_decode") or {}) or (
                record.get("retry_decode") and "lora" not in record["retry_decode"]
            ):
                raise ValueError("Fixed repair selection needs explicit LoRA identities")
        if (
            "lora" not in (fixed.get("retry_decode") or {})
            or fixed["retry_decode"]["lora"] != candidate["first_decode"]["lora"]
        ):
            raise ValueError("Fixed repair selection needs the candidate checkpoint for retries")
    item = _compare(
        config, name, read_jsonl(file), base, paths=(file, config["baseline"]), bootstrap=bootstrap
    )
    if not item["splits"][config["evaluation"]["split"]]["comparison"]["fixed_repairs"]:
        raise ValueError(
            "A fixed replay needs identical failures, public feedback and a matching repair mask"
        )
    return item


def _save(folder, summary, examples):
    from .web_report import experiment_page

    dump(folder / "report.json", summary)
    text = ["# CodeForge experiment", ""]
    if summary["mode"] == "demo":
        text.extend(["Handwritten teaching example. No model was trained or evaluated.", ""])
    if summary.get("baseline_adapter"):
        text.extend(
            ["The baseline uses a separate adapter for first answers and its own repairs.", ""]
        )
    if summary.get("fixed_unavailable"):
        text.extend(["The baseline had no observable failures for a fixed repair comparison.", ""])
    if "data_audit" in summary:
        text.extend([" ".join(describe_pools(summary["data_audit"])), ""])
    if "selection" in summary:
        pick = summary["selection"]
        text.extend(["Development choice — " + pick["selected"], ""])
        if "max_fixed_repair_drop_pp" in pick["policy"]:
            limit = pick["policy"]["max_fixed_repair_drop_pp"]
            text.extend(
                [f"Maximum allowed loss on fixed repairs is {limit:g} percentage points.", ""]
            )
            for name, row in pick["decisions"].items():
                change = row["fixed_repair_delta_pp"]
                value = "unavailable" if change is None else f"{change:+.2f} pp"
                reason = ", ".join(row["reasons"]) or "eligible"
                text.append(f"- {name} · task-mean fixed repair change {value} · {reason}")
            text.append("")
    for group in ("comparisons", "fixed"):
        for name, item in summary[group].items():
            text.extend(
                [
                    "## " + name + (" on frozen failures" if group == "fixed" else ""),
                    "",
                    markdown(item).replace("# CodeForge evaluation\n", "", 1),
                ]
            )
    (folder / "report.md").write_text("\n".join(text), encoding="utf-8")
    (folder / "report.html").write_text(experiment_page(summary, examples), encoding="utf-8")


def _execute(config, run, until):
    from .web_report import repair_examples

    mode = config["mode"]
    ev = config["evaluation"]
    summary = {"mode": mode, "version": __version__, "training": {}, "comparisons": {}, "fixed": {}}
    examples = {}
    if mode == "live":
        if "collect" in config:
            path = _collect(
                run, config, "collection", config.get("starting_adapter"), training_split=True
            )
            summary["data_audit"] = _build(run, read_jsonl(path), config["collect"])
        if until == "collect":
            return
        adapters = dict(config["checkpoints"])
        parent = config.get("starting_adapter")
        for stage in config["stages"]:
            name = stage["name"]
            parent, summary["training"][name] = _fit(run, config, stage, parent)
            adapters[name] = parent
        if until == "train":
            return
        if "baseline_adapter" in config:
            summary["baseline_adapter"] = True
        base_path = _collect(run, config, "base", config.get("baseline_adapter"))
        base = read_jsonl(base_path)
        frozen = None
        if ev["fixed_repairs"]:
            if any(r.get("repair") is not None for r in base):
                frozen = _freeze(run, base_path)
            else:
                summary["fixed_unavailable"] = "no_observable_failures"
        for name, adapter in adapters.items():
            path = _collect(run, config, "eval-" + name, adapter)
            rows = read_jsonl(path)
            summary["comparisons"][name] = _compare(
                config, name, rows, base, paths=(path, base_path)
            )
            if ev["include_code"]:
                examples[name] = repair_examples(rows)
            if frozen:
                raw = _collect(run, config, "retry-" + name, adapter, first=frozen)
                fixed = _collect(run, config, "fixed-" + name, first=frozen, raw=raw)
                summary["fixed"][name] = _compare(
                    config, name, read_jsonl(fixed), base, paths=(fixed, base_path)
                )
    else:
        records, base, candidates = _replay(config)
        summary["training"] = {k: _history(v) for k, v in config.get("training", {}).items()}
        if records:
            summary["data_audit"] = _build(run, records, {})
        if until == "collect":
            return
        for name, rows in candidates.items():
            summary["comparisons"][name] = _compare(config, name, rows, base)
            if ev["include_code"]:
                examples[name] = repair_examples(rows)
        for name in config.get("fixed", {}):
            summary["fixed"][name] = _fixed_replay(config, name, base)
    if "data_audit" in summary:
        summary["counts"] = summary["data_audit"]["rows"]
    if "select" in config:
        summary["selection"] = choose(
            summary["comparisons"], config["select"], fixed=summary["fixed"]
        )
    run.step("report", lambda folder: _save(folder, summary, examples))


def experiment(
    path, *, dry_run=False, resume=False, until="report", check_tokens=False, tokenizer_only=False
):
    if tokenizer_only:
        if not dry_run or until != "train" or resume:
            raise ValueError("--tokenizer-only requires --dry-run --until train without --resume")
        check_tokens = True
    if check_tokens and not dry_run:
        raise ValueError("--check-tokens requires --dry-run")
    config = load_config(path)
    plan = _preflight(config, until, check_tokens=check_tokens, tokenizer_only=tokenizer_only)
    if dry_run:
        return plan
    run = _Journal(config, plan, resume)
    with _lock(run.root):
        _execute(config, run, until)
    result = dict(output=str(run.root), completed=until)
    if until == "report":
        result["report"] = str(run.root / "report" / "report.html")
    return result
