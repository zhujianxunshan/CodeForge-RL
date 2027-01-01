"""Split a private task catalog from batched model inference."""

import json
import math
import os
from argparse import SUPPRESS, Namespace
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from . import __version__, coder, completion_stats, function_tasks
from .io import check_trials, digest, dump, identities, load_tasks, read_jsonl, validate
from .pipeline import _checkpoint, _publish_rows, _recover_metadata, eligible, identity
from .prompts import extract, prompt
from .protocol import _adapter, feedback_fingerprint, file_hash, read_protocol, sidecar


def arguments(commands):
    build = commands.add_parser(
        "prepare-requests", help="Export questions or public failures without test cases"
    )
    build.add_argument("--tasks", type=Path, required=True, help="Private catalog on the judge")
    mode = build.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split", choices=("train", "dev", "test"), help="Request first answers")
    mode.add_argument("--first-verdicts", type=Path, help="Request observable repairs only")
    build.add_argument("--out", type=Path, required=True, help="New request JSONL")

    p = commands.add_parser("predict", help="Batch requests on a separate model host")
    p.add_argument("--input", type=Path, required=True, help="Output of prepare-requests")
    p.add_argument("--model", type=Path, required=True, help="Local Hugging Face model")
    p.add_argument("--adapter", type=Path, help="Local PEFT adapter")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument(
        "--devices",
        type=int,
        default=1,
        help="At most this many local replicas, one complete model per visible GPU or CPU worker",
    )
    p.add_argument("--profile", choices=coder.PROFILES, default="default")
    p.add_argument("--batch-size", type=int, default=8, help="Maximum programs per batch")
    p.add_argument(
        "--max-input-tokens", type=int, default=8192, help="Padded prompt tokens per batch"
    )
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--temperature", type=float, default=0.0, help="Zero for greedy decoding")
    p.add_argument("--samples", type=int, default=1, help="First answers per task")
    p.add_argument("--greedy-first", action="store_true", help="Greedy trial zero before sampling")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out", type=Path, required=True, help="New program JSONL for the judge")
    p.add_argument("--resume", action="store_true", help="Reuse verified complete batches")
    p.add_argument(
        "--diagnostics",
        action="store_true",
        default=SUPPRESS,
        help="Count generated tokens and stop reasons, including rejected completions",
    )


def _validate_requests(rows):
    identities(rows)
    if len({r["split"] for r in rows}) != 1:
        raise ValueError("Use exactly one split per request file")
    retry = "trial" in rows[0]
    fields = {"id", "problem", "split", "cases_sha256"}
    if "python_entry" in rows[0]:
        if retry or rows[0]["split"] == "train":
            raise ValueError("Function tasks support first answers on dev or test only")
        for row in rows:
            function_tasks.entry_name(row.get("python_entry"))
        fields.add("python_entry")
    if retry:
        fields.update(("trial", "code", "feedback"))
    if any(set(r) != fields for r in rows):
        raise ValueError("Use only the fields written by prepare-requests")
    if retry:
        check_trials(rows)
        if any(
            not isinstance(r[k], str) or not r[k].strip()
            for r in rows
            for k in ("code", "feedback")
        ):
            raise ValueError("Expected nonempty failed programs and public feedback")
    elif len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated task in first-answer requests")
    return retry


def prepare(args):
    tasks = {t["id"]: t for t in load_tasks(args.tasks)}
    rows = []
    if args.first_verdicts:
        if not read_protocol(args.first_verdicts).get("first_judge"):
            raise ValueError("Use the original first verdicts with judge metadata")
        first = validate(read_jsonl(args.first_verdicts))
        if len({r["split"] for r in first}) != 1:
            raise ValueError("Use exactly one split per first verdict file")
        for row in first:
            if row["id"] not in tasks or row.get("repair") is not None:
                raise ValueError("Expected first-only verdicts from this task catalog")
            keys = identity(tasks[row["id"]], row["trial"])
            if any(row.get(k) != v for k, v in keys.items()):
                raise ValueError("First verdict does not match the task and test fingerprint")
            answer = row["first"]
            if eligible(answer):
                rows.append(dict(keys, code=answer["code"], feedback=answer["feedback"]))
        if not rows:
            raise ValueError("No observable failures. Use the first verdicts as the final result")
    else:
        for task in tasks.values():
            if task["split"] == args.split:
                item = identity(task, 0)
                del item["trial"]
                rows.append(item)
    retry = _validate_requests(rows)
    args.out.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        source = Path(tmp) / "prompts.jsonl"
        dump(source, rows, lines=True)
        source.chmod(0o600)
        os.link(source, args.out)
    return {
        "requests": len(rows),
        "stage": "repair" if retry else "first",
        "sha256": file_hash(args.out),
    }


def _batches(jobs, tokens, size, limit):
    """Group within a trial so a greedy first draw cannot mix with random draws."""
    part = []
    for i in sorted(
        range(len(jobs)), key=lambda i: (jobs[i]["trial"], len(tokens[i]), jobs[i]["id"])
    ):
        if len(tokens[i]) > limit:
            raise ValueError("One prompt exceeds --max-input-tokens. No input was truncated")
        if part and (
            jobs[part[0]]["trial"] != jobs[i]["trial"]
            or len(part) == size
            or (len(part) + 1) * len(tokens[i]) > limit
        ):
            yield part
            part = []
        part.append(i)
    if part:
        yield part


def _base_digest(args):
    files = {
        p.name: file_hash(p)
        for p in sorted(args.model.iterdir())
        if p.is_file()
        and p.suffix in (".json", ".safetensors", ".txt", ".model", ".jinja", ".tiktoken")
    }
    if not files:
        raise ValueError("Expected local model files")
    return digest(files)


def _settings(args, model, retry, rows):
    schedule = (
        "greedy-then-sample" if args.greedy_first else ("sample" if args.temperature else "greedy")
    )
    decode = dict(
        profile=args.profile,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        version=__version__,
        lora=_adapter(args.adapter),
        batch=dict(
            schedule=schedule,
            trials=args.samples,
            batch=args.batch_size,
            token_budget=args.max_input_tokens,
            device=model.device,
            dtype=model.dtype,
            base_files_sha256=_base_digest(args),
            transformers=version("transformers"),
            torch=version("torch"),
        ),
    )
    if "python_entry" in rows[0]:
        decode["task_format"] = function_tasks.FORMAT
    if args.devices > 1:
        decode["batch"]["devices"] = args.devices
    return dict(
        first_decode=None if retry else decode,
        first_judge=None,
        retry_decode=decode if retry else None,
        retry_judge=None,
        strategy="repair" if retry else "none",
        conditioned_on=feedback_fingerprint(rows) if retry else None,
    )


def _extract(text):
    try:
        return extract(text)
    except ValueError:
        return ""


def _read_batch(path, part, args):
    record = json.loads(path.read_text(encoding="utf-8"))
    answers = record.get("answers") if isinstance(record, dict) else None
    if (
        not isinstance(answers, list)
        or len(answers) != len(part)
        or any(not isinstance(a, str) for a in answers)
    ):
        raise ValueError(f"Corrupted prediction batch at {path}")
    evidence = [part, answers]
    stops = record.get("stops")
    if getattr(args, "diagnostics", False):
        completion_stats.check(stops, len(part), args.profile, args.max_new_tokens)
        evidence.append(stops)
    elif "stops" in record:
        raise ValueError("Unexpected prediction diagnostics")
    if record.get("sha256") != digest(evidence):
        raise ValueError(f"Corrupted prediction batch at {path}")
    return answers, stops


def _pending(args, jobs, tokens, plan, retry, directory):
    """Plan once on the parent. Ranks receive only their token sequences and batch IDs."""
    for index, part in enumerate(plan):
        path = directory / f"{index}.json"
        if path.is_file():
            _read_batch(path, part, args)
            continue
        trial = jobs[part[0]]["trial"]
        seed = int(
            digest(
                [args.seed, "repair" if retry else "first", trial, [jobs[i]["id"] for i in part]]
            )[:8],
            16,
        )
        yield path, part, [tokens[i] for i in part], seed, args.greedy_first and trial == 0


def _generate(model, work, args=None):
    path, part, sequences, seed, greedy = work
    options = {"diagnostics": []} if getattr(args, "diagnostics", False) else {}
    output = model.batch(sequences, seed, greedy=greedy, **options)
    if len(output) != len(part):
        raise ValueError("Expected one completion per request")
    answers = [_extract(x) for x in output]
    temp = path.with_suffix(".tmp")
    if temp.exists():
        temp.unlink()
    record = dict(answers=answers)
    evidence = [part, answers]
    if options:
        stats = options["diagnostics"]
        completion_stats.check(stats, len(part), args.profile, args.max_new_tokens)
        record["stops"] = stats
        evidence.append(stats)
    dump(temp, dict(record, sha256=digest(evidence)))
    os.replace(temp, path)


def predict(args):
    from .generation import load_generator
    from .prediction_workers import check_devices, generate

    if (
        args.out.exists()
        or args.out.is_symlink()
        or sidecar(args.out).is_symlink()
        or (sidecar(args.out).exists() and not args.resume)
    ):
        raise FileExistsError("Prediction output or metadata already exists")
    if min(args.samples, args.batch_size, args.max_input_tokens, args.max_new_tokens) < 1 or not (
        math.isfinite(args.temperature) and 0 <= args.temperature < 1e100
    ):
        raise ValueError("Invalid generation limits")
    rows = read_jsonl(args.input)
    retry = _validate_requests(rows)
    if retry and args.samples != 1:
        raise ValueError("Each observable failure must receive exactly one retry")
    if args.samples > 1 and args.temperature == 0:
        raise ValueError("Multiple first answers require a positive sampling temperature")
    if args.greedy_first and args.samples == 1:
        raise ValueError("--greedy-first requires at least two samples")

    if not hasattr(args, "devices"):
        args = Namespace(**vars(args), devices=1)
    check_devices(args)
    model = load_generator(args)
    protocol = _settings(args, model, retry, rows)
    render = coder.message if args.profile == "coder-3b" else prompt
    if "python_entry" in rows[0]:
        render = function_tasks.message
    jobs = []
    tokens = []
    for r in rows:
        seq = model.encode(render(dict(r, kind="repair" if retry else "first")))
        for trial in range(args.samples):
            jobs.append(identity(r, r.get("trial", trial)))
            tokens.append(seq)
    plan = list(_batches(jobs, tokens, args.batch_size, args.max_input_tokens))
    # The protocol pins replica count for parallel runs. Keep previous one-device
    # checkpoint fingerprints valid when this new argument is absent or set to 1.
    options = Namespace(**{k: v for k, v in vars(args).items() if k != "devices"})
    directory = _checkpoint(options, rows, [jobs, plan], None, protocol)
    _recover_metadata(args, directory)
    work = list(_pending(args, jobs, tokens, plan, retry, directory))
    decode = protocol["retry_decode" if retry else "first_decode"]
    generate(args, model, decode, work)
    field = "repair" if retry else "first"
    records = [None] * len(jobs) if getattr(args, "diagnostics", False) else None
    for n, part in enumerate(plan):
        answers, stops = _read_batch(directory / f"{n}.json", part, args)
        for j, i in enumerate(part):
            jobs[i][field] = answers[j]
            if records is not None:
                records[i] = stops[j]
    check_trials(jobs)
    info = {}
    if records is not None:
        info["diagnostics"] = completion_stats.summarize(records, [r[field] for r in jobs])
    result = _publish_rows(args, jobs, protocol, directory, len(plan))
    return dict(
        result,
        batches=len(plan),
        reused_batches=len(plan) - len(work),
        active_replicas=min(args.devices, len(work)),
        invalid=sum(not r[field] for r in jobs),
        **info,
    )
