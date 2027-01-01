"""Local 3B and 7B prediction. Keep test cases on the judge."""

import argparse
import hashlib
import json
import math
import os
import time
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

from codeforge import __version__, coder
from codeforge.generation import load_local
from codeforge.io import RETRY_STRATEGIES, check_trials, digest, dump, read_jsonl


def file_hash(path):
    checksum = hashlib.sha256()
    with path.open("rb") as inp:
        for chunk in iter(lambda: inp.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def model_hash(directory):
    files = {
        f.name: file_hash(f)
        for f in sorted(directory.iterdir())
        if f.is_file() and f.suffix in (".json", ".safetensors", ".txt", ".model", ".jinja")
    }
    if not files:
        raise ValueError("No model files")
    return digest(files)


def check_teacher_requests(rows, has_adapter, is_repair):
    if (
        has_adapter
        or is_repair
        or not rows
        or any(set(r) != {"id", "problem", "split"} or r["split"] != "train" for r in rows)
    ):
        raise ValueError("Use the unadapted 7B teacher only on train problems without test data")


def check_reference_requests(rows, *, repair, trials):
    """Keep the unadapted 7B reference separate from training and teacher collection."""
    columns = {"id", "problem", "split"}
    if repair:
        columns.update(("trial", "code", "feedback"))
    if (
        type(trials) is not int
        or trials != 1
        or not rows
        or any(
            not isinstance(r, dict)
            or set(r) != columns
            or r["split"] not in ("dev", "test")
            or any(not isinstance(r[k], str) or not r[k].strip() for k in columns - {"trial"})
            or (repair and (type(r["trial"]) is not int or r["trial"] != 0))
            for r in rows
        )
        or len({r["split"] for r in rows}) != 1
        or len({r["id"] for r in rows}) != len(rows)
    ):
        raise ValueError("The 7B reference needs one greedy trial on a single dev or test split")


def check_teacher_model(tok, net):
    if (
        tok.eos_token_id != coder.END_IDS[0]
        or tok.pad_token_id != coder.END_IDS[1]
        or net.config.model_type != "qwen2"
        or net.config.num_hidden_layers != 28
        or net.config.hidden_size != 3584
    ):
        raise ValueError("Expected Qwen2.5-Coder-7B-Instruct")


def verify_trial(target, pending, trial):
    marker = target.with_suffix(".sha256")
    if not marker.is_file() or file_hash(target) != marker.read_text(encoding="ascii").strip():
        raise ValueError("Trial checksum mismatch")
    records = read_jsonl(target)
    if len(records) != len(pending) or {(r.get("id"), r.get("trial")) for r in records} != {
        (r["id"], trial) for r in pending
    }:
        raise ValueError("Incomplete trial file")


def requests(rows, trial, repair):
    """Whitelist the information that can enter a chat prompt."""
    items = []
    for row in rows:
        if repair and row["trial"] != trial:
            continue
        data = {
            "id": row["id"],
            "problem": row["problem"],
            "trial": trial,
            "kind": "repair" if repair else "first",
        }
        if repair:
            for name in ("code", "feedback"):
                if not isinstance(row.get(name), str) or not row[name].strip():
                    raise ValueError(f"Missing public repair input {name}")
                data[name] = row[name]
        items.append(data)
    return items


def retry_batches(tok, rows, args):
    """All strategies get the same rows, batch boundaries and per-batch RNG resets."""
    plan = []
    trials = []
    for trial in range(args.trials):
        items = requests(rows, trial, True)
        for item in items:
            first = dict(kind="first", problem=item["problem"])
            rewrite = dict(first, kind="rewrite", feedback=item["feedback"])
            variants = {
                "repair": coder.template(tok, item),
                "rewrite": coder.template(tok, rewrite),
                "resample": coder.template(tok, first),
            }
            item.update(
                text=variants[args.strategy],
                length=max(len(tok.encode(x, add_special_tokens=False)) for x in variants.values()),
                order=len(variants["repair"]),
            )
            # The decoder only receives the selected text. All outputs occupy the retry slot.
            for key in ("feedback", "code", "problem"):
                del item[key]
        items.sort(key=lambda r: (r["order"], r["id"]))
        batches = []
        for start, group in partition(items, args.batch, args.token_budget):
            seed = int(digest(["retry-v1", args.seed, trial, start])[:15], 16)
            batches.append((seed, group))
            plan.append([trial, seed, [r["id"] for r in group]])
        trials.append(batches)
    return trials, digest(plan)


def partition(items, batch, token_budget):
    start = 0
    while start < len(items):
        end = min(start + batch, len(items))
        while (
            end > start + 1
            and (end - start) * max(v["length"] for v in items[start:end]) > token_budget
        ):
            end -= 1
        yield start, items[start:end]
        start = end


def decode_batch(tok, net, rows, temperature, budget):
    from transformers import GenerationConfig, StoppingCriteriaList

    x = tok(
        [r["text"] for r in rows], padding=True, return_tensors="pt", add_special_tokens=False
    ).to(net.device)
    width = x.input_ids.shape[1]
    if width + budget > net.config.max_position_embeddings:
        raise ValueError("Input plus completion budget exceeds model context")
    stop = coder.fence_stop(tok, width, len(rows), net.device)
    sampling = {"temperature": temperature, "top_k": 0, "top_p": 1.0} if temperature else {}
    config = GenerationConfig(
        max_new_tokens=budget,
        do_sample=bool(temperature),
        **sampling,
        eos_token_id=list(coder.END_IDS),
        pad_token_id=tok.pad_token_id,
        use_cache=True,
    )
    out = net.generate(
        **x,
        generation_config=config,
        use_model_defaults=False,
        stopping_criteria=StoppingCriteriaList([stop]),
    )
    records = []
    for row, tokens, end in zip(rows, out[:, width:].tolist(), stop.done.tolist()):
        ids = tokens[: end or len(tokens)]
        program, reason = coder.decode(tok, ids)
        records.append(
            {
                "id": row["id"],
                "trial": row["trial"],
                "repair" if row["kind"] == "repair" else "first": program,
                "tokens_out": len(ids),
                "stop": reason,
            }
        )
    return records


def run(args):
    import torch

    if (args.strategy and not args.repairs) or (args.retry_temperature and not args.strategy):
        raise ValueError("Use --strategy with --repairs for controlled retries")
    if not math.isfinite(args.retry_temperature) or args.retry_temperature < 0:
        raise ValueError("Retry temperature must be finite and nonnegative")
    if args.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise ValueError("This CUDA recipe requires BF16")
    if not args.model.is_dir() or not 1 <= args.batch <= 64 or not 1 <= args.trials <= 100:
        raise ValueError("Check model directory, batch size and trial count")
    if not 1 <= args.budget <= 4096 or args.token_budget < 1:
        raise ValueError("Invalid token budget")
    if args.adapter and not (args.adapter / "adapter_model.safetensors").is_file():
        raise ValueError("Supply a local PEFT adapter with safetensors")
    path = args.repairs or args.problems
    rows = read_jsonl(path)
    if not rows:
        raise ValueError("Input is empty")
    teacher = getattr(args, "teacher_7b", False)
    reference = getattr(args, "reference_7b", False)
    if reference:
        if teacher or args.adapter or args.strategy:
            raise ValueError("The 7B reference uses the original model and standard greedy retries")
        check_reference_requests(rows, repair=bool(args.repairs), trials=args.trials)
    if teacher:
        check_teacher_requests(rows, bool(args.adapter), bool(args.repairs))
    if args.repairs:
        check_trials(rows)
        if any(row["trial"] >= args.trials for row in rows):
            raise ValueError("Repair trial exceeds the requested count")
    else:
        check_trials([dict(row, trial=0) for row in rows])
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    torch.manual_seed(args.seed)
    tok, net = load_local(args.model, args.device, dtype)
    tok.padding_side = "left"
    if teacher or reference:
        check_teacher_model(tok, net)
    else:
        coder.check_model(tok, net)
    adapter_sha = None
    if args.adapter:
        from peft import PeftModel

        adapter_sha = file_hash(args.adapter / "adapter_model.safetensors")
        net = PeftModel.from_pretrained(net, str(args.adapter), local_files_only=True)
    net.eval()
    stage = "repair" if args.repairs else "first"
    meta = {
        "codeforge_version": __version__,
        "schedule": "greedy" if args.repairs or args.trials == 1 else "greedy-then-sample",
        "temperature": 0.0 if args.repairs or args.trials == 1 else 0.75,
        "effective_seed": 95171 if args.repairs else args.seed,
        "stage": stage,
        "input_sha256": digest(rows),
        "adapter_sha256": adapter_sha,
        "config_sha256": file_hash(args.model / "config.json"),
        "base_files_sha256": model_hash(args.model),
        "adapter_config_sha256": file_hash(args.adapter / "adapter_config.json")
        if args.adapter
        else None,
        "dependencies": {
            k: version(k)
            for k in (
                ("torch", "transformers", "peft") if args.adapter else ("torch", "transformers")
            )
        },
        "seed": args.seed,
        "trials": args.trials,
        "batch": args.batch,
        "budget": args.budget,
        "token_budget": args.token_budget,
        "device": args.device,
        "dtype": str(dtype),
    }
    if teacher:
        meta["teacher"] = "coder-7b-teacher"
    if reference:
        meta["reference"] = "coder-7b-reference"
    if args.strategy:
        paired, plan_hash = retry_batches(tok, rows, args)
        meta.update(
            strategy=args.strategy,
            plan_sha256=plan_hash,
            effective_seed=args.seed,
            schedule="sample" if args.retry_temperature else "greedy",
            temperature=args.retry_temperature,
        )
    config_file = args.out / "run.json"
    if args.resume:
        if json.loads(config_file.read_text()) != meta:
            raise ValueError("Resume requires matching input, model and generation settings")
    else:
        args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
        dump(config_file, meta)
    print(json.dumps(meta), flush=True)
    mode = (
        coder.evaluation_precision(net) if args.adapter and args.device == "cuda" else nullcontext()
    )
    with torch.inference_mode(), mode:
        for trial in range(args.trials):
            target = args.out / f"{trial:02}.jsonl"
            pending = requests(rows, trial, args.repairs)
            if args.resume and target.exists():
                verify_trial(target, pending, trial)
                continue
            if args.strategy:
                groups = paired[trial]
                temperature = args.retry_temperature
            else:
                for r in pending:
                    r["text"] = coder.template(tok, r)
                    r["length"] = len(tok.encode(r["text"], add_special_tokens=False))
                pending.sort(key=lambda r: (len(r["text"]), r["id"]))
                torch.manual_seed((95171 if args.repairs else args.seed) + trial)
                temperature = 0 if args.repairs or trial == 0 else 0.75
                groups = [
                    (None, group) for _, group in partition(pending, args.batch, args.token_budget)
                ]
            predictions = []
            for seed, group in groups:
                if seed is not None:
                    torch.manual_seed(seed)
                predictions.extend(decode_batch(tok, net, group, temperature, args.budget))
                print(
                    time.strftime("%H:%M:%S"),
                    stage,
                    trial,
                    len(predictions),
                    "/",
                    len(pending),
                    flush=True,
                )
            tmp = target.with_suffix(".tmp")
            if args.resume and tmp.is_file():
                tmp.unlink()
            dump(tmp, predictions, lines=True)
            marker = target.with_suffix(".sha256")
            marker_tmp = target.with_suffix(".sha256.tmp")
            marker_tmp.write_text(file_hash(tmp) + "\n", encoding="ascii")
            os.replace(marker_tmp, marker)
            os.replace(tmp, target)
    print("Finished", stage, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    role = p.add_mutually_exclusive_group()
    role.add_argument(
        "--reference-7b",
        action="store_true",
        help="Measure the unadapted 7B Instruct model on dev or test with --trials 1",
    )
    role.add_argument(
        "--teacher-7b",
        action="store_true",
        help="Collect train-only solutions with Qwen2.5-Coder-7B-Instruct",
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--problems", type=Path)
    source.add_argument("--repairs", type=Path)
    p.add_argument(
        "--strategy",
        choices=RETRY_STRATEGIES,
        help="Enable matched retry batches for a policy study",
    )
    p.add_argument(
        "--retry-temperature",
        type=float,
        default=0.0,
        help="With --strategy, sample retries if positive",
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--trials", type=int, default=9)
    p.add_argument("--seed", type=int, default=71251)
    p.add_argument("--budget", type=int, default=768)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--token-budget", type=int, default=60000)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
