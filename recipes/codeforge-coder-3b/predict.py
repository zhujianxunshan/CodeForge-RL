"""Batched, local dpo43 evaluation. The GPU process never receives test cases."""

import argparse
import hashlib
import json
import os
import time
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

from codeforge import coder
from codeforge.generation import load_local
from codeforge.io import check_trials, digest, dump, read_jsonl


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
    coder.check_model(tok, net)
    adapter_sha = None
    if args.adapter:
        from peft import PeftModel

        adapter_sha = file_hash(args.adapter / "adapter_model.safetensors")
        net = PeftModel.from_pretrained(net, str(args.adapter), local_files_only=True)
    net.eval()
    stage = "repair" if args.repairs else "first"
    meta = {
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
            for r in pending:
                r["text"] = coder.template(tok, r)
                r["length"] = len(tok.encode(r["text"], add_special_tokens=False))
            pending.sort(key=lambda r: (len(r["text"]), r["id"]))
            torch.manual_seed((95171 if args.repairs else args.seed) + trial)
            temperature = 0 if args.repairs or trial == 0 else 0.75
            start = 0
            predictions = []
            while start < len(pending):
                end = min(start + args.batch, len(pending))
                while (
                    end > start + 1
                    and (end - start) * max(v["length"] for v in pending[start:end])
                    > args.token_budget
                ):
                    end -= 1
                predictions.extend(
                    decode_batch(tok, net, pending[start:end], temperature, args.budget)
                )
                start = end
                print(time.strftime("%H:%M:%S"), stage, trial, start, "/", len(pending), flush=True)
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
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--problems", type=Path)
    source.add_argument("--repairs", type=Path)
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
