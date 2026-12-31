"""Single-device PEFT training on the same prompts used for sampling."""

import difflib
import hashlib
import inspect
import json
import math
import random
import sys
from collections import Counter
from contextlib import nullcontext
from importlib.metadata import version

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F
from transformers import GenerationConfig

from codeforge import __version__, coder
from codeforge.generation import load_local
from codeforge.io import case_digest, digest, dump
from codeforge.prompts import extract, prompt


def load(args):
    from . import defaults

    defaults(args)
    cuda = torch.cuda.is_available()
    device = ("cuda" if cuda else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not cuda:
        raise RuntimeError("CUDA is unavailable")
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    torch.manual_seed(args.seed)
    tok, base = load_local(args.model, device, dtype)
    if args.profile == "coder-3b":
        coder.check_model(tok, base)
        if device == "cuda" and dtype != torch.bfloat16:
            raise ValueError("coder-3b on CUDA requires BF16 support")
    if args.adapter:
        if not (args.adapter / "adapter_model.safetensors").is_file():
            raise ValueError("Expected a local PEFT adapter in safetensors format")
        model = PeftModel.from_pretrained(
            base, str(args.adapter), is_trainable=True, local_files_only=True
        )
    else:
        cfg = LoraConfig(
            task_type="CAUSAL_LM",
            r=args.rank,
            lora_alpha=2 * args.rank,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.0,
        )
        model = get_peft_model(base, cfg)
    # Keep dropout disabled for deterministic reference and rollout probabilities.
    model.eval()
    if args.profile == "coder-3b":
        cfg = model.peft_config["default"]
        if (
            cfg.r != 16
            or cfg.lora_alpha != 32
            or cfg.lora_dropout != 0
            or set(cfg.target_modules) != {"q_proj", "v_proj"}
        ):
            raise ValueError("coder-3b requires rank 16 q/v LoRA with alpha 32 and no dropout")
    return tok, model


def encode(tok, row, args):
    profile = args.profile == "coder-3b"
    if profile:
        prefix = tok.encode(coder.template(tok, row), add_special_tokens=False)
    else:
        prefix = tok.apply_chat_template(
            [{"role": "user", "content": prompt(row)}], tokenize=True, add_generation_prompt=True
        )
    if not prefix:
        raise ValueError("Empty prompt")
    item = {"prefix": prefix, "id": row["id"]}
    if args.method == "grpo":
        if len(prefix) + args.max_new_tokens > args.max_length:
            raise ValueError(f"Prompt and rollout budget exceed --max-length for {row['id']}")
        return item

    def answer(code):
        text = code if profile else coder.OPENING + code.rstrip()
        ids = tok.encode(text + "\n```", add_special_tokens=False)
        if tok.eos_token_id in ids or (profile and tok.pad_token_id in ids):
            raise ValueError(f"Reserved token inside answer for {row['id']}")
        return ids + [tok.eos_token_id]

    item["target"] = target = answer(row["target"])
    if len(prefix) + len(target) > args.max_length or (profile and len(target) > 769):
        raise ValueError(f"Target exceeds --max-length for {row['id']}")
    if args.method == "dpo":
        item["rejected"] = answer(row["rejected"])
        if (
            item["rejected"] == target
            or len(prefix) + len(item["rejected"]) > args.max_length
            or (profile and len(item["rejected"]) > 769)
        ):
            raise ValueError(f"Identical or over-budget DPO pair for {row['id']}")
    else:
        item["weights"] = [1.0] * len(target)
        if row["kind"] == "repair":
            old = answer(row["code"])
            if old == target:
                raise ValueError(f"No token changes in repair for {row['id']}")
            # Pure deletions receive supervision on the following target token.
            for op, _, _, i, j in difflib.SequenceMatcher(
                None, old, target, autojunk=False
            ).get_opcodes():
                if op != "equal":
                    for k in range(i, max(i + 1, j)):
                        item["weights"][min(k, len(target) - 1)] = args.edit_weight
            first = next(k for k, (a, b) in enumerate(zip(old, target)) if a != b)
            item["divergence"] = (first, old[first])
    return item


def logits(model, prefix, answer):
    # Offset by one to predict each completion token. No loss on the prompt.
    ids = torch.tensor([prefix + answer[:-1]], device=model.device)
    params = inspect.signature(model.get_base_model().forward).parameters
    kwargs = {}
    for key in ("logits_to_keep", "num_logits_to_keep"):
        if key in params:
            kwargs[key] = len(answer)
            break
    out = model(input_ids=ids, use_cache=False, **kwargs)
    return out.logits[0, -len(answer) :].float()


def log_probs(model, prefix, answer, temperature=1.0):
    scores = logits(model, prefix, answer) / temperature
    return -F.cross_entropy(scores, torch.tensor(answer, device=model.device), reduction="none")


def sft_loss(model, row, penalty, *, ce_scale=1.0):
    scores = logits(model, row["prefix"], row["target"])
    labels = torch.tensor(row["target"], device=model.device)
    weights = scores.new_tensor(row["weights"])
    loss = (
        ce_scale
        * (F.cross_entropy(scores, labels, reduction="none") * weights).sum()
        / weights.sum()
    )
    if penalty and "divergence" in row:
        i, old = row["divergence"]
        prob = scores[i].softmax(-1)[old]
        loss = loss - penalty * torch.log1p(-prob.clamp_max(1 - 1e-6))
    return loss


def pair_margin(model, row):
    good = log_probs(model, row["prefix"], row["target"]).sum()
    bad = log_probs(model, row["prefix"], row["rejected"]).sum()
    return good - bad


def dpo_loss(model, row, beta):
    """Score the chosen/rejected margin relative to the frozen starting policy."""
    return F.softplus(-beta * (pair_margin(model, row) - row["reference"]))


@torch.no_grad()
def sample(model, tok, prefix, args):
    profile = args.profile == "coder-3b"
    config = GenerationConfig(
        do_sample=True,
        num_return_sequences=args.samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=1.0,
        top_k=0,
        eos_token_id=list(coder.END_IDS) if profile else tok.eos_token_id,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
    )
    ids = torch.tensor([prefix], device=model.device)
    options = {}
    if profile:
        from transformers import StoppingCriteriaList

        stop = coder.fence_stop(tok, len(prefix), args.samples, model.device)
        options["stopping_criteria"] = StoppingCriteriaList([stop])
    # Prevent a checkpoint's sampling defaults from silently changing the policy.
    sequences = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        generation_config=config,
        use_model_defaults=False,
        **options,
    )
    responses = []
    for i, answer in enumerate(sequences[:, len(prefix) :].tolist()):
        if profile:
            answer = answer[: int(stop.done[i]) or len(answer)]
        elif tok.eos_token_id in answer:
            answer = answer[: answer.index(tok.eos_token_id) + 1]
        responses.append(answer)
    return responses


def reward(tok, judge, task, answer, profile="default"):
    if profile == "coder-3b":
        program, _ = coder.decode(tok, answer)
        return int(bool(program) and judge(task, program)["status"] == "pass")
    if not answer or answer[-1] != tok.eos_token_id:
        return 0
    try:
        program = extract(tok.decode(answer[:-1], skip_special_tokens=True))
    except ValueError:
        return 0
    return int(judge(task, program)["status"] == "pass")


def rollout(model, tok, judge, tasks, row, args):
    responses = sample(model, tok, row["prefix"], args)
    rewards = [reward(tok, judge, tasks[row["id"]], answer, args.profile) for answer in responses]
    if min(rewards) == max(rewards):
        return [], sum(rewards)
    values = torch.tensor(rewards, dtype=torch.float32)
    advantages = (values - values.mean()) / values.std(unbiased=False)
    samples = [(row["prefix"], answer, adv) for answer, adv in zip(responses, advantages.tolist())]
    return samples, sum(rewards)


def step(model, optimizer):
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def grpo_batch(model, optimizer, samples, args):
    # First pass stores behavior log probabilities, shared by both policy updates.
    old = []
    for iteration in range(2):
        for i, (prefix, response, advantage) in enumerate(samples):
            lp = log_probs(model, prefix, response, args.temperature)
            if iteration == 0:
                old.append(lp.detach())
            ratio = (lp - old[i]).clamp(-18, 18).exp()
            gain = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
            (-gain.mean() / len(samples)).backward()
        step(model, optimizer)


def _file_hash(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _manifest(args, rows, tasks, model, judge):
    """Record settings and input identities without writing prompts or local paths."""
    keys = ["profile", "seed", "epochs", "batch", "lr", "max_length"]
    keys += {
        "sft": ["edit_weight", "copy_penalty"],
        "dpo": ["beta"],
        "grpo": ["samples", "max_new_tokens", "temperature", "timeout"],
    }[args.method]
    options = {k: getattr(args, k) for k in keys}
    options["rank"] = model.peft_config["default"].r
    options.update(optimizer_options(args))
    options["schedule"] = (
        "warmup_cosine" if args.method == "sft" and args.profile == "coder-3b" else "constant"
    )
    record = {
        "version": __version__,
        "method": args.method,
        "options": options,
        "device": str(model.device),
        "dtype": str(model.dtype),
        "model_type": model.config.model_type,
        "dependencies": {name: version(name) for name in ("torch", "peft", "transformers")},
        "normalized_rows_sha256": digest(rows),
        "kinds": dict(Counter(r["kind"] for r in rows)),
        "parent_adapter_sha256": _file_hash(args.adapter / "adapter_model.safetensors")
        if args.adapter
        else None,
    }
    if tasks:
        ids = sorted({r["id"] for r in rows})
        record["training_cases_sha256"] = digest([(name, case_digest(tasks[name])) for name in ids])
    if judge is not None:
        record["image_id"] = str(judge.image)
    return record


def optimizer_options(args):
    profile = args.profile == "coder-3b"
    return {
        "betas": (0.9, 0.95 if profile else 0.999),
        "weight_decay": 0.01 if profile and args.method == "sft" else 0.0,
    }


def lr_factor(step_number, total):
    warmup = max(2, round(total * 0.07))
    if step_number <= warmup:
        return step_number / warmup
    progress = (step_number - warmup) / max(1, total - warmup)
    return 0.15 + 0.85 * (0.5 + 0.5 * math.cos(math.pi * progress))


def run(args, rows, tasks):
    from codeforge.judge import DockerJudge

    judge = DockerJudge(image=args.image, timeout=args.timeout) if args.method == "grpo" else None
    if judge is not None:
        judge.preflight()
    tok, model = load(args)
    profile = args.profile == "coder-3b"
    precision = (
        coder.evaluation_precision(model, allow_grad=True)
        if profile and model.dtype == torch.bfloat16
        else nullcontext()
    )
    with precision:
        return _fit(args, rows, tasks, tok, model, judge)


def _fit(args, rows, tasks, tok, model, judge):
    profile = args.profile == "coder-3b"
    context = getattr(model.config, "max_position_embeddings", None)
    if context:
        args.max_length = min(args.max_length, context)
    manifest = _manifest(args, rows, tasks, model, judge)
    data = [encode(tok, row, args) for row in rows]
    if args.method == "dpo":
        # Score before any updates, including when continuing an existing adapter.
        with torch.no_grad():
            for row in data:
                row["reference"] = pair_margin(model, row).item()

    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, **optimizer_options(args))
    rng = random.Random(args.seed)
    steps = 0
    totals = Counter()
    for epoch in range(args.epochs):
        if not (profile and args.method == "grpo"):
            rng.shuffle(data)
        for start in range(0, len(data), args.batch):
            batch = data[start : start + args.batch]
            if args.method == "grpo":
                if profile:
                    torch.manual_seed(7211000 + 1000 * args.seed + start // args.batch)
                samples = []
                successes = 0
                for row in batch:
                    group, passed = rollout(model, tok, judge, tasks, row, args)
                    samples.extend(group)
                    successes += passed
                if samples:
                    grpo_batch(model, optimizer, samples, args)
                    steps += 2
                stats = {
                    "mixed_groups": len(samples) // args.samples,
                    "groups": len(batch),
                    "passes": successes,
                    "rollouts": len(batch) * args.samples,
                }
                totals.update(stats)
            else:
                total = 0.0
                if profile and args.method == "sft":
                    batch.sort(key=lambda x: len(x["prefix"]) + len(x["target"]))
                    total_weight = sum(sum(r["weights"]) for r in batch)
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = args.lr * lr_factor(steps + 1, len(data) // args.batch)
                for row in batch:
                    if args.method == "sft":
                        # Normalize CE across all weighted answer tokens in this batch.
                        # The unlikelihood term is averaged per example in both profiles.
                        scale = len(batch) * sum(row["weights"]) / total_weight if profile else 1.0
                        loss = sft_loss(model, row, args.copy_penalty, ce_scale=scale)
                    else:
                        loss = dpo_loss(model, row, args.beta)
                    (loss / len(batch)).backward()
                    total += loss.item()
                step(model, optimizer)
                steps += 1
                stats = {"loss": total / len(batch)}
            print(
                json.dumps(dict(epoch=epoch + 1, steps=steps, **stats)), file=sys.stderr, flush=True
            )

    if not steps:
        raise ValueError(
            f"No mixed-reward groups. {totals['passes']}/{totals['rollouts']} rollouts "
            "passed. GRPO performed no updates"
        )
    if any(not torch.isfinite(p).all() for p in params):
        raise FloatingPointError("Non-finite adapter parameters")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    model.save_pretrained(args.out, safe_serialization=True)
    result = {
        "method": args.method,
        "rows": len(data),
        "steps": steps,
        "trainable": sum(p.numel() for p in params),
        **totals,
    }
    manifest.update(result, adapter_sha256=_file_hash(args.out / "adapter_model.safetensors"))
    dump(args.out / "training.json", manifest)
    return dict(result, out=str(args.out))
