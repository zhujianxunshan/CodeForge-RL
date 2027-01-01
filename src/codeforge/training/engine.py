"""Local PEFT training on the same prompts used for sampling."""

import difflib
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from contextlib import contextmanager, nullcontext
from importlib.metadata import version

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F
from transformers import GenerationConfig

from codeforge import __version__, coder
from codeforge.generation import generation_options, load_local
from codeforge.io import case_digest, digest, dump
from codeforge.prompts import extract, plain_prefix, prompt
from codeforge.rewards import Exchange

from . import batching, contrast, retention, token_guard


def load(args):
    from . import defaults

    defaults(args)
    cuda = torch.cuda.is_available()
    device = ("cuda" if cuda else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not cuda:
        raise RuntimeError("CUDA is unavailable")
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    torch.manual_seed(args.seed)
    tok, base = load_local(
        args.model,
        device,
        dtype,
        plain=args.profile == "plain",
        direct=args.profile == "qwen35-direct",
    )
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
        from codeforge.export import attention_targets

        targets = attention_targets(base, args.profile)
        from transformers.pytorch_utils import Conv1D

        transposed = targets == ["c_attn"] and any(
            name.endswith(".c_attn") and isinstance(module, Conv1D)
            for name, module in base.named_modules()
        )
        cfg = LoraConfig(
            fan_in_fan_out=transposed,
            task_type="CAUSAL_LM",
            r=args.rank,
            lora_alpha=2 * args.rank,
            target_modules=targets,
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


def _prefix(tok, row, args):
    if args.profile == "coder-3b":
        prefix = tok.encode(coder.template(tok, row), add_special_tokens=False)
    elif args.profile in coder.FENCED:
        prefix = coder.fenced_prefix(tok, prompt(row), direct=args.profile == "qwen35-direct")
    elif args.profile == "plain":
        prefix = plain_prefix(tok, prompt(row))
    else:
        prefix = tok.apply_chat_template(
            [{"role": "user", "content": prompt(row)}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
    if not prefix:
        raise ValueError("Empty prompt")
    return prefix


def encode(tok, row, args):
    profile = args.profile == "coder-3b"
    prefix = _prefix(tok, row, args)
    item = {"prefix": prefix, "id": row["id"]}
    if args.method == "grpo":
        if len(prefix) + args.max_new_tokens > args.max_length:
            raise ValueError(f"Prompt and rollout budget exceed --max-length for {row['id']}")
        return item

    def answer(code):
        text = code if profile else code.rstrip()
        if not profile and args.profile not in coder.FENCED:
            text = coder.OPENING + text
        ids = tok.encode(text + "\n```", add_special_tokens=False)
        if tok.eos_token_id in ids or (profile and tok.pad_token_id in ids):
            raise ValueError(f"Reserved token inside answer for {row['id']}")
        return ids + [tok.eos_token_id]

    item["target"] = target = answer(row["target"])
    if len(prefix) + len(target) > args.max_length or (profile and len(target) > 769):
        raise ValueError(f"Target exceeds --max-length for {row['id']}")
    if args.method == "dpo":
        if getattr(args, "rpo_replay", None) is not None:
            label = row["_rpo_replay"]
            item["anchor_prefix"] = _prefix(tok, label, args)
            item["anchor_target"] = replay = answer(label["target"])
            if len(item["anchor_prefix"]) + len(replay) > args.max_length or (
                profile and len(replay) > 769
            ):
                raise ValueError(f"Replay example exceeds --max-length for {label['id']}")
            if label["kind"] == "repair" and answer(label["code"]) == replay:
                raise ValueError(f"Replay repair has no token changes for {label['id']}")
        elif getattr(args, "rpo_anchor", None) == "problem" and row["kind"] == "repair":
            request = {"kind": "first", "problem": row["problem"]}
            item["anchor_prefix"] = _prefix(tok, request, args)
            if len(item["anchor_prefix"]) + len(target) > args.max_length:
                raise ValueError(f"Problem-only prompt exceeds --max-length for {row['id']}")
        item["rejected"] = answer(row["rejected"])
        if (
            item["rejected"] == target
            or len(prefix) + len(item["rejected"]) > args.max_length
            or (profile and len(item["rejected"]) > 769)
        ):
            raise ValueError(f"Identical or over-budget DPO pair for {row['id']}")
        if getattr(args, "paired_negatives", None):
            alt = item["rejected_alt"] = answer(row["rejected_alt"])
            if alt in (target, item["rejected"]):
                raise ValueError(
                    f"Paired answers become identical after tokenization for {row['id']}"
                )
            if len(prefix) + len(alt) > args.max_length or (profile and len(alt) > 769):
                raise ValueError(f"Alternate rejected program exceeds the budget for {row['id']}")
        guard = getattr(args, "rpo_token_guard", None)
        if guard:
            item.update(token_guard.select(item["rejected"], target, guard))
    else:
        item["weights"] = [1.0] * len(target)
        if row["kind"] == "first" and getattr(args, "first_kl", None) is not None:
            item["kl_positions"] = retention.positions(
                len(target), args.first_kl_tokens, args.first_kl_mode
            )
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


def record_encoding(checksum, item):
    """Stream one canonical encoded row before shuffling or adding reference scores."""
    checksum.update(json.dumps(item, sort_keys=True, separators=(",", ":")).encode())
    checksum.update(b"\n")


def logits(model, prefix, answer):
    # Offset by one to predict each completion token. No loss on the prompt.
    ids = torch.tensor([prefix + answer[:-1]], device=model.device)
    params = batching.forward_parameters(model)
    kwargs = {}
    for key in ("logits_to_keep", "num_logits_to_keep"):
        if key in params:
            kwargs[key] = len(answer)
            break
    out = model(input_ids=ids, use_cache=False, **kwargs)
    return out.logits[0, -len(answer) :].float()


def log_probs(model, prefix, answer, temperature=1.0):
    scores = logits(model, prefix, answer) / temperature
    return _log_probs(scores, answer)


def _log_probs(scores, answer):
    return -F.cross_entropy(scores, torch.tensor(answer, device=scores.device), reduction="none")


def sft_loss(model, row, penalty, *, ce_scale=1.0):
    scores = logits(model, row["prefix"], row["target"])
    return _sft_scores(scores, row, penalty, ce_scale)


def _sft_scores(scores, row, penalty, ce_scale, *, loss_type=None):
    labels = torch.tensor(row["target"], device=scores.device)
    weights = scores.new_tensor(row["weights"])
    nll = F.cross_entropy(scores, labels, reduction="none")
    loss = ce_scale * (retention.weighted_nll(nll, loss_type) * weights).sum() / weights.sum()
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


def _preference_term(model, row, args):
    """Score all completions for the same prompt, including their end tokens."""
    if "rejected_alt" in row:
        return contrast.objective(*next(_triples(model, [row])), row, args)
    if args.preference_loss == "dpo":
        return dpo_loss(model, row, args.beta)
    good = log_probs(model, row["prefix"], row["target"])
    bad = log_probs(model, row["prefix"], row["rejected"])
    return _pair_scores(good, bad, row, args)


def _pair_scores(good, bad, row, args):
    if args.preference_loss == "dpo":
        return F.softplus(-args.beta * (good.sum() - bad.sum() - row["reference"]))
    if args.preference_loss == "dpop":
        # Pal et al., Eq. 3. All three differences use sums over answer tokens.
        chosen = good.sum()
        margin = chosen - bad.sum() - row["reference"]
        decline = F.relu(row["reference_chosen"] - chosen)
        return F.softplus(-args.beta * (margin - args.dpop_lambda * decline))
    if args.preference_loss == "simpo":
        return F.softplus(args.simpo_gamma - args.beta * (good.mean() - bad.mean()))
    if args.preference_loss == "rpo":
        margin = good.sum() - bad.sum() - row["reference"]
        relative = F.softplus(-args.beta * margin)
        # A different context needs its own forward after freeing the pair graph.
        if "anchor_prefix" in row:
            return relative
        loss = relative - args.rpo_alpha * good.mean()
        if getattr(args, "rpo_token_guard", None):
            loss = loss + token_guard.penalty(good, row)
        return loss
    raise ValueError("Unknown preference loss")


def _batched_pairs(model, group):
    scores = batching.scores(model, group)
    for i, row in enumerate(group):
        good = _log_probs(scores[2 * i], row["target"])
        bad = _log_probs(scores[2 * i + 1], row["rejected"])
        yield good, bad


def _triples(model, group):
    """Use the same forward shapes for frozen scores and optimizer steps."""
    fields = batching.answer_fields(group[0])
    if len(group) == 1:
        row = group[0]
        yield tuple(log_probs(model, row["prefix"], row[k]) for k in fields)
        return
    scores = batching.scores(model, group)
    for i, row in enumerate(group):
        yield tuple(_log_probs(scores[3 * i + j], row[k]) for j, k in enumerate(fields))


def _references(model, data, budget):
    """Cache both statistics in one frozen pass, including when DPOP needs the chosen sum."""
    groups = batching.groups(data, budget) if budget is not None else ([r] for r in data)
    for group in groups:
        if "rejected_alt" in group[0]:
            results = []
            for chosen, other, alternate in _triples(model, group):
                good = chosen.sum()
                results.append(torch.stack((good - other.sum(), good, good - alternate.sum())))
            for row, values in zip(group, torch.stack(results).tolist()):
                row["reference"], row["reference_chosen"], row["reference_alt"] = values
            continue
        if len(group) == 1:
            row = group[0]
            chosen = log_probs(model, row["prefix"], row["target"])
            other = log_probs(model, row["prefix"], row["rejected"])
            pairs = [(chosen, other)]
        else:
            pairs = list(_batched_pairs(model, group))
        scores = [(a.sum(), b.sum()) for a, b in pairs]
        values = torch.stack([torch.stack((a - b, a)) for a, b in scores])
        for row, (good, _) in zip(group, pairs):
            if "guard_positions" in row:
                row["guard_reference"] = good.detach()[row["guard_positions"]].tolist()
        for row, (margin, chosen) in zip(group, values.tolist()):
            row["reference"] = margin
            row["reference_chosen"] = chosen


def _cache_references(model, data, args, replicas):
    """Compute reference values before fitting, including when resuming a run."""
    budget = args.micro_batch_tokens
    if getattr(args, "reference_batching", None) == "optimizer":
        # Reproduce the single epoch's shuffle without advancing the training RNG.
        # Keep the original dictionaries so the assigned replica can reuse its scores.
        order = list(data)
        random.Random(args.seed).shuffle(order)
        for start in range(0, len(order), args.batch):
            batch = order[start : start + args.batch]
            local = replicas.local(batch) if replicas else batch
            if local:
                _references(model, local, budget)
    elif replicas:
        replicas.references(model, data, budget, _references)
    else:
        _references(model, data, budget)


def _supervised_logits(model, group):
    if len(group) == 1:
        row = group[0]
        return [logits(model, row["prefix"], row["target"])]
    return batching.scores(model, group)


def _retained_sft(model, group, args, scales):
    # Complete the reference pass before constructing any student graph.
    refs = retention.references(model, group, _supervised_logits)
    scores = _supervised_logits(model, group)
    parts = []
    for row, score, ref in zip(group, scores, refs):
        scale = scales[id(row)]
        term = _sft_scores(
            score, row, args.copy_penalty, scale, loss_type=getattr(args, "sft_loss", None)
        )
        if ref is not None:
            term = term + scale * args.first_kl * retention.penalty(score, ref, row)
        parts.append(term)
    return torch.stack(parts).sum()


def _main_term(model, group, args, scales):
    """Return a sum. Divide by the original optimizer batch size before backward."""
    if args.method == "sft":
        return _retained_sft(model, group, args, scales)
    if len(group) == 1:
        return _preference_term(model, group[0], args)
    if "rejected_alt" in group[0]:
        terms = [
            contrast.objective(*scores, row, args)
            for row, scores in zip(group, _triples(model, group))
        ]
    else:
        terms = [
            _pair_scores(good, bad, row, args)
            for row, (good, bad) in zip(group, _batched_pairs(model, group))
        ]
    return torch.stack(terms).sum()


def _problem_terms(model, rows, args):
    """Compute auxiliary likelihoods independently of the frozen preference reference."""
    extra = [
        {"prefix": row["anchor_prefix"], "target": row.get("anchor_target", row["target"])}
        for row in rows
        if "anchor_prefix" in row
    ]
    if not extra:
        return
    for group in batching.groups(extra, getattr(args, "micro_batch_tokens", None) or 1):
        if len(group) == 1:
            row = group[0]
            total = log_probs(model, row["prefix"], row["target"]).mean()
        else:
            total = torch.stack(
                [
                    _log_probs(logits, row["target"]).mean()
                    for row, logits in zip(group, batching.scores(model, group))
                ]
            ).sum()
        yield -args.rpo_alpha * total


def preference_loss(model, row, args):
    """Full single-pair objective, including any external supervision."""
    return sum(_problem_terms(model, [row], args), _preference_term(model, row, args))


def loss_terms(model, group, args, scales):
    """Backpropagate each sum separately, all divided by the same optimizer batch size."""
    yield _main_term(model, group, args, scales)
    if args.method == "dpo":
        yield from _problem_terms(model, group, args)


def batch_loss(model, group, args, scales):
    return sum(loss_terms(model, group, args, scales))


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
    fenced = args.profile in coder.FENCED
    if profile or fenced:
        from transformers import StoppingCriteriaList

        stop = coder.fence_stop(
            tok,
            len(prefix),
            args.samples,
            model.device,
            end_ids=coder.END_IDS if profile else (tok.eos_token_id,),
        )
        options["stopping_criteria"] = StoppingCriteriaList([stop])
    # Prevent a checkpoint's sampling defaults from silently changing the policy.
    sequences = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        generation_config=config,
        **generation_options(),
        **options,
    )
    responses = []
    for i, answer in enumerate(sequences[:, len(prefix) :].tolist()):
        if profile or fenced:
            answer = answer[: int(stop.done[i]) or len(answer)]
        elif tok.eos_token_id in answer:
            answer = answer[: answer.index(tok.eos_token_id) + 1]
        responses.append(answer)
    return responses


def _program(tok, answer, profile):
    if profile == "coder-3b":
        program, _ = coder.decode(tok, answer)
        return program or ""
    if profile in coder.FENCED:
        response = coder.fenced_response(tok, answer)
    elif answer and answer[-1] == tok.eos_token_id:
        response = tok.decode(answer[:-1], skip_special_tokens=True)
    else:
        return ""
    try:
        return extract(response)
    except ValueError:
        return ""


def reward(tok, judge, task, answer, profile="default"):
    program = _program(tok, answer, profile)
    return int(bool(program) and judge(task, program)["status"] == "pass")


def rollout(model, tok, judge, tasks, row, args):
    responses = sample(model, tok, row["prefix"], args)
    rewards = [reward(tok, judge, tasks[row["id"]], answer, args.profile) for answer in responses]
    return _advantages(row, responses, rewards)


def _groups(model, tok, judge, tasks, batch, args):
    if not isinstance(judge, Exchange):
        for row in batch:
            yield rollout(model, tok, judge, tasks, row, args)
        return
    # Generate under the current policy. Keep token IDs on the trainer, including
    # invalid completions that earn a zero but still belong to their original group.
    answers = [sample(model, tok, row["prefix"], args) for row in batch]
    jobs = [
        (row["id"], [_program(tok, answer, args.profile) for answer in responses])
        for row, responses in zip(batch, answers)
    ]
    scores = judge.submit(jobs)
    for row, responses, rewards in zip(batch, answers, scores):
        yield _advantages(row, responses, rewards)


def _advantages(row, responses, rewards):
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
    if args.method == "sft":
        if getattr(args, "sft_loss", None) is not None:
            keys.append("sft_loss")
        if getattr(args, "first_kl", None) is not None:
            keys += ["first_kl", "first_kl_tokens", "first_kl_mode"]
    options = {k: getattr(args, k) for k in keys}
    if getattr(args, "deterministic", False):
        options["deterministic"] = True
        if model.device.type == "cuda":
            options["cublas_workspace_config"] = os.environ["CUBLAS_WORKSPACE_CONFIG"]
    if getattr(args, "devices", 1) > 1:
        options["devices"] = args.devices
        options["backend"] = "gloo" if args.device == "cpu" else "nccl"
    if args.micro_batch_tokens is not None:
        options["micro_batch_tokens"] = args.micro_batch_tokens
    if args.method == "dpo":
        options["preference_loss"] = args.preference_loss
        if getattr(args, "paired_negatives", None):
            options["paired_negatives"] = args.paired_negatives
        if getattr(args, "reference_batching", None):
            options["reference_batching"] = args.reference_batching
        if args.preference_loss == "rpo":
            options["rpo_alpha"] = args.rpo_alpha
            options["rpo_anchor"] = (
                "replay"
                if getattr(args, "rpo_replay", None) is not None
                else getattr(args, "rpo_anchor", None) or "pair"
            )
            if getattr(args, "rpo_token_guard", None):
                options["rpo_token_guard"] = args.rpo_token_guard
        if args.preference_loss == "simpo":
            options["simpo_gamma"] = args.simpo_gamma
        if args.preference_loss == "dpop":
            options["dpop_lambda"] = args.dpop_lambda
    adapter = model.peft_config["default"]
    options["rank"] = adapter.r
    targets = adapter.target_modules
    options["target_modules"] = sorted(targets) if not isinstance(targets, str) else targets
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
        ids = sorted(
            {r["id"] for r in rows} | {r["_rpo_replay"]["id"] for r in rows if "_rpo_replay" in r}
        )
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


@contextmanager
def deterministic_ops(args):
    """Scope strict algorithms to a single fit, including each replica's forward/backward."""
    if not getattr(args, "deterministic", False):
        yield
        return
    cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if cuda and os.getenv("CUBLAS_WORKSPACE_CONFIG") not in (":16:8", ":4096:8"):
        raise ValueError(
            "For --deterministic on CUDA set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python"
        )
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    benchmark = torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)
        torch.backends.cudnn.benchmark = benchmark


def run(args, rows, tasks, *, group=None):
    with deterministic_ops(args):
        return _run(args, rows, tasks, group=group)


def _run(args, rows, tasks, *, group):
    from codeforge.judge import DockerJudge

    judge = None
    if getattr(args, "reward_dir", None) is not None:
        judge = Exchange(args, rows)
    elif args.method == "grpo":
        judge = DockerJudge(image=args.image, timeout=args.timeout)
        judge.preflight()
    tok, model = load(args)
    profile = args.profile == "coder-3b"
    precision = (
        coder.evaluation_precision(model, allow_grad=True)
        if profile and model.dtype == torch.bfloat16
        else nullcontext()
    )
    with precision:
        return _fit(args, rows, tasks, tok, model, judge, replicas=group)


def _fit(args, rows, tasks, tok, model, judge, *, replicas=None):
    from . import sft_prompts

    profile = args.profile == "coder-3b"
    context = getattr(model.config, "max_position_embeddings", None)
    if context:
        args.max_length = min(args.max_length, context)
    manifest = _manifest(args, rows, tasks, model, judge)
    context_mode = getattr(args, "sft_context", None)
    if context_mode:
        rows = sft_prompts(rows, context_mode)
        manifest["options"]["sft_context"] = context_mode
        manifest["prompt_kinds"] = dict(Counter(r["kind"] for r in rows))
        manifest["target_sha256"] = digest([(r["id"], r["target"]) for r in rows])
        manifest["prompt_assignment_sha256"] = digest([(r["id"], r["kind"]) for r in rows])
    data = [encode(tok, row, args) for row in rows]
    if getattr(args, "rpo_token_guard", None):
        manifest["token_guard"] = token_guard.summary(data)
    encoded = hashlib.sha256()
    for item in data:
        record_encoding(encoded, item)
    if args.method == "sft":
        if getattr(args, "first_kl", None) is not None:
            manifest["first_kl"] = retention.summary(data)
        manifest["input_tokens"] = sum(len(r["prefix"]) for r in data)
        manifest["supervised_tokens"] = sum(len(r["target"]) for r in data)
        manifest["target_tokens_sha256"] = digest([r["target"] for r in data])
    if args.method == "dpo":
        fields = batching.answer_fields(data[0])
        manifest["response_pairs_sha256"] = digest(
            [[r["id"], *(r[k] for k in fields)] for r in data]
        )
        manifest["pair_tokens_sha256"] = digest(
            [[r["prefix"], *(r[k] for k in fields)] for r in data]
        )
        manifest["preference_tokens"] = {
            k: sum(len(r[k]) for r in data) for k in ("prefix", *fields)
        }
        if getattr(args, "rpo_replay", None) is not None:
            labels = [r["_rpo_replay"] for r in rows]
            manifest["replay_supervision"] = {
                "rows": len(labels),
                "tasks": len({r["id"] for r in labels}),
                "kinds": dict(Counter(r["kind"] for r in labels)),
                "normalized_rows_sha256": digest(labels),
                "tokens_sha256": digest([[r["anchor_prefix"], r["anchor_target"]] for r in data]),
                "extra_prefix_tokens": sum(len(r["anchor_prefix"]) for r in data),
                "extra_answer_tokens": sum(len(r["anchor_target"]) for r in data),
            }
        elif args.preference_loss == "rpo":
            manifest["chosen_prompt_sha256"] = digest(
                [r.get("anchor_prefix", r["prefix"]) for r in data]
            )
            extra = [r for r in data if "anchor_prefix" in r]
            manifest["problem_supervision"] = {
                "rows": len(extra),
                "extra_prefix_tokens": sum(len(r["anchor_prefix"]) for r in extra),
                "extra_answer_tokens": sum(len(r["target"]) for r in extra),
            }
    params = [param for param in model.parameters() if param.requires_grad]
    if replicas:
        replicas.initialize(params)
    if args.method == "dpo" and args.preference_loss != "simpo":
        # Score before any updates, including when continuing an existing adapter.
        with torch.no_grad():
            _cache_references(model, data, args, replicas)

    optimizer = torch.optim.AdamW(params, lr=args.lr, **optimizer_options(args))
    rng = random.Random(args.seed)
    history = []
    checkpoint = None
    batches = math.ceil(len(data) / args.batch)
    if getattr(args, "checkpoint_every", None):
        from .checkpoint import Checkpoint

        # Reference margins must use the original parent, never the resumed LoRA.
        manifest["options"]["checkpoint_every"] = args.checkpoint_every
        checkpoint = Checkpoint(args, model, optimizer, manifest, replicas, batches)
        history = checkpoint.restore()
        if history and (not replicas or replicas.rank == 0):
            print(f"Restored optimizer after {len(history)} updates", file=sys.stderr, flush=True)
    steps = completed = len(history)
    totals = Counter()
    for epoch in range(args.epochs):
        if not (profile and args.method == "grpo"):
            rng.shuffle(data)
        for start in range(0, len(data), args.batch):
            # Reproduce each epoch shuffle, including the completed prefix.
            if epoch * batches + start // args.batch < completed:
                continue
            batch = data[start : start + args.batch]
            if args.method == "grpo":
                if profile:
                    torch.manual_seed(7211000 + 1000 * args.seed + start // args.batch)
                samples = []
                successes = 0
                for group, passed in _groups(model, tok, judge, tasks, batch, args):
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
                    if not context_mode:
                        batch.sort(key=lambda x: len(x["prefix"]) + len(x["target"]))
                    total_weight = sum(sum(r["weights"]) for r in batch)
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = args.lr * lr_factor(steps + 1, len(data) // args.batch)
                # Keep the original optimizer denominator across uneven microbatches.
                scales = {}
                if args.method == "sft":
                    scales = {
                        id(r): len(batch) * sum(r["weights"]) / total_weight if profile else 1.0
                        for r in batch
                    }
                local = replicas.local(batch) if replicas else batch
                groups = (
                    batching.groups(local, args.micro_batch_tokens)
                    if args.micro_batch_tokens is not None
                    else ([row] for row in local)
                )
                forwards = 0
                extra_forwards = 0
                reference_forwards = 0
                for group in groups:
                    if "first_kl" in manifest:
                        reference_forwards += int(any("kl_positions" in row for row in group))
                    for index, loss in enumerate(loss_terms(model, group, args, scales)):
                        (loss / len(batch)).backward()
                        total += loss.item()
                        extra_forwards += int(index > 0)
                    forwards += 1
                if replicas:
                    total, forwards, extra_forwards = replicas.gradients(
                        params, total, forwards, extra_forwards
                    )
                step(model, optimizer)
                steps += 1
                stats = {"loss": total / len(batch)}
                if "token_guard" in manifest:
                    stats.update(token_guard.counts(batch, local, model.device, replicas))
                if "first_kl" in manifest:
                    stats.update(
                        retention.counts(batch, local, model.device, replicas, reference_forwards)
                    )
                if args.micro_batch_tokens is not None:
                    stats["micro_batches"] = forwards
                if extra_forwards:
                    stats["extra_forwards"] = extra_forwards
            event = dict(epoch=epoch + 1, steps=steps, **stats)
            history.append(dict(event, batch=len(history) + 1, lr=optimizer.param_groups[0]["lr"]))
            if checkpoint:
                checkpoint.save(history)
            if not replicas or replicas.rank == 0:
                print(json.dumps(event), file=sys.stderr, flush=True)

    if not steps:
        raise ValueError(
            f"No mixed-reward groups. {totals['passes']}/{totals['rollouts']} rollouts "
            "passed. GRPO performed no updates"
        )
    if any(not torch.isfinite(p).all() for p in params):
        raise FloatingPointError("Non-finite adapter parameters")
    if replicas and replicas.rank != 0:
        return None
    if "token_guard" in manifest:
        token_guard.finish(manifest["token_guard"], history, args.epochs)
    if "first_kl" in manifest:
        retention.finish(manifest["first_kl"], history, args.epochs)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    # We never resize the vocabulary. PEFT's auto mode can query the Hub
    # for a portable parent's base config even after a local-only load.
    model.save_pretrained(args.out, safe_serialization=True, save_embedding_layers=False)
    result = {
        "method": args.method,
        "rows": len(data),
        "steps": steps,
        "trainable": sum(p.numel() for p in params),
        **totals,
    }
    if isinstance(judge, Exchange):
        manifest["image_id"] = judge.protocol["image_id"]
        manifest["training_cases_sha256"] = digest(
            sorted({(r["id"], r["cases_sha256"]) for r in rows})
        )
        manifest["reward_exchange"] = dict(
            workers=judge.protocol["workers"],
            batches=len(judge.history),
            sha256=digest(judge.history),
        )
    manifest.update(
        result, history=history, adapter_sha256=_file_hash(args.out / "adapter_model.safetensors")
    )
    manifest["encoded_rows_sha256"] = encoded.hexdigest()
    dump(args.out / "training.json", manifest)
    return dict(result, out=str(args.out))
