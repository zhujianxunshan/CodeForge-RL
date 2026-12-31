"""Single-device PEFT training on the same prompts used for sampling."""

import difflib
import inspect
import json
import random
import sys

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from codeforge.prompts import prompt, extract


def load(args):
    cuda = torch.cuda.is_available()
    device = ("cuda" if cuda else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not cuda:
        raise RuntimeError("CUDA is unavailable")
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if not tok.chat_template or tok.eos_token_id is None:
        raise ValueError("Provide a chat tokenizer with a template and EOS token")
    base = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=dtype, use_safetensors=True
    ).to(device)
    if args.adapter:
        if not (args.adapter / "adapter_model.safetensors").is_file():
            raise ValueError("Expected a local PEFT adapter in safetensors format")
        model = PeftModel.from_pretrained(
            base, str(args.adapter), is_trainable=True, local_files_only=True
        )
    else:
        cfg = LoraConfig(task_type="CAUSAL_LM", r=args.rank, lora_alpha=2 * args.rank,
                         target_modules=["q_proj", "v_proj"], lora_dropout=0.0)
        model = get_peft_model(base, cfg)
    # Keep dropout disabled for deterministic reference and rollout probabilities.
    model.eval()
    return tok, model


def encode(tok, row, args):
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": prompt(row)}], tokenize=True,
        add_generation_prompt=True
    )
    if not prefix:
        raise ValueError("Empty prompt")
    item = {"prefix": prefix, "id": row["id"]}
    if args.method == "grpo":
        if len(prefix) + args.max_new_tokens > args.max_length:
            raise ValueError(f"Prompt and rollout budget exceed --max-length for {row['id']}")
        return item

    def answer(code):
        ids = tok.encode("```python\n" + code.rstrip() + "\n```", add_special_tokens=False)
        if tok.eos_token_id in ids:
            raise ValueError(f"EOS inside answer for {row['id']}")
        return ids + [tok.eos_token_id]

    item["target"] = target = answer(row["target"])
    if len(prefix) + len(target) > args.max_length:
        raise ValueError(f"Target exceeds --max-length for {row['id']}")
    if args.method == "dpo":
        item["rejected"] = answer(row["rejected"])
        if item["rejected"] == target or len(prefix) + len(item["rejected"]) > args.max_length:
            raise ValueError(f"Identical or over-budget DPO pair for {row['id']}")
    else:
        item["weights"] = [1.0] * len(target)
        if row["kind"] == "repair":
            old = answer(row["code"])
            if old == target:
                raise ValueError(f"No token changes in repair for {row['id']}")
            # Pure deletions receive supervision on the following target token.
            for op, _, _, i, j in difflib.SequenceMatcher(None, old, target, autojunk=False).get_opcodes():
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
    return out.logits[0, -len(answer):].float()


def log_probs(model, prefix, answer, temperature=1.0):
    scores = logits(model, prefix, answer) / temperature
    return -F.cross_entropy(scores, torch.tensor(answer, device=model.device), reduction="none")


def sft_loss(model, row, penalty):
    scores = logits(model, row["prefix"], row["target"])
    labels = torch.tensor(row["target"], device=model.device)
    weights = scores.new_tensor(row["weights"])
    loss = (F.cross_entropy(scores, labels, reduction="none") * weights).sum() / weights.sum()
    if penalty and "divergence" in row:
        i, old = row["divergence"]
        prob = scores[i].softmax(-1)[old]
        loss = loss - penalty * torch.log1p(-prob.clamp_max(1 - 1e-6))
    return loss


def pair_margin(model, row):
    good = log_probs(model, row["prefix"], row["target"]).sum()
    bad = log_probs(model, row["prefix"], row["rejected"]).sum()
    return good - bad


@torch.no_grad()
def sample(model, tok, prefix, args):
    config = GenerationConfig(
        do_sample=True, num_return_sequences=args.samples, max_new_tokens=args.max_new_tokens,
        temperature=args.temperature, top_p=1.0, top_k=0, eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    )
    ids = torch.tensor([prefix], device=model.device)
    # Prevent a checkpoint's sampling defaults from silently changing the policy.
    sequences = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config,
        use_model_defaults=False
    )
    responses = []
    for answer in sequences[:, len(prefix):].tolist():
        if tok.eos_token_id in answer:
            answer = answer[:answer.index(tok.eos_token_id) + 1]
        responses.append(answer)
    return responses


def reward(tok, judge, task, answer):
    if not answer or answer[-1] != tok.eos_token_id:
        return 0
    try:
        program = extract(tok.decode(answer[:-1], skip_special_tokens=True))
    except ValueError:
        return 0
    return int(judge(task, program)["status"] == "pass")


def rollout(model, tok, judge, tasks, row, args):
    responses = sample(model, tok, row["prefix"], args)
    rewards = [reward(tok, judge, tasks[row["id"]], answer) for answer in responses]
    if min(rewards) == max(rewards):
        return []
    values = torch.tensor(rewards, dtype=torch.float32)
    advantages = (values - values.mean()) / values.std(unbiased=False)
    return [(row["prefix"], answer, adv) for answer, adv in zip(responses, advantages.tolist())]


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


def run(args, rows, tasks):
    from codeforge.judge import DockerJudge

    judge = DockerJudge(image=args.image, timeout=args.timeout) if args.method == "grpo" else None
    if judge is not None:
        judge.preflight()
    tok, model = load(args)
    context = getattr(model.config, "max_position_embeddings", None)
    if context:
        args.max_length = min(args.max_length, context)
    data = [encode(tok, row, args) for row in rows]
    if args.method == "dpo":
        # Score before any updates, including when continuing an existing adapter.
        with torch.no_grad():
            for row in data:
                row["reference"] = pair_margin(model, row).item()

    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = random.Random(args.seed)
    steps = 0
    for epoch in range(args.epochs):
        rng.shuffle(data)
        for start in range(0, len(data), args.batch):
            batch = data[start:start + args.batch]
            if args.method == "grpo":
                samples = []
                for row in batch:
                    samples.extend(rollout(model, tok, judge, tasks, row, args))
                if samples:
                    grpo_batch(model, optimizer, samples, args)
                    steps += 2
                stats = {"mixed_groups": len(samples) // args.samples}
            else:
                total = 0.0
                for row in batch:
                    if args.method == "sft":
                        loss = sft_loss(model, row, args.copy_penalty)
                    else:
                        margin = pair_margin(model, row) - row["reference"]
                        loss = F.softplus(-args.beta * margin)
                    (loss / len(batch)).backward()
                    total += loss.item()
                step(model, optimizer)
                steps += 1
                stats = {"loss": total / len(batch)}
            print(json.dumps(dict(epoch=epoch + 1, steps=steps, **stats)), file=sys.stderr, flush=True)

    if not steps:
        raise ValueError("No mixed-reward groups. GRPO performed no updates")
    if any(not torch.isfinite(p).all() for p in params):
        raise FloatingPointError("Non-finite adapter parameters")
    args.out.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.out, safe_serialization=True)
    result = {"method": args.method, "rows": len(data), "steps": steps,
              "trainable": sum(p.numel() for p in params), "out": str(args.out)}
    return result
