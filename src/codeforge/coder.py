"""Shared code prompts, fence handling and the original Qwen2.5-Coder-3B recipe."""

from contextlib import contextmanager
from functools import lru_cache

OPENING = "```python\n"
CLOSING = "```"
END_IDS = (151645, 151643)
PROFILES = ("default", "fenced", "plain", "coder-3b", "qwen35-direct")
FENCED = ("fenced", "qwen35-direct")


def check_direct_config(config):
    """Keep the dense Qwen3.5 text recipe separate from the original 3B controls."""
    if getattr(config, "model_type", None) not in ("qwen3_5", "qwen3_5_text"):
        raise ValueError("qwen35-direct requires a dense Qwen3.5 model")
    return getattr(config, "text_config", config)


def check_model(tok, model):
    if (
        tok.eos_token_id != END_IDS[0]
        or tok.pad_token_id != END_IDS[1]
        or model.config.model_type != "qwen2"
        or model.config.num_hidden_layers != 36
        or model.config.hidden_size != 2048
    ):
        raise ValueError("The coder-3b profile expects Qwen2.5-Coder-3B-Instruct")


def repair_message(row):
    instruction = (
        "Fix the incorrect Python 3 program. It must work for all valid inputs. "
        "Read standard input and write standard output. Use only the standard library. "
        "Return a complete corrected program in a single Python code block without commentary."
    )
    body = (
        row["problem"]
        + "\n\nFailed submission\n```python\n"
        + row["code"]
        + "\n```\n\nExecution feedback\n"
        + row["feedback"]
    )
    return instruction + "\n\n" + body


def message(row):
    kind = row.get("kind", "repair")
    if kind == "first":
        text = (
            "Solve the following programming problem. Write a complete Python 3 program "
            "that reads standard input and writes standard output. Use only the standard "
            "library. Return a single Python code block without commentary.\n\n" + row["problem"]
        )
    elif kind == "rewrite":
        text = (
            "Solve the programming problem again from scratch. The previous attempt was "
            "incorrect. Check the input format, algorithm and all edge cases before "
            "responding. Write only the complete Python 3 program in one code block, "
            "using standard input and output. Use only the standard library.\n\n"
            + row["problem"]
            + "\n\nExecution feedback from the previous attempt\n"
            + row["feedback"]
        )
    elif kind == "repair":
        text = repair_message(row)
    else:
        raise ValueError(kind)
    return text


def template(tok, row):
    text = tok.apply_chat_template(
        [{"role": "user", "content": message(row)}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return text + OPENING


def fenced_prefix(tok, user_message, *, direct=False):
    """Use the same assistant opening at inference and in the training loss."""
    chat = [{"role": "user", "content": user_message}]
    options = {"enable_thinking": False} if direct else {}
    text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, **options)
    if direct and not text.rstrip().endswith("<|im_start|>assistant\n<think>\n\n</think>"):
        raise ValueError(
            "qwen35-direct requires a chat template that closes the empty thinking block"
        )
    return tok.encode(text + OPENING, add_special_tokens=False)


def fenced_response(tok, answer):
    """Restore the prefilled opener. The strict parser still requires a closing line."""
    if tok.eos_token_id in answer:
        answer = answer[: answer.index(tok.eos_token_id)]
    text = tok.decode(answer, skip_special_tokens=True)
    return OPENING + text if CLOSING in text else ""


def decode(tok, ids):
    """Cropped after the first stop marker. A truncated program is ineligible."""
    for i, value in enumerate(ids):
        if value in END_IDS:
            ids = ids[: i + 1]
            break
    text = tok.decode(ids, skip_special_tokens=True)
    if CLOSING not in text and (not ids or ids[-1] not in END_IDS):
        return "", "length"
    code = text.partition(CLOSING)[0].strip()
    if not code or len(code.encode()) > 131072 or "\x00" in code:
        return "", "invalid"
    return code, "fence" if CLOSING in text else "eos"


@lru_cache(maxsize=2)
def _fence_table(tok, device):
    import torch

    vocab = tok.get_vocab()
    # Padded output columns outside the tokenizer vocabulary cannot close a fence.
    table = [[0, 0, 0, 0] for _ in range(max(vocab.values()) + 2)]
    for token, index in vocab.items():
        if "`" in token:
            table[index] = [
                len(token) - len(token.lstrip("`")),
                len(token) - len(token.rstrip("`")),
                int(not token.strip("`")),
                int(CLOSING in token),
            ]
    return torch.tensor(table, dtype=torch.long, device=device)


def fence_stop(tok, width, count, device, *, end_ids=END_IDS):
    """Stop each row at a complete closing fence, including split tokens."""
    import torch
    from transformers import StoppingCriteria

    class Stop(StoppingCriteria):
        def __init__(self):
            self.done = torch.zeros(count, dtype=torch.long, device=device)
            self.tail = torch.zeros_like(self.done)
            self.table = _fence_table(tok, device)

        def __call__(self, input_ids, scores=None, **kwargs):
            token = input_ids[:, -1]
            start, end, only, contains = self.table[token.clamp_max(len(self.table) - 1)].unbind(1)
            hit = (start + self.tail >= 3) | (contains == 1)
            for end_id in end_ids:
                hit |= token == end_id
            self.tail = torch.where(only == 1, self.tail + end, end)
            self.done = torch.where(hit & (self.done == 0), input_ids.shape[1] - width, self.done)
            return self.done != 0

    return Stop()


@contextmanager
def evaluation_precision(model, *, allow_grad=False, adapter="default"):
    """Round the delta before residual addition as in training.model.Adapt."""
    import peft
    import torch

    if peft.__version__ != "0.18.1" or model.training:
        raise ValueError("Requires PEFT 0.18.1 and model.eval()")
    branches = []
    for name, layer in model.named_modules():
        if not hasattr(layer, "lora_A") or not hasattr(layer, "lora_B"):
            continue
        if (
            not name.endswith((".self_attn.q_proj", ".self_attn.v_proj"))
            or list(layer.active_adapters) != [adapter]
            or layer.merged
            or layer.disable_adapters
            or layer.base_layer.weight.dtype != torch.bfloat16
            or layer.scaling[adapter] != 2.0
            or layer.r[adapter] != 16
            or layer.lora_A[adapter].weight.dtype != torch.float32
            or layer.lora_B[adapter].weight.dtype != torch.float32
        ):
            raise ValueError(f"Unexpected LoRA structure in {name}")
        branches.append(layer.lora_B[adapter])
    if len(branches) != 72:
        raise ValueError("Expected q/v LoRA in all 36 layers")

    # For normal values, scaling by 2 commutes with the BF16 cast.
    def round_delta(module, inputs, value):
        if (torch.is_grad_enabled() and not allow_grad) or value.dtype != torch.float32:
            raise RuntimeError("Unexpected grad mode or dtype. Disable automatic mixed precision")
        return value.to(torch.bfloat16)

    handles = []
    try:
        for branch in branches:
            handles.append(branch.register_forward_hook(round_delta))
        yield model
    finally:
        for handle in handles:
            handle.remove()
