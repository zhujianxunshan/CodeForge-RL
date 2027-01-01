"""Local, single-device inference. Loading this module does not import torch."""

import json
import math
from collections.abc import Callable
from contextlib import nullcontext
from typing import NamedTuple

from . import coder, completion_stats
from .prompts import plain_prefix


def load_tokenizer(path, *, plain=False):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if tokenizer.eos_token_id is None:
        raise ValueError("Use a tokenizer with an EOS token")
    if not plain and not tokenizer.chat_template:
        raise ValueError("This tokenizer has no chat template. Use --profile plain for a base LM")
    return tokenizer


def load_local(path, device, dtype, *, plain=False, direct=False):
    """Share the tokenizer, weight format and Transformers API across stages."""
    from transformers import AutoModelForCausalLM, __version__

    tokenizer = load_tokenizer(path, plain=plain)
    # Transformers 4.56 renamed torch_dtype to dtype.
    param = "dtype" if tuple(map(int, __version__.split(".")[:2])) >= (4, 56) else "torch_dtype"
    loader = AutoModelForCausalLM
    options = {param: dtype}
    if direct:
        try:
            from transformers import AutoConfig, Qwen3_5ForCausalLM
        except ImportError as exc:
            raise RuntimeError("Install the train-qwen35 extra in its own environment") from exc
        config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        coder.check_direct_config(config)
        loader = Qwen3_5ForCausalLM
        options["output_loading_info"] = True
    loaded = loader.from_pretrained(
        path, local_files_only=True, use_safetensors=True, trust_remote_code=False, **options
    )
    if direct:
        model, info = loaded
        if any(
            info.get(k)
            for k in ("missing_keys", "mismatched_keys", "error_msgs", "conversion_errors")
        ):
            raise ValueError("Incomplete Qwen3.5 text checkpoint")
        if any(
            not k.startswith(("model.visual.", "mtp.")) for k in info.get("unexpected_keys", ())
        ):
            raise ValueError("Unexpected text weights in Qwen3.5 checkpoint")
    else:
        model = loaded
    # Transformers 5 always fills unspecified generation parameters from this
    # object. The model belongs to this loader, so discard checkpoint sampling
    # defaults once, before PEFT wraps it. We supply EOS and padding explicitly.
    if int(__version__.split(".")[0]) >= 5:
        from transformers import GenerationConfig

        model.generation_config = GenerationConfig()
    return tokenizer, model.to(device)


def generation_options():
    """Version 5 removed the switch that bypasses the checkpoint defaults."""
    from transformers import __version__

    return {"use_model_defaults": False} if int(__version__.split(".")[0]) < 5 else {}


class Generator(NamedTuple):
    encode: Callable[[str], list[int]]
    batch: Callable[..., list[str]]
    device: str
    dtype: str

    def __call__(self, message, seed, *, retry=False):
        return self.batch([self.encode(message)], seed, retry=retry)[0]


def load_generator(args):
    if not args.model.is_dir() or (args.adapter and not args.adapter.is_dir()):
        raise ValueError("Use local model and adapter directories")
    if args.adapter and not (args.adapter / "adapter_model.safetensors").is_file():
        raise ValueError("Expected a local PEFT adapter in safetensors format")
    retry_adapter = getattr(args, "retry_adapter", None)
    if retry_adapter:
        from .export import standard_rank

        # Bias updates or saved base modules could change the solver even with LoRA disabled.
        for directory in (args.adapter, retry_adapter):
            if directory:
                if not (directory / "adapter_model.safetensors").is_file():
                    raise ValueError("Expected local safetensors for each adapter")
                cfg = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
                standard_rank(cfg)
    if not math.isfinite(args.temperature) or args.temperature < 0 or args.max_new_tokens < 1:
        raise ValueError("Invalid generation limits")
    try:
        import torch
        from transformers import GenerationConfig, StoppingCriteriaList

        if args.adapter or retry_adapter:
            from peft import PeftModel
    except ImportError as exc:
        raise RuntimeError("Install generation dependencies with pip install '.[train]'") from exc

    device = args.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable")
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif device == "mps":
        dtype = torch.float16
    family = getattr(args, "profile", "default")
    plain = family == "plain"
    direct = family == "qwen35-direct"
    tok, model = load_local(args.model, device, dtype, plain=plain, direct=direct)
    profile = family == "coder-3b"
    fenced = family in coder.FENCED
    if profile:
        coder.check_model(tok, model)
        if device == "cuda" and dtype != torch.bfloat16:
            raise ValueError("coder-3b on CUDA requires BF16")
    if args.adapter or retry_adapter:
        model = PeftModel.from_pretrained(
            model, str(args.adapter or retry_adapter), local_files_only=True
        )
        if args.adapter and retry_adapter:
            model.load_adapter(str(retry_adapter), adapter_name="retry", local_files_only=True)
    model.eval()
    options = {}
    if args.temperature:
        options.update(temperature=args.temperature, top_k=0, top_p=1.0)
    config = GenerationConfig(
        do_sample=args.temperature > 0,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=list(coder.END_IDS) if profile else tok.eos_token_id,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        **options,
    )
    context = getattr(model.config, "max_position_embeddings", None)

    def encode(message):
        chat = [{"role": "user", "content": message}]
        if profile or fenced:
            tokens = coder.fenced_prefix(tok, message, direct=direct)
        elif plain:
            tokens = plain_prefix(tok, message)
        else:
            tokens = tok.apply_chat_template(
                chat, tokenize=True, add_generation_prompt=True, return_dict=False
            )
        if not tokens:
            raise ValueError("The tokenizer produced an empty prompt")
        if context and len(tokens) + args.max_new_tokens > context:
            raise ValueError("Prompt plus generation budget exceeds model context")
        return tokens

    def decode(answer):
        if profile:
            return coder.decode(tok, answer)[0]
        if fenced:
            return coder.fenced_response(tok, answer)
        # Left padding is only for inputs. Generated rows can contain padding after EOS.
        if tok.eos_token_id not in answer:
            return ""
        return tok.decode(answer[: answer.index(tok.eos_token_id)], skip_special_tokens=True)

    @torch.inference_mode()
    def batch(sequences, seed, *, retry=False, greedy=False, diagnostics=None):
        width = max(map(len, sequences))
        padding = [width - len(tokens) for tokens in sequences]
        ids = torch.tensor(
            [[config.pad_token_id] * n + tokens for tokens, n in zip(sequences, padding)],
            dtype=torch.long,
            device=device,
        )
        # A tokenizer can use the same ID for padding and a real BOS or EOS.
        mask = (
            torch.arange(width, device=device)[None, :]
            >= torch.tensor(padding, device=device)[:, None]
        ).long()
        kwargs = {}
        if profile or fenced:
            stop = coder.fence_stop(
                tok,
                width,
                len(sequences),
                device,
                end_ids=coder.END_IDS if profile else (tok.eos_token_id,),
            )
            kwargs["stopping_criteria"] = StoppingCriteriaList([stop])
        if greedy and config.do_sample:
            kwargs.update(do_sample=False, temperature=1.0, top_k=50)
        adapter = "default"
        use_base = retry_adapter and not args.adapter and not retry
        if retry_adapter and args.adapter:
            adapter = "retry" if retry else "default"
            if model.active_adapter != adapter:
                model.set_adapter(adapter)
                model.eval()
        torch.manual_seed(seed)
        scope = nullcontext()
        if use_base:
            scope = model.disable_adapter()
        elif profile and (args.adapter or retry_adapter) and device == "cuda":
            scope = coder.evaluation_precision(model, adapter=adapter)
        with scope:
            output = model.generate(
                input_ids=ids,
                attention_mask=mask,
                generation_config=config,
                **generation_options(),
                **kwargs,
            )
        answers = output[:, width:].tolist()
        if fenced or (profile and diagnostics is not None):
            ends = stop.done.tolist()
        if diagnostics is not None:
            if not (profile or fenced):
                ends = [0] * len(answers)
            end_ids = coder.END_IDS if profile else (tok.eos_token_id,)
            diagnostics.extend(
                completion_stats.termination(a, end, end_ids, args.max_new_tokens)
                for a, end in zip(answers, ends)
            )
        if fenced:
            # Do not decode generated padding for rows which stopped at the fence.
            answers = [a[:n] if n else a for a, n in zip(answers, ends)]
        return [decode(answer) for answer in answers]

    return Generator(encode, batch, device, str(dtype))
