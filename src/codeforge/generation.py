"""Local, single-device inference. Loading this module does not import torch."""

import math
from contextlib import nullcontext

from . import coder


def load_local(path, device, dtype):
    """Share the tokenizer, weight format and Transformers API across stages."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError("Use a tokenizer with a chat template and EOS token")
    # Transformers 4.56 renamed torch_dtype to dtype.
    param = "dtype" if tuple(map(int, __version__.split(".")[:2])) >= (4, 56) else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True, trust_remote_code=False, **{param: dtype}
    ).to(device)
    return tokenizer, model


def load_generator(args):
    if not args.model.is_dir() or (args.adapter and not args.adapter.is_dir()):
        raise ValueError("Use local model and adapter directories")
    if args.adapter and not (args.adapter / "adapter_model.safetensors").is_file():
        raise ValueError("Expected a local PEFT adapter in safetensors format")
    if not math.isfinite(args.temperature) or args.temperature < 0 or args.max_new_tokens < 1:
        raise ValueError("Invalid generation limits")
    try:
        import torch
        from transformers import GenerationConfig, StoppingCriteriaList

        if args.adapter:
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
    tok, model = load_local(args.model, device, dtype)
    profile = getattr(args, "profile", "default") == "coder-3b"
    if profile:
        coder.check_model(tok, model)
        if device == "cuda" and dtype != torch.bfloat16:
            raise ValueError("coder-3b on CUDA requires BF16")
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter), local_files_only=True)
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

    @torch.inference_mode()
    def generate(message, seed):
        chat = [{"role": "user", "content": message}]
        kwargs = {}
        if profile:
            text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            ids = tok(
                text + coder.OPENING, add_special_tokens=False, return_tensors="pt"
            ).input_ids.to(device)
            kwargs["stopping_criteria"] = StoppingCriteriaList(
                [coder.fence_stop(tok, ids.shape[1], 1, device)]
            )
        else:
            ids = tok.apply_chat_template(
                chat, tokenize=True, add_generation_prompt=True, return_tensors="pt"
            ).to(device)
        if context and ids.shape[1] + args.max_new_tokens > context:
            raise ValueError("Prompt plus generation budget exceeds model context")
        torch.manual_seed(seed)
        with (
            coder.evaluation_precision(model)
            if profile and args.adapter and device == "cuda"
            else nullcontext()
        ):
            output = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                generation_config=config,
                use_model_defaults=False,
                **kwargs,
            )
        answer = output[0, ids.shape[1] :].tolist()
        if profile:
            return coder.decode(tok, answer)[0]
        if not answer or answer[-1] != tok.eos_token_id:
            return ""
        return tok.decode(answer[:-1], skip_special_tokens=True)

    return generate
