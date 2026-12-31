"""Local, single-device inference. Loading this module does not import torch."""
import math


def load_generator(args):
    if not args.model.is_dir() or (args.adapter and not args.adapter.is_dir()):
        raise ValueError("Use local model and adapter directories")
    if args.adapter and not (args.adapter / "adapter_model.safetensors").is_file():
        raise ValueError("Expected a local PEFT adapter in safetensors format")
    if not math.isfinite(args.temperature) or args.temperature < 0 or args.max_new_tokens < 1:
        raise ValueError("Invalid generation limits")
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        if args.adapter:
            from peft import PeftModel
    except ImportError as exc:
        raise RuntimeError("Install generation dependencies with pip install '.[train]'") from exc

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable")
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif device == "mps":
        dtype = torch.float16
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if not tok.chat_template or tok.eos_token_id is None:
        raise ValueError("Use a tokenizer with a chat template and EOS token")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True, torch_dtype=dtype
    ).to(device)
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter), local_files_only=True)
    model.eval()
    options = {}
    if args.temperature:
        options.update(temperature=args.temperature, top_k=0, top_p=1.0)
    config = GenerationConfig(
        do_sample=args.temperature > 0, max_new_tokens=args.max_new_tokens,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        **options,
    )
    context = getattr(model.config, "max_position_embeddings", None)

    @torch.inference_mode()
    def generate(message, seed):
        ids = tok.apply_chat_template(
            [{"role": "user", "content": message}], tokenize=True,
            add_generation_prompt=True, return_tensors="pt"
        ).to(device)
        if context and ids.shape[1] + args.max_new_tokens > context:
            raise ValueError("Prompt plus generation budget exceeds model context")
        torch.manual_seed(seed)
        output = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            generation_config=config, use_model_defaults=False
        )
        answer = output[0, ids.shape[1]:].tolist()
        if not answer or answer[-1] != tok.eos_token_id:
            return ""
        return tok.decode(answer[:-1], skip_special_tokens=True)

    return generate
