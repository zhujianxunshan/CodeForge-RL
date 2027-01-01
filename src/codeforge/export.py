"""Prepare a portable, local copy of a standard CodeForge LoRA."""

import json
import re
import shutil
import tempfile
from pathlib import Path

from .io import dump
from .protocol import file_hash

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"


_PROJECTIONS = (("q_proj", "v_proj"), ("c_attn",), ("query_key_value",), ("qkv_proj",), ("Wqkv",))


def attention_targets(model, profile):
    """Use separate q/v projections when available. Keep the 3B recipe strict."""
    modules = {name.split(".")[-1] for name, _ in model.named_modules()}
    for group in _PROJECTIONS[:1] if profile == "coder-3b" else _PROJECTIONS:
        if modules.issuperset(group):
            return list(group)
    raise ValueError("Unsupported attention projections. Check the model and training profile")


def portable_config(cfg, base_id):
    """Retain inference settings only. Never copy a path from a training host."""
    if (
        not isinstance(base_id, str)
        or not re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", base_id, re.ASCII)
        or ".." in base_id
    ):
        raise ValueError("Use a public base identifier in owner/model form")
    rank = standard_rank(cfg)
    return dict(
        base_model_name_or_path=base_id,
        task_type="CAUSAL_LM",
        peft_type="LORA",
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.0,
        target_modules=sorted(cfg["target_modules"]),
        bias="none",
        fan_in_fan_out=cfg.get("fan_in_fan_out", False),
        inference_mode=True,
        use_dora=False,
        use_rslora=False,
        modules_to_save=None,
    )


def standard_rank(cfg):
    """Validate the LoRA variants used for portable export and adapter switching."""
    if not isinstance(cfg, dict):
        raise ValueError("Invalid PEFT config")
    rank = cfg.get("r")
    targets = cfg.get("target_modules")
    if (
        type(rank) is not int
        or rank < 1
        or cfg.get("lora_alpha") != 2 * rank
        or cfg.get("lora_dropout") != 0
        or cfg.get("task_type") != "CAUSAL_LM"
        or cfg.get("peft_type") != "LORA"
        or cfg.get("bias") != "none"
        or not isinstance(targets, list)
        or any(not isinstance(name, str) for name in targets)
        or tuple(sorted(targets)) not in _PROJECTIONS
        or type(cfg.get("fan_in_fan_out", False)) is not bool
        or (cfg.get("fan_in_fan_out") and targets != ["c_attn"])
    ):
        raise ValueError("Expected standard CodeForge attention LoRA settings")
    # Non-standard tuners may need extra parameters or modules at inference time.
    optional = {
        "auto_mapping",
        "use_rslora",
        "use_dora",
        "use_qalora",
        "modules_to_save",
        "lora_bias",
        "exclude_modules",
        "rank_pattern",
        "alpha_pattern",
        "layers_to_transform",
        "layers_pattern",
        "layer_replication",
        "target_parameters",
        "megatron_config",
        "trainable_token_indices",
        "alora_invocation_tokens",
        "arrow_config",
        "ensure_weight_tying",
        "loftq_config",
        "corda_config",
        "eva_config",
    }
    # PEFT 0.19 writes null for these optional config objects on plain LoRA.
    # Even an empty mapping can enable defaults when an adapter is reloaded.
    nullable = {"lora_ga_config", "use_bdlora"}
    for key in nullable:
        if cfg.get(key) is not None:
            raise ValueError(f"Unsupported adapter setting for portable export or switching: {key}")
    ignored = {
        "inference_mode",
        "base_model_name_or_path",
        "revision",
        "peft_version",
        "qalora_group_size",
        "megatron_core",
        "init_lora_weights",
    }
    standard = {
        "fan_in_fan_out",
        "r",
        "lora_alpha",
        "lora_dropout",
        "task_type",
        "peft_type",
        "bias",
        "target_modules",
    }
    if (
        set(cfg) - optional - nullable - ignored - standard
        or cfg.get("init_lora_weights", True) is not True
    ):
        raise ValueError(
            "Unknown adapter settings. Inspect the training configuration before exporting"
        )
    for key in optional:
        if cfg.get(key) not in (None, False, {}, []):
            raise ValueError(f"Unsupported adapter setting for portable export or switching: {key}")
    return rank


def inspect_weights(file, rank, targets=("q_proj", "v_proj")):
    try:
        import torch
        from safetensors import SafetensorError, safe_open
    except ImportError as exc:
        raise ValueError("Install codeforge-rl[train] for local adapter export") from exc

    shapes = {}
    count = 0
    try:
        with safe_open(str(file), framework="pt", device="cpu") as model:
            if model.metadata() not in (None, {}, {"format": "pt"}):
                raise ValueError("Unexpected metadata embedded in adapter weights")
            for key in sorted(model.keys()):
                name = re.fullmatch(
                    r"base_model\.model\.((?:[a-zA-Z0-9_]+\.)+)([a-zA-Z0-9_]+)\.lora_([AB])\.weight",
                    key,
                )
                if not name or name.group(2) not in targets:
                    raise ValueError("Unexpected tensor name in attention adapter")
                layer, projection, side = name.groups()
                tensor = model.get_tensor(key)
                if (
                    tensor.ndim != 2
                    or not tensor.is_floating_point()
                    or min(tensor.shape) < 1
                    or tensor.shape[0 if side == "A" else 1] != rank
                    or not torch.isfinite(tensor).all().item()
                ):
                    raise ValueError("Invalid dimensions, rank or values in LoRA tensors")
                shapes.setdefault(layer, {})[projection + side] = tuple(tensor.shape)
                count += tensor.numel()
    except SafetensorError as exc:
        raise ValueError("Invalid adapter safetensors file") from exc
    expected = {module + side for module in targets for side in ("A", "B")}
    if not shapes or any(
        set(v) != expected or len({v[module + "A"] for module in targets}) != 1
        for v in shapes.values()
    ):
        raise ValueError("Expected matching projection pairs in each adapted layer")
    return count, len(expected) * len(shapes)


def export_adapter(adapter, base_id, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    cfg = portable_config(json.loads((adapter / CONFIG).read_text(encoding="utf-8")), base_id)
    log = json.loads((adapter / "training.json").read_text(encoding="utf-8"))
    if (
        not isinstance(log, dict)
        or log.get("method") not in ("sft", "dpo", "grpo")
        or not isinstance(log.get("options"), dict)
        or type(log["options"].get("rank")) is not int
        or log["options"]["rank"] != cfg["r"]
        or log.get("adapter_sha256") != file_hash(adapter / WEIGHTS)
    ):
        raise ValueError("Weights or rank disagree with training.json")

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "adapter"
        dest.mkdir(mode=0o700)
        shutil.copyfile(adapter / WEIGHTS, dest / WEIGHTS)
        if file_hash(dest / WEIGHTS) != log["adapter_sha256"]:
            raise ValueError("Weights changed during export")
        params, tensors = inspect_weights(dest / WEIGHTS, cfg["r"], cfg["target_modules"])
        if params != log.get("trainable"):
            raise ValueError("Parameter count disagrees with training.json")
        dump(dest / CONFIG, cfg)
        hashes = {name: file_hash(dest / name) for name in (CONFIG, WEIGHTS)}
        (dest / "SHA256SUMS").write_text(
            "".join(f"{value}  {name}\n" for name, value in hashes.items()), encoding="ascii"
        )
        dest.rename(out)
    return dict(base=base_id, parameters=params, tensors=tensors, sha256=hashes, out=str(out))
