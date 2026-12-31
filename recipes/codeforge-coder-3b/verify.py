"""Verify the published adapter and, optionally, the original Qwen base files offline."""

import argparse
import hashlib
import json
import math
from pathlib import Path

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
ADAPTER = "shiyunliu/CodeForge-Coder-3B"
REVISION = "5d2af90565812eec034e3ab8a724f9f775b07c4b"
PINNED = {
    "adapter_model.safetensors": "df4d3a042bea1f3fce10a0f3f1cab2bba6ff6a9d1a6ed35d8b23e0876ae0eb77",
    "adapter_config.json": "3945b3dc5484f1621e9371645db77d2b477bca344692887bdc8bd87d0024b144",
    "base-files.json": "a09ffe4b8a4a7f65a800d10d95e8c9184d86796842e000ac4f5e431c7b727f98",
    "LICENSE.txt": "ef52482bb785733093dc9a2e8edd8e764c77d12d8e9d8f10a80c9b547d32d0f9",
    "Notice.txt": "dac6d0432e2dce529dd1efaa052bf37fae88df62bbbf66533cf6c12891b89b46",
}


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(adapter, base=None):
    for name, expected in PINNED.items():
        if file_sha(adapter / name) != expected:
            raise ValueError("File does not match the published release: " + name)
    files = json.loads((adapter / "base-files.json").read_text(encoding="utf-8"))
    if base:
        for name, entry in files.items():
            if (base / name).stat().st_size != entry["bytes"] or file_sha(base / name) != entry[
                "sha256"
            ]:
                raise ValueError("Base file mismatch: " + name)
    from safetensors import safe_open

    shapes = {}
    for i in range(36):
        for target, width in (("q_proj", 2048), ("v_proj", 256)):
            key = f"base_model.model.model.layers.{i}.self_attn.{target}."
            shapes[key + "lora_A.weight"] = [16, 2048]
            shapes[key + "lora_B.weight"] = [width, 16]
    with safe_open(str(adapter / "adapter_model.safetensors"), framework="np") as f:
        if set(f.keys()) != set(shapes):
            raise ValueError("Unexpected adapter keys")
        for key, shape in shapes.items():
            tensor = f.get_slice(key)
            if tensor.get_shape() != shape or tensor.get_dtype() != "F32":
                raise ValueError("Unexpected LoRA shape or dtype")
    return {
        "adapter": ADAPTER,
        "revision": REVISION,
        "base": MODEL,
        "verified_base_files": len(files) if base else 0,
        "adapter_sha256": PINNED["adapter_model.safetensors"],
        "tensors": len(shapes),
        "parameters": sum(math.prod(s) for s in shapes.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.adapter, args.model), indent=2, sort_keys=True))
