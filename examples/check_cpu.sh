#!/bin/sh
# Run from the repository root with the train extra installed and a local Docker image.
set -eu
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
python_bin=${PYTHON:-python3}
root=${1:-runs/cpu-check}
forge() { "$python_bin" -m codeforge "$@"; }

"$python_bin" examples/tiny_cpu.py --out "$root"
tasks="$root/tasks.jsonl"
model="$root/model"

forge run --tasks "$tasks" --model "$model" --device cpu --samples 6 \
    --max-new-tokens 64 --out "$root/before.jsonl"
forge build-data --input "$root/before.jsonl" --out "$root/train"
verify_training_data() {
    forge verify-data --tasks "$tasks" --sft "$root/train/sft.jsonl" \
        --dpo "$root/train/dpo.jsonl" --grpo "$root/train/grpo.jsonl" \
        --out "$root/verification" "$@"
}
verify_training_data --dry-run
verify_training_data
verify_training_data --resume
forge train --method sft --model "$model" --tasks "$tasks" --device cpu \
    --rank 4 --data "$root/verification/verified/sft.jsonl" --out "$root/sft"
forge train --method dpo --model "$model" --tasks "$tasks" --device cpu \
    --adapter "$root/sft" --data "$root/verification/verified/dpo.jsonl" --out "$root/dpo"
forge train --method grpo --model "$model" --tasks "$tasks" --device cpu \
    --adapter "$root/dpo" --data "$root/verification/verified/grpo.jsonl" --out "$root/grpo" \
    --max-new-tokens 64 --samples 8
forge repair --tasks "$tasks" --model "$model" --device cpu --adapter "$root/grpo" \
    --input "$root/before.jsonl" --replace-repairs --max-new-tokens 64 --out "$root/retries.jsonl"
forge judge --tasks "$tasks" --input "$root/retries.jsonl" --out "$root/after.jsonl"
forge evaluate --strict --input "$root/after.jsonl" --baseline "$root/before.jsonl" \
    --pass-at 1 2 6 --out "$root/compare"
forge recheck --tasks "$tasks" --run control="$root/before.jsonl" \
    --run tuned="$root/after.jsonl" --out "$root/recheck"
forge recheck --tasks "$tasks" --run control="$root/before.jsonl" \
    --run tuned="$root/after.jsonl" --out "$root/recheck" --resume

"$python_bin" - "$root" <<'PY'
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

root = Path(sys.argv[1])
audit = json.loads((root / "verification" / "verified" / "audit.json").read_text())
assert all(v["rows"] == v["kept"] > 0 for v in audit["pools"].values())
previous = None
for name in ("sft", "dpo", "grpo"):
    weights = load_file(str(root / name / "adapter_model.safetensors"), device="cpu")
    assert weights and all(torch.isfinite(t).all() for t in weights.values())
    if previous is not None:
        assert any(not torch.equal(v, previous[k]) for k, v in weights.items()), name
    previous = weights
result = json.loads((root / "compare" / "report.json").read_text())["splits"]["train"]
assert result["comparison"]["fixed_repairs"]
assert result["separate_retry_adapter"]
assert result["current"]["attempts"] == 6
assert all(v["delta_pp"] == 0 for v in result["sampled_first"]["estimates"])
check = json.loads((root / "recheck" / "summary.json").read_text())
assert check["groups"]["pass"]["unique"] > 0
for name, run in (("control", "baseline"), ("tuned", "current")):
    assert check["policies"][name]["confirmed_final_passes"] == result[run]["final_passes"]
print("Verified SFT, DPO, GRPO and paired repairs on a memorized toy problem.")
PY
