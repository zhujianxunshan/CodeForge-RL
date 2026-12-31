#!/bin/sh
# Run from the source checkout with train, config, and parquet extras installed.
# Exercises the two-process Gloo path with tiny local models. No judge required.
set -eu
python_bin=${PYTHON:-python3}
export PYTHON="$python_bin" CODEFORGE_DISTRIBUTED_TESTS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$python_bin" - <<'PY'
import accelerate, peft, pyarrow, safetensors, torch, transformers, yaml
for package in (accelerate, peft, pyarrow, safetensors, torch, transformers, yaml):
    print(package.__name__, package.__version__)
if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
    raise SystemExit("Use a PyTorch build with distributed Gloo support")
PY
sh scripts/check.sh
