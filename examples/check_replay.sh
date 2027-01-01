#!/bin/sh
# Run in a source checkout. The two tables are synthetic and never executed.
set -eu
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
python_bin=${PYTHON:-python3}
root=${1:-runs/replay-cpu}

mkdir -p "$(dirname "$root")"
mkdir -m 700 "$root"
"$python_bin" examples/tiny_cpu.py --out "$root/fixture"
"$python_bin" - "$root" <<'PY'
import sys
from pathlib import Path
from codeforge.io import dump

root=Path(sys.argv[1])
def row(n):
    return dict(id=f"fixture-{n}", split="train", kind="first", problem=f"Print {n}.",target=f"print({n})")
pairs=[dict(row(n), rejected=f"print({i+50})") for i,n in enumerate([1,1,1,2,3,3])]
dump(root/"pairs.jsonl",pairs,lines=True)
dump(root/"labels.jsonl",[row(k)for k in [4,5,6]],lines=True)
PY
"$python_bin" examples/replay_coverage.py --pairs "$root/pairs.jsonl" \
  --solutions "$root/labels.jsonl" --out "$root/pools"
for arm in same random coverage;do
    "$python_bin" -m codeforge train --method dpo --preference-loss rpo \
      --model "$root/fixture/model" --data "$root/pairs.jsonl" \
      --rpo-replay "$root/pools/$arm.jsonl" --device cpu --rank 2 \
      --batch 3 --epochs 1 --seed 17 --micro-batch-tokens 4096 --out "$root/$arm"
done
"$python_bin" - "$root" <<'PY'
import json
import sys
from pathlib import Path

root=Path(sys.argv[1])
plan=json.loads((root/"pools/allocation.json").read_text())
records=[]
for arm in ("same","random","coverage"):
    run=json.loads((root/arm/"training.json").read_text())
    auxiliary=run["replay_supervision"]
    assert auxiliary["normalized_rows_sha256"]==plan["outputs"][arm]["sha256"]
    assert run["steps"]==2 and auxiliary["rows"]==6
    assert auxiliary["tasks"]==plan["outputs"][arm]["tasks"]
    assert all(r["extra_forwards"]>=1 for r in run["history"])
    records.append(run)
assert len({v["pair_tokens_sha256"] for v in records})==1
assert records[0]["replay_supervision"]["tasks"]==3
assert records[-1]["replay_supervision"]["tasks"]==6
print("All three fits used the same preference tokens and two updates each.")
PY
