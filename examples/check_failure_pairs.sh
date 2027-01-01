#!/bin/sh
# Local CPU check, no network or execution of candidate programs.
set -eu
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
python_bin=${PYTHON:-python3}
root=${1:-runs/failure-pairs-cpu}
run_codeforge() { "$python_bin" -m codeforge "$@"; }

mkdir -p "$(dirname "$root")"
mkdir -m 700 "$root"
"$python_bin" examples/tiny_cpu.py --out "$root/fixture"
"$python_bin" - "$root" <<'PY'
import sys
from pathlib import Path

from codeforge.io import case_digest, dump, load_tasks

root = Path(sys.argv[1])
task, = load_tasks(root / "fixture/tasks.jsonl")


def label(i, code, state):
    return dict(
        id=task["id"], split="train", problem=task["problem"],
        cases_sha256=case_digest(task), trial=i,
        first=dict(code=code, status=state, public_ok=state == "pass", feedback=""),
    )


# Hand-written fixture labels for the plumbing test.
dump(root / "refs.jsonl", [label(0, "print(int(input()) * 2)", "pass")], lines=True)
dump(root / "attempts.jsonl", [
    label(0, "print(int(input()) * 3)", "wrong_answer"),
    label(1, "print(int(input()) // 0)", "runtime_error"),
], lines=True)
PY

run_codeforge pair-failures --tasks "$root/fixture/tasks.jsonl" \
    --references "$root/refs.jsonl" --attempts "$root/attempts.jsonl" \
    --out "$root/triples.jsonl"
run_codeforge verify-data --tasks "$root/fixture/tasks.jsonl" --paired-negatives \
    --dpo "$root/triples.jsonl" --dry-run --out "$root/unwritten"

for mode in mean joint; do
    run_codeforge train --device cpu --model "$root/fixture/model" \
        --method dpo --preference-loss rpo --paired-negatives "$mode" \
        --reference-batching optimizer --batch 1 --epochs 1 --seed 17 \
        --data "$root/triples.jsonl" --out "$root/$mode"
done
"$python_bin" - "$root" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
records = []
for mode in ("mean", "joint"):
    record = json.loads((root / mode / "training.json").read_text())
    assert record["options"]["paired_negatives"] == mode
    assert record["steps"] == record["rows"] == 1
    assert record["preference_tokens"]["rejected_alt"] > 0
    records.append(record)
for key in ("encoded_rows_sha256", "pair_tokens_sha256", "response_pairs_sha256", "preference_tokens"):
    assert records[0][key] == records[1][key]
print("Both reductions trained on identical tokens. This fixture does not measure accuracy.")
PY
