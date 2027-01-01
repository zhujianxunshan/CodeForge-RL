#!/bin/sh
# Run from the repository root with the train extra. No user or model submission is executed.
set -eu
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
python_bin=${PYTHON:-python3}
root=${1:-runs/prepared-cpu}
config="$root/experiment.json"
fit="$root/runs/fit"

run_codeforge() { "$python_bin" -m codeforge "$@"; }
run_codeforge init "$root" --prepared
for method in sft dpo; do
    run_codeforge import-training --method "$method" \
        --input examples/import-data/preferences.json \
        --mapping "$root/training-map.json" --out "$root/private/$method.jsonl"
done

# Use the small, locally constructed model in place of a downloaded chat model.
"$python_bin" examples/tiny_cpu.py --out "$root/fixture"
"$python_bin" - "$config" <<'PY'
import json
import sys
from pathlib import Path

config = Path(sys.argv[1])
data = json.loads(config.read_text(encoding="utf-8"))
data.update(model="fixture/model", device="cpu")
config.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
PY

run_codeforge experiment --config "$config" --until train --dry-run --tokenizer-only > "$root/preview.json"
run_codeforge experiment --config "$config" --until train --dry-run --check-tokens > "$root/plan.json"
test ! -e "$fit"
run_codeforge experiment --config "$config" --until train
run_codeforge experiment --config "$config" --until train --resume

score_prepared_pairs() {
    method=$1
    shift
    run_codeforge score-pairs --model "$root/fixture/model" --device cpu \
        --adapter "$fit/train-$method/adapter" --data "$root/private/dpo.jsonl" \
        --micro-batch-tokens 1536 --out "$root/score-$method" "$@" > "$root/$method-score.json"
}
score_prepared_pairs sft
score_prepared_pairs dpo --reference "$root/score-sft/scores.json"

"$python_bin" - "$root" <<'PY'
import json
import math
import sys
from pathlib import Path

from codeforge.protocol import file_hash

root = Path(sys.argv[1])


def read(path):
    return json.loads((root / path).read_text(encoding="utf-8"))


plan = read("plan.json")
portable = read("preview.json")
assert portable["tokenizer_only"] and not portable["weights_checked"]
assert "fingerprint" not in portable and "fingerprint" in plan
assert portable["token_budgets"] == plan["token_budgets"]
assert plan["plan"] == ["train/sft", "train/dpo"]
assert plan["prepared_data"]["stages"]["dpo"]["new_tasks"] == 0
parent = None
for method in ("sft", "dpo"):
    adapter = root / "runs/fit" / ("train-" + method) / "adapter"
    log = read(adapter / "training.json")
    preview = plan["token_budgets"][method]
    assert log["rows"] == preview["rows"] == 2
    assert log["steps"] == preview["optimizer_steps"] == 1
    assert log["normalized_rows_sha256"] == preview["normalized_rows_sha256"]
    assert log["encoded_rows_sha256"] == preview["encoded_rows_sha256"]
    assert log["parent_adapter_sha256"] == parent
    weights = file_hash(adapter / "adapter_model.safetensors")
    assert weights != parent and weights == log["adapter_sha256"]
    assert weights == read("score-" + method + "/scores.json")["adapter"]["weights"]
    parent = weights

reference = read("score-sft/summary.json")
final = read("score-dpo/summary.json")
assert final["reference_sha256"] == reference["scores_sha256"]
assert final["pairs"] == final["tasks"] == 2
for key in ("chosen_per_token", "rejected_per_token", "margin_per_token"):
    difference = final["scores"]["task_mean"][key] - reference["scores"]["task_mean"][key]
    assert math.isclose(final["change"]["task_mean"][key], difference, abs_tol=1e-9)
print("Verified the SFT parent, DPO adapter and scores for two fixed solution pairs.")
print("This CPU check measures software behavior on labeled training data.")
PY
