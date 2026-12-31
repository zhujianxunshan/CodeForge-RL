#!/bin/sh
# This is an integration check. The tiny model memorizes a single training problem.
# Requires the training extra and a dedicated Docker judge with python:3.12-alpine.
set -eu
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
python_bin=${PYTHON:-python3}
where=${1:-runs/cpu-experiment}
"$python_bin" examples/tiny_cpu.py --out "$where"
"$python_bin" - "$where" <<'PY'
import sys
from pathlib import Path

from codeforge.io import dump, read_jsonl

root = Path(sys.argv[1])
tasks = read_jsonl(root / "tasks.jsonl")
tasks.append(dict(id="toy-square", split="dev", problem="Read an integer n and print n * n.",
                  public=[dict(input="3\n", output="9\n")], hidden=[dict(input="-4\n", output="16\n")]))
dump(root / "catalog.jsonl", tasks, lines=True)
dump(root / "experiment.json", dict(
    version=1, mode="live", output="run", model="model", tasks="catalog.jsonl", device="cpu",
    collect={"samples": 6, "max_new_tokens": 64},
    stages=[dict(method="sft", rank=4), dict(method="dpo"),
            dict(method="grpo", max_new_tokens=64, samples=8)],
    evaluation={"samples": 2, "max_new_tokens": 64, "fixed_repairs": True, "pass_at": [1, 2]},
    select={"metric": "final_rate"},
))
PY
study() { "$python_bin" -m codeforge experiment --config "$where/experiment.json" "$@"; }
study --dry-run
study --until collect
study --resume --until train
study --resume
"$python_bin" - "$where/run" <<'PY'
import json
import sys
from pathlib import Path

from codeforge.protocol import file_hash

run = Path(sys.argv[1])
results = json.loads((run / "report/report.json").read_text())
assert (run / "report/report.html").is_file()
assert results["selection"]["split"] == "dev"
parent = None
for name in ("sft", "dpo", "grpo"):
    stage = results["training"][name]
    weights = run / ("train-" + name) / "adapter/adapter_model.safetensors"
    assert stage["history"] and stage["history"][-1]["steps"] == stage["steps"] > 0
    assert parent == stage["parent_adapter_sha256"]
    parent = file_hash(weights)
    assert parent == stage["adapter_sha256"]
    delta = results["comparisons"][name]["splits"]["dev"]["comparison"]
    data = results["comparisons"][name]["splits"]["dev"]
    one, both = data["sampled_first"]["estimates"]
    assert one["current"] == data["current"]["first_rate"]
    assert both["current"] == data["current"]["coverage"]
    assert delta["comparability"]["status"] == "matched"
    if results["fixed"]:
        assert results["fixed"][name]["splits"]["dev"]["comparison"]["fixed_repairs"]
    else:
        assert results["fixed_unavailable"] == "no_observable_failures"
print("Verified three linked training stages, resume and dev reports on the synthetic CPU fixture.")
PY
"$python_bin" -m codeforge export-adapter --adapter "$where/run/train-dpo/adapter" \
    --base-id "example/tiny-cpu" --out "$where/portable"
cmp "$where/run/train-dpo/adapter/adapter_model.safetensors" "$where/portable/adapter_model.safetensors"
test ! -e "$where/portable/training.json"
"$python_bin" - "$where" <<'PY'
import json
import sys
from pathlib import Path

from codeforge.experiment import experiment
from codeforge.io import dump, read_jsonl

root = Path(sys.argv[1])
cfg = root / "two-stage.json"
dump(cfg, dict(
    version=1, mode="live", output="two-stage", model="model", tasks="catalog.jsonl", device="cpu",
    baseline_adapter="run/train-grpo/adapter", checkpoints={"other": "portable"},
    evaluation={"samples": 2, "max_new_tokens": 64, "fixed_repairs": True},
))
experiment(cfg)
study = root / "two-stage"
data = json.loads((study / "report/report.json").read_text())
assert data["baseline_adapter"] and "selection" not in data
for candidate, control in (("base", "eval-grpo"), ("eval-other", "eval-dpo")):
    assert read_jsonl(study / candidate / "rows.jsonl") == read_jsonl(root / "run" / control / "rows.jsonl")
if data["fixed"]:
    assert data["fixed"]["other"]["splits"]["dev"]["comparison"]["fixed_repairs"]
else:
    assert data["fixed_unavailable"] == "no_observable_failures"
print("Verified the original solver and exported repair adapter in a separate evaluation.")
PY
for first in base grpo; do
    set --
    if [ "$first" = grpo ]; then set -- --adapter "$where/run/train-grpo/adapter"; fi
    "$python_bin" -m codeforge run --model "$where/model" --device cpu "$@" \
        --retry-adapter "$where/portable" --tasks "$where/catalog.jsonl" --split dev \
        --samples 2 --max-new-tokens 64 --out "$where/switch-$first.jsonl"
done
"$python_bin" - "$where" <<'PY'
import sys
from pathlib import Path

from codeforge.io import read_jsonl
from codeforge.protocol import read_protocol

root = Path(sys.argv[1])
for first, folder, fixed in (("base", "run", "dpo"), ("grpo", "two-stage", "other")):
    path = root / f"switch-{first}.jsonl"
    meta = read_protocol(path)
    assert (meta["first_decode"]["lora"] is None) == (first == "base")
    assert meta["retry_decode"]["lora"]["weights"]
    study = root / folder
    expected = study / ("fixed-" + fixed) / "rows.jsonl"
    if not expected.is_file():
        expected = study / "base/rows.jsonl"
        assert all(r.get("repair") is None for r in read_jsonl(expected))
    assert read_jsonl(path) == read_jsonl(expected)
print("Verified shared-base switching against separate inference on both frozen failure sets.")
PY

"$python_bin" -m codeforge build-data --input "$where/run/collection/rows.jsonl" \
    --sft-source repair --out "$where/repairs"
prompt_runs() {
    "$python_bin" examples/matched_sft.py --model "$where/model" --device cpu \
        --data "$where/repairs/sft.jsonl" --tasks "$where/catalog.jsonl" \
        --out "$where/prompts" --batch 1 --seeds 17 29 "$@"
}
prompt_runs --dry-run
test ! -e "$where/prompts"
prompt_runs >"$where/prompts-original.json"
prompt_runs --resume >"$where/prompts-resumed.json"
cmp "$where/prompts-original.json" "$where/prompts-resumed.json"
echo "Verified matched training targets, prompt counts and resume for two seeds."
