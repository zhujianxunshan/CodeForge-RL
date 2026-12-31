# Compare training prompts on the same target programs

[See the measured results](results/contexts/README.md) · [实测结果](results/contexts/zh-CN.md)

[3B setup](README.md) · [Training objectives](../../docs/training.md) · [Change the source pool](../../docs/data.md#compare-first-answer-repair-only-and-mixed-sft)

A model can learn from correct programs in two ways. It can learn to solve a problem with no hint, or to edit an incorrect submission after one public test. If the programs, tasks and token budgets change at the same time, their effects are hard to separate. This recipe reuses each corrected program exactly once per training run.

| Training arm | Prompt shown to the model | Target |
| --- | --- | --- |
| `repair` | Problem, failed code and public feedback | Corrected program |
| `problem` | Problem and solver instructions | The same corrected program |
| `balanced` | Half of each, balanced within each task to one row | The same corrected program |

In all three arms, the target came from a successful repair. Only evaluation on separate problems measures independent solving. Training instructions, input lengths and compute time vary. This experiment cannot separate the effect of changing instructions from hiding the failed code and feedback.

## 1. Prepare one supervision pool

Install the [3B dependencies](requirements.txt), CodeForge-RL and a local Qwen2.5-Coder-3B-Instruct base. Run from the repository root in Bash. Use your own scored training trajectories. If you have a verified repair-only [prepared file](data.md), set `DATA` to that file and skip `build-data`. Check split separation and availability of original test fingerprints before training.

```bash
set -euo pipefail
R=recipes/codeforge-coder-3b
BASE=models/Qwen2.5-Coder-3B-Instruct
DATA=runs/repairs/sft.jsonl
OUT=runs/context-study
TASKS=private/dev.jsonl
codeforge build-data --input private/train-judged.jsonl \
    --sft-source repair --out runs/repairs
cat runs/repairs/audit.json
```

The 3B profile needs full batches. With batch size 32, choose a nonempty multiple of 32 rows **before** training. Keep the same file, order and hyperparameters across arms. Check for overlong prompts. The dry run checks the plan and data contract without tokenizing the full dataset.

## 2. Train independently from the same base

```bash
train_contexts() {
    python examples/matched_sft.py --model "$BASE" --profile coder-3b \
        --device cuda --data "$DATA" --seeds 17 29 43 --batch 32 \
        --out "$OUT" "$@"
}
train_contexts --dry-run
train_contexts
```

This runs nine independent rank-16 LoRAs sequentially on one device. To check a smaller run, request a single seed. If interrupted, call `train_contexts --resume` with the same inputs. The example checks the training records, including weight digests, optimizer schedules and per-arm prompt counts. Every arm uses plain answer cross-entropy and the same target order within a seed. Only completed stages can be reused.

## 3. Score a common development catalog

For isolated hosts keep `TASKS` and all judged files on the judge. The predictor only needs the model, adapter and request file. Copy its prediction folder back to the judge before combining. The following commands show the same paths on both hosts for readability. Use a dedicated [Docker judge](../../docs/judge.md) with the Python image already installed. Use only development tasks and IDs of the form `cf/contest/problem` for the grouped analysis.

```bash
E="$OUT/dev"
mkdir -p "$E"
codeforge validate --tasks "$TASKS"
python "$R/replay.py" problems --tasks "$TASKS" --out "$E/problems.jsonl"
names=(base)
for seed in 17 29 43; do
    for arm in repair problem balanced; do names+=("$arm$seed"); done
done
predict_one() {
    python "$R/predict.py" --model "$BASE" --trials 1 --budget 768 \
        --seed 71251 --batch 48 --token-budget 60000 "$@"
}
for name in "${names[@]}"; do
    opts=(--problems "$E/problems.jsonl" --out "$E/$name-first")
    if [[ $name != base ]]; then opts+=(--adapter "$OUT/$name/train-sft/adapter"); fi
    predict_one "${opts[@]}"
    python "$R/replay.py" combine --stage first --inputs "$E/problems.jsonl" \
        --predictions "$E/$name-first" --out "$E/$name-first-raw.jsonl"
    codeforge judge --tasks "$TASKS" --workers 3 --timeout 3 \
        --input "$E/$name-first-raw.jsonl" --out "$E/$name-first.jsonl"
    python "$R/replay.py" failures --tasks "$TASKS" --trials 1 \
        --first "$E/$name-first.jsonl" --out "$E/$name-errors.jsonl"
done
```

Use the same seed list in training and scoring. Each task has one greedy first answer. Truncated, empty or hidden-only failures are ineligible. The paired repair analysis below requires at least one observable failure for the base and each candidate. When none exist, report the first-answer result separately. A repair rate with no eligible submissions is undefined.

## 4. Freeze the first judgments and compare the three prompts

In an `own` run the candidate repairs its own failures. In a `fixed` run it sees the base model's original failed programs and public feedback. The final score in the second run belongs to the two-stage policy. Only the repair count from that run is used for the fixed comparison.

```bash
files=()
for name in "${names[@]:1}"; do
    for kind in own fixed; do
        solver=$name
        if [[ $kind == fixed ]]; then solver=base; fi
        input="$E/$solver-errors.jsonl"
        test -s "$input"
        dest="$E/$name-$kind"
        predict_one --adapter "$OUT/$name/train-sft/adapter" \
            --repairs "$input" --out "$dest"
        python "$R/replay.py" combine --stage repair --inputs "$input" \
            --predictions "$dest" --out "$dest-raw.jsonl"
        codeforge judge --tasks "$TASKS" --workers 3 --timeout 3 \
            --first-verdicts "$E/$solver-first.jsonl" \
            --input "$dest-raw.jsonl" --out "$dest.jsonl"
        files+=(--run "$solver/$name=$dest.jsonl")
    done
done
python "$R/matrix.py" --split dev "${files[@]}" --out "$E/matrix.json"
python "$R/contexts.py" "$E/matrix.json"
```

The matrix exporter checks trial pairing, first verdicts, budgets and consistency of recorded adapter labels. Retain the original `.meta.json` files. Archive the mapping between each training log and the weight used for prediction. The anonymous matrix alone cannot authenticate model labels.

The summary shows each run, then reports changes in mean rates across matched seeds. It resamples entire contests 10,000 times with seed 17. Every draw retains all tasks, training seeds and treatments within a sampled contest. This captures variation across contests conditional on these training runs. It does not estimate variation across future seeds. The intervals have no correction for multiple comparisons. Use `--json` for mean rates, all secondary outcomes and the number of usable draws.
