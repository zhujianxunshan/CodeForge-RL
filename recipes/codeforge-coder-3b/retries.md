# What should the second attempt see?

[3B recipe](README.md) · [Metrics](../../docs/evaluation.md) · [中文指南](zh-CN.md)

See the [measured comparison on 136 frozen failures](results/dev/README.md#4-what-should-the-repairer-see). Recreate the tables without weights, model downloads or a judge by running `python3 recipes/codeforge-coder-3b/retry_study.py --counts recipes/codeforge-coder-3b/results/dev/retry-counts.json`.

This experiment varies the retry prompt and decoding temperature while keeping the first program and verdict fixed. It measures a second submission on a known public failure. It does not estimate a new model's independent solving ability.

| Retry policy | Task statement | Public feedback | Failed source |
| --- | --- | --- | --- |
| `repair` | Yes | Yes | Yes |
| `rewrite` | Yes | Yes | No |
| `resample` | Yes | No | No |

Run each policy once with greedy decoding and once at temperature 0.75. The two controls answer different questions. Repeating the original request with greedy decoding measures how often the same output reappears. Sampling a new answer shows how much an extra draw can help. The instructions also differ between prompts, so this comparison measures complete policies.

## 1. Freeze one first attempt per task

Use the local base model, adapter, Python environment and trusted judge from the [3B setup](README.md). In the commands below, `TASKS` contains only dev or only test tasks, with IDs of the form `cf/contest/problem`. The evaluation subset must be fixed in advance. Keep all scored data private.

```bash
R=recipes/codeforge-coder-3b
D=runs/retry-study
mkdir -p "$D/predictions" "$D/judged"
python "$R/replay.py" problems --tasks "$TASKS" --out "$D/predictions/problems.jsonl"
python "$R/predict.py" --model "$BASE" --adapter "$LORA" \
    --problems "$D/predictions/problems.jsonl" --trials 1 --seed 71251 --budget 768 \
    --out "$D/predictions/first"
python "$R/replay.py" combine --stage first --inputs "$D/predictions/problems.jsonl" \
    --predictions "$D/predictions/first" --out "$D/first-raw.jsonl"
codeforge judge --tasks "$TASKS" --workers 3 --timeout 3 \
    --input "$D/first-raw.jsonl" --out "$D/first-scored.jsonl"
python "$R/replay.py" failures --tasks "$TASKS" --trials 1 \
    --first "$D/first-scored.jsonl" --out "$D/errors.jsonl"
```

Use `predict.py` only on the inference host. The remaining commands run on a trusted host with an [isolated judge](../../docs/judge.md). For separate machines, send only `problems.jsonl` and `errors.jsonl` to inference and return the prediction folders. Keep each scored file with its original metadata. Stop if there are no eligible retries.

## 2. Generate all six arms

```bash
for mode in greedy sample; do
    temperature=0
    if [ "$mode" = sample ]; then temperature=0.75; fi
    for policy in repair rewrite resample; do
        name="$policy-$mode"
        python "$R/predict.py" --model "$BASE" --adapter "$LORA" \
            --repairs "$D/errors.jsonl" --strategy "$policy" \
            --retry-temperature "$temperature" --trials 1 --seed 95171 \
            --budget 768 --batch 48 --token-budget 60000 \
            --out "$D/predictions/$name"
    done
done
```

Explicit `--strategy` enables matched retry batches. The planner orders the frozen inputs by the full repair prompt and reserves room for the longest of the three prompts for each row. The decoder receives only the chosen text. Each batch starts from a seed determined by the run seed, trial and batch offset, so a long completion cannot shift the seed of the next batch. All six runs must have the same plan fingerprint. This controls grouping and seed assignment. Actual prompt lengths, generated token counts and runtime can differ. Running without `--strategy` preserves the original 3B recipe's greedy retry schedule.

## 3. Judge the second answers and audit the comparison

```bash
for mode in greedy sample; do
    for policy in repair rewrite resample; do
        name="$policy-$mode"
        python "$R/replay.py" combine --stage repair --inputs "$D/errors.jsonl" \
            --predictions "$D/predictions/$name" --out "$D/$name-raw.jsonl"
        codeforge judge --tasks "$TASKS" --workers 3 --timeout 3 \
            --first-verdicts "$D/first-scored.jsonl" \
            --input "$D/$name-raw.jsonl" --out "$D/judged/$name.jsonl"
    done
done

python "$R/retry_study.py" --first "$D/first-scored.jsonl" \
    --predictions "$D/predictions" --judged "$D/judged" \
    --out "$D/retry-counts.json"
python "$R/retry_study.py" --counts "$D/retry-counts.json" --json
```

The audit verifies prediction checksums, the original failure inputs, verdict fingerprints, adapter, base files, batch assignments, software versions, retry masks, judge settings and scored source strings. A hidden-only failure receives no retry and supplies no feedback. The anonymous file contains numeric contest totals for first passes, retry opportunities, second passes, unchanged programs, timeouts and generated tokens. No task IDs, source or tests are exported.

The first table uses raw counts. Extra passes count successes among the eligible failures. Final passes add those successes to the frozen first passes. Mean generated tokens include invalid or truncated attempts. An exact repeat ignores outer whitespace. The second table gives seven prespecified contrasts, all using the original eligible failures as denominator. Paired percentile intervals use 10,000 contest draws with seed 17. These intervals are exploratory and unadjusted for multiple comparisons. They omit training variance and differences across new sampling seeds.
