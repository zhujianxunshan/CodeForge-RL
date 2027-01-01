# CodeForge-Coder-3B

**Built with Qwen** · [中文说明](zh-CN.md) · [LoRA on Hugging Face](https://huggingface.co/shiyunliu/CodeForge-Coder-3B) · [Original research](https://github.com/zhujianxunshan/CodeRepair-PostTraining/blob/main/docs/extension.md) · [Study protocols](protocols/README.md)

Use this recipe to try a real adapter, collect comparable solutions and repairs, or train a new adapter on your own data. The published checkpoint is the original research model `dpo43` converted to PEFT. CodeForge-RL implements the training objectives and evaluates those existing weights. The model and base are restricted to non-commercial research and evaluation under the [Qwen Research License](https://huggingface.co/shiyunliu/CodeForge-Coder-3B/blob/main/LICENSE.txt). The toolkit's MIT license covers the software.

## Inspect the results first

[Experiments and paired intervals](experiments.md) · [中文实验导读](experiments.zh-CN.md) · [Recompute from public records](reproduce.py)

Run `python3 -BS recipes/codeforge-coder-3b/reproduce.py` at the repository root. Use `--dev-only` to stop before reading independent scores. Add `--supplemental` for subsequent studies. The `--json` option includes the full set of contrasts.

On [416 independently scored problems](results/external/results.md), the released 3B passed 21 first answers and 23 after a possible retry. Bare 3B reached 13 and 14. The [separate 7B comparison](results/reference7b/results.md) reached 24 and 24. The released 3B had more first-submission timeouts than both. The primary three-seed comparison of the new 3B recipe against RPO was inconclusive. [APPS and TACO subsets](results/transfer/results.md) provide smaller first-answer checks.

For a controlled SFT comparison, [train on identical corrected programs](contexts.md) with the original repair prompt, the problem alone or an even split. The recipe checks all target token digests and reports each seed separately.

Starting from a common repair adapter, [compare DPO, RPO and SimPO](results/preferences/README.md) on the same 2,048 pairs. Then [change the training prompts](results/conditioning/README.md) to show the rejected program and public feedback. See exactly which failed copies became correct programs, using only the published aggregate tables.

We then [rechecked 7,623 historical programs](results/anchor/README.md) and kept 1,824 repairs and 1,840 preference pairs. In the new study, showing the failed program for the preference loss while hiding it for the extra supervision term added four final solves in 528 development attempts relative to using the same prompts for both terms. The paired interval includes zero. The problem-only model ranked first under the development rule.

In a [comparison of two ways to reject a repair](results/expansion/README.md), we changed 333 negatives in the same 2,144 pairs. Training against a real failed edit instead of the unchanged program gave ten more first passes but six fewer final passes across 528 development attempts. Both paired intervals include zero.

The [development study](results/dev/README.md) compares intermediate checkpoints, two new 3B training runs, separate solvers and repairers, and six retry settings. The [anonymous matrix](results/dev/dev-matrix.json) supports paired comparisons without access to the original submissions.

To evaluate an existing adapter on your own problems, copy the [evaluation configuration](../../examples/experiments/adapter.json), adjust its local paths and run `codeforge experiment --config adapter.json`. Use [matched retry batches](retries.md) to isolate the effect of the second prompt at a fixed temperature.

The [109-task report](results/README.md) separates first answers, one allowed retry and repairs of identical failures. Run this offline at the repository root with Python 3.9+ to verify the published rates and intervals.

```bash
R=recipes/codeforge-coder-3b
python3 "$R/summarize.py" "$R/results/contest-counts.json"
python3 "$R/summarize.py" "$R/results/contest-counts.json" --pass-at 1 2 4 8
```

The optional `--pass-at` table measures sampled first answers. Use it only when trial zero is greedy and all later attempts are independent samples from the same decoding settings. With `c` successes in `n` samples, the fraction of size-`k` subsets containing a pass is `1 − C(n − c, k) / C(n, k)`. We average over tasks and resample paired contests for the interval, following [Chen et al., equation 1](https://arxiv.org/abs/2107.03374) for the estimator. Greedy answers and retries have separate metrics. Anonymous counts cannot verify the sampling schedule.

## Start with the released weights

Run these commands in Bash at the root of a source checkout. Install PyTorch 2.10.0 for your device first. The reference inference environment used CUDA 12.8 and a 40 GB A100 per model process. The core commands work offline once the files are local. Download the model only after reviewing its license.

```bash
R=recipes/codeforge-coder-3b
BASE=models/Qwen2.5-Coder-3B-Instruct
LORA=adapters/CodeForge-Coder-3B
python -m pip install -r "$R/requirements.txt" .
hf download Qwen/Qwen2.5-Coder-3B-Instruct \
    --revision 488639f1ff808d1d3d0ba301aef8c11461451ec5 \
    --include '*.safetensors' '*.json' '*.txt' LICENSE --local-dir "$BASE"
hf download shiyunliu/CodeForge-Coder-3B \
    --revision 5d2af90565812eec034e3ab8a724f9f775b07c4b --local-dir "$LORA"
python "$R/verify.py" --model "$BASE" --adapter "$LORA"
```

The verifier checks the ten base files, release hashes and all 144 FP32 LoRA tensors. There are 3,686,400 trainable parameters. Use the final adapter once on the original base. The file-level revisions in `base-files.json` come from the original model mirror. The Hugging Face revision above identifies a snapshot with the same ten file contents.

For one local generation on a hand-written example, run the following. This command writes text only. Use a disposable judge for execution.

```bash
codeforge demo --out runs/example
codeforge generate --model "$BASE" --adapter "$LORA" --profile coder-3b \
    --tasks runs/example/tasks.jsonl --split test --samples 1 --temperature 0 \
    --out runs/one-answer.jsonl
```

## Evaluate three settings

Use your own [task catalog](../../docs/collection.md) with `split=test` and IDs of the form `cf/contest/problem` for contest grouping. The public repository does not redistribute the original questions, tests or submissions. The following commands assume one filesystem for convenience. In a split deployment, keep the catalog and judged files on the trusted judge. Copy only `problems.jsonl`, `*-errors.jsonl` and the inference code to the model host. Bring prediction directories back for scoring. Use a fresh working directory per experiment.

The batch predictor generates one greedy attempt and eight independent temperature-0.75 attempts per question, with a 768-token cap. Its `--resume` option verifies inputs, model, settings and completed trial files. Greedy retries use only failures observed on public tests. Truncated or empty programs count as invalid. Hidden-only failures receive no feedback or retry.

```bash
TASKS=private/test.jsonl
D=runs/paired
mkdir -p "$D"
codeforge validate --tasks "$TASKS"
python "$R/replay.py" problems --tasks "$TASKS" --out "$D/problems.jsonl"
# Run on the isolated judge before scoring. Use the same local image in every phase.
docker pull python:3.12-alpine
for name in base adapter; do
    opts=()
    if [ "$name" = adapter ]; then opts=(--adapter "$LORA"); fi
    python "$R/predict.py" --model "$BASE" "${opts[@]}" \
        --problems "$D/problems.jsonl" --out "$D/$name-first"
    python "$R/replay.py" combine --stage first --inputs "$D/problems.jsonl" \
        --predictions "$D/$name-first" --out "$D/$name-raw.jsonl"
    codeforge judge --tasks "$TASKS" --workers 3 --input "$D/$name-raw.jsonl" \
        --out "$D/$name-first.jsonl"
    python "$R/replay.py" failures --tasks "$TASKS" --first "$D/$name-first.jsonl" \
        --out "$D/$name-errors.jsonl"
done
```

Keep each model's own failures for end-to-end evaluation. Separately, send the adapter the exact failures used by the base model. Reuse the base repairs from the first comparison.

```bash
for name in base adapter fixed; do
    source=$name
    opts=()
    if [ "$name" != base ]; then opts=(--adapter "$LORA"); fi
    if [ "$name" = fixed ]; then source=base; fi
    python "$R/predict.py" --model "$BASE" "${opts[@]}" \
        --repairs "$D/$source-errors.jsonl" --out "$D/$name-repairs"
    python "$R/replay.py" combine --stage repair --inputs "$D/$source-errors.jsonl" \
        --predictions "$D/$name-repairs" --out "$D/$name-retries.jsonl"
    codeforge judge --tasks "$TASKS" --workers 3 \
        --first-verdicts "$D/$source-first.jsonl" --input "$D/$name-retries.jsonl" \
        --out "$D/$name-judged.jsonl"
done
codeforge evaluate --baseline "$D/base-judged.jsonl" --input "$D/adapter-judged.jsonl" \
    --strict --out "$D/end-to-end"
codeforge evaluate --baseline "$D/base-judged.jsonl" --input "$D/fixed-judged.jsonl" \
    --strict --out "$D/fixed-repair"
python "$R/compare.py" --base "$D/base-judged.jsonl" --adapter "$D/adapter-judged.jsonl" \
    --fixed "$D/fixed-judged.jsonl" --strict --out "$D/aggregate"
python "$R/summarize.py" "$D/aggregate/contest-counts.json"
```

This full comparison assumes both models have observable failures. For a perfect run or one with only hidden failures, report first answers using `codeforge evaluate`. A fixed repair estimate requires eligible observations. For other problem ID schemes, use the standard [task-level paired report](../../docs/evaluation.md).

Keep the original JSONL files with their `.meta.json` sidecars. The current batched runner records the generation schedule, temperature, seed, token limits, batching, device, dtype, software versions and base-file digest. The adapter weight and configuration digests follow both stages through scoring. When judging a retry, the toolkit also verifies the exact public feedback used by the generation host. The older 109-task archive predates these sidecars. Replay it descriptively without `--strict`. For development data pass `--split dev` to `compare.py` and set `--trials` to the actual number of first attempts per task.

`compare.py` rejects missing trials, modified first verdicts in the fixed arm and incomplete retry masks. It exports numeric counts grouped by contest. A paired bootstrap samples whole contests with replacement 10,000 times with seed 17. Repeated attempts stay together. Each question contributes equally to the mean. The fixed repair metric uses only questions with at least one observable error. Intervals describe the selected problems and frozen checkpoints. They omit retraining variance.

For two independent runs without a fixed-failure experiment, replace `--fixed PATH` with `--own-only`. This still compares first passes, final passes, coverage and first timeouts. It omits the paired repair comparison.

## Try two adapters on one base

The single-device [retry adapter option](../../docs/collection.md#use-a-different-adapter-for-retries) handles only public failures. Use two standard q/v adapters trained against the same base. The following check compares raw generated tokens against loading each checkpoint separately. It uses three hand-written examples, alternates solving and repairing, and never runs the generated programs. Omit `--solver` to check bare-base solving.

```bash
python "$R/check_switch.py" --model "$BASE" --solver adapters/repair-grpo --repairer "$LORA"
python "$R/check_switch.py" --model "$BASE" --repairer "$LORA"
```

On an A100 the original GRPO solver plus the released DPO repairer matched all 262 generated tokens. The base plus the same repairer matched all 219. This checks implementation equivalence on six calls per pair. The [development results](results/dev/README.md) used separate batched prediction runs and frozen verdicts.

## How to check the training math

Run the [CPU cross-check](../../docs/training.md#cross-check-the-research-implementation) against a pinned checkout of the original project. It compares losses, gradients and updates on synthetic inputs. Separately, the archived inputs were checked across all three stages, including the labels and token weights for 8,192 repairs, 384 rollout prompts and 4,096 DPO completions. See the [preparation guide](data.md) for details.

## Where the adapter came from

Early repair training reduced copying. Independent solving still lagged on some external subsets. The last stage used first attempts already collected during repair data generation. A passing program and a comparably long wrong answer for the same problem formed a preference pair. The model saw only the problem statement in that stage.

| Stage | Inputs used in the original run | Optimizer batch | Seed | Learning rate |
| --- | --- | ---: | ---: | ---: |
| Repair SFT | 8,192 examples over 1,538 problems | 32 | 17 | 1e-4 peak |
| Online repair GRPO | 384 error states with training tests | 6 states × 6 samples | 17 | 5e-6 |
| First-answer DPO | 2,048 pairs over 501 problems | 16 | 43 | 4e-5 |

The initial pool held 1,816 selected CodeContests training problems. The three stages used 1,543 distinct problems in total. There is overlap across stages. Read [data preparation](data.md) for the selection criteria and schemas. The original release comes from the original training code. The following commands create a **new experiment**.

```bash
T=private/prepared
codeforge train --profile coder-3b --method sft --model "$BASE" \
    --data "$T/sft.jsonl" --out adapters/repair-sft
codeforge train --profile coder-3b --method grpo --model "$BASE" \
    --adapter adapters/repair-sft --data "$T/grpo.jsonl" --tasks "$T/tasks.jsonl" \
    --out adapters/repair-grpo
codeforge train --profile coder-3b --method dpo --model "$BASE" \
    --adapter adapters/repair-grpo --data "$T/dpo.jsonl" --out adapters/first-dpo
```

Run GRPO only with the [isolated Docker judge](../../docs/judge.md). The profile uses rank 16, alpha 32, query/value projections and no dropout. All stages use one epoch, AdamW betas (0.9, 0.95), and gradient clipping at 1. Each stage initializes a new optimizer. Pass `--batch` for a smaller pool whose size is a multiple of that batch.

- **SFT** masks the prompt and forced opening fence. Changed answer tokens get 4× weight. Cross-entropy is normalized by the sum of weights across the batch. The first differing position receives a 0.02 penalty against copying the old token. Weight decay is 0.01. The 256-step schedule warms up for 18 steps and decays to 15% of peak.
- **GRPO** draws fresh programs at temperature 0.8, uses binary execution rewards on training checks, skips equal-reward groups and makes two clipped updates per informative batch. The ratio range is [0.8, 1.2]. The KL coefficient and weight decay are zero. The original order of error states is retained.
- **DPO** uses summed answer log probabilities, a frozen reference at the GRPO checkpoint, β = 0.1, no auxiliary cross-entropy and zero weight decay. The archived data yield 128 updates.

CodeForge runs PEFT adapters with per-example gradient accumulation. The research implementation used custom LoRA modules and variable-width microbatches. The order in which random numbers are consumed during generation, the judge runtime, mixed-precision arithmetic and kernel choices can all change results. The port matches the training inputs and intended losses. Exact checkpoint regeneration would require the archived data and original runtime. This release validates the existing weights by inference.
