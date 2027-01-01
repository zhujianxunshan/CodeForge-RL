# Measure first answers and repairs on the same problems

[3B example with rechecked labels and matched answer tokens](../recipes/codeforge-coder-3b/results/anchor/README.md) · [3B experiment with real failed edits](../recipes/codeforge-coder-3b/results/expansion/README.md)

A passing program tells you that it satisfied this task's tests. It does not tell you whether a model would write it after seeing a specific error. This guide keeps those two kinds of evidence separate. All scripts below run from a source checkout. Keep your catalogs, generated text and adapters private unless their terms allow redistribution.

## Decide what a negative means

| Training comparison | Preference prompt | Rejected answer | What is observed |
| --- | --- | --- | --- |
| First answer | Problem | Failing first answer | Both programs were judged on this problem |
| Copy | Problem, failed code, public error | The same failed code | Repeating this error would fail |
| Observed | Same repair prompt | A changed, failing retry | A policy generated that retry after this error |

In all three rows the chosen program can be an independently generated solution that passed the tests. Only the negative in the last row needs to be an actual reply to that error. A hidden failure can reject a program, but its hidden case and output must never enter the prompt.

For a single catalog of collected trajectories, the shortest path is [`build-data --dpo-context`](data.md#use-public-errors-in-preference-pairs). The following procedure is for experiments with an existing pool and new rollouts.

## Recheck labels before fitting

Use a training-only catalog. Supply `repair` examples for SFT and `first` pairs for preferences. Check dates, problem identities and related contests against evaluation data before collecting. Follow the [judge isolation guide](judge.md) before executing code. Run this part on the judge machine.

```bash
codeforge verify-data --tasks private/train.jsonl \
    --sft private/repairs.jsonl --dpo private/pairs.jsonl \
    --workers 2 --timeout 3 --out private/check
python examples/verified_preferences.py --tasks private/train.jsonl \
    --sft private/repairs.jsonl --dpo private/pairs.jsonl \
    --verification private/check --sft-batch 32 --pair-batch 16 \
    --out private/verified
```

The builder joins each program to a verdict by exact source, task ID and case fingerprint. It rejects missing evidence and any conflicting task text. It keeps verified positives and wrong-answer negatives, rebuilds the visible error from the judge and removes duplicates. Records are ordered by a stable digest before trimming an incomplete batch. Check `counts.json` for exclusions. Small toy sets need smaller batch sizes.

- `sft.jsonl` contains repair targets for the common parent.
- `first.jsonl` gives every pair the problem alone.
- `mixed.jsonl` presents half the eligible public errors in the prompt.
- `public.jsonl` presents every eligible public error.

The three preference files share the exact answer pairs in the same order. A repair prompt has more input tokens. Equal update counts therefore do not imply equal computation.

## Compare DPO, RPO and SimPO

Start from a local SFT adapter, its base model and a single file of training pairs. Use `import-training --method dpo` for [your own labeled data](import-data.md#import-labeled-sft-or-preference-data) or take `first.jsonl` from the verification step above. The example below assumes a chat tokenizer. Set `--profile plain` for a text-only base without a chat template.

```bash
python examples/paired_preferences.py --model models/base --adapter runs/parent \
    --data private/verified/first.jsonl --out runs/objectives \
    --device cuda --profile default --batch 8 --micro-batch-tokens 1536 \
    --seeds 17 29 43 --checkpoint-every 25 --dry-run --check-tokens
```

This plans nine independent fits. It checks every configuration before starting the first fit. Compare `token_budgets` by run, then remove `--dry-run --check-tokens` to train. Use `--resume` with unchanged inputs and settings to verify completed adapters and continue from the last saved update. Add `--devices 2` to both planning and training to use two local workers within each fit. The global batch stays at eight pairs.

The [comparison script](../examples/paired_preferences.py) trains each adapter from the same parent in sequence. It checks the parent and output hashes, paired answers, optimizer steps and learning rate schedule. The last line of each training history records the loss for its own objective. The three values have different scales. Evaluate the adapters on held-out development problems before choosing a method. See [objective definitions and hyperparameters](baseline-notes.md).

## Protect the chosen answer

For a shared parent and the same pairs, compare DPO, RPO and [DPO-Positive](https://arxiv.org/abs/2402.13228v2). Each uses β = 0.1. RPO adds a chosen-token mean loss with weight 0.2. DPO-Positive penalizes a decrease in the chosen log probability sum with λ = 5. All three use the same reference policy.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python examples/paired_preferences.py --chosen-study --deterministic \
    --model models/Qwen2.5-Coder-3B-Instruct --adapter runs/parent \
    --data private/verified/first.jsonl --out runs/chosen \
    --profile coder-3b --device cuda --batch 16 --micro-batch-tokens 2560 \
    --seeds 17 29 43 --dry-run --check-tokens
```

Remove `--dry-run --check-tokens` to fit all nine adapters. For one DPOP fit use the [training command](training.md#preference-losses-and-public-failures). Score identical answer pairs before and after training with `codeforge score-pairs`. A change in how likely the model finds a supplied solution is only a diagnostic. Evaluate new generations on separate problems to check solving and repair.

## Separate preference and likelihood prompts

Use a fresh output directory for each run. The following commands use the Qwen2.5-Coder-3B-Instruct profile. The ordinary chat and plain profiles also support the same objectives.

```bash
model=models/Qwen2.5-Coder-3B-Instruct
codeforge train --profile coder-3b --device cuda --model "$model" \
    --method sft --data private/verified/sft.jsonl --seed 17 --batch 32 \
    --micro-batch-tokens 2560 --out runs/parent
for condition in solver mixed anchor; do
    prompts=mixed
    likelihood=pair
    if [ "$condition" = solver ]; then prompts=first; fi
    if [ "$condition" = anchor ]; then likelihood=problem; fi
    for seed in 17 29 43; do
        codeforge train --profile coder-3b --device cuda --model "$model" \
            --adapter runs/parent --method dpo --preference-loss rpo \
            --rpo-anchor "$likelihood" --rpo-alpha 0.2 --beta 0.1 \
            --seed "$seed" --batch 16 --lr 0.00004 --micro-batch-tokens 2560 \
            --data "private/verified/$prompts.jsonl" --out "runs/$condition-$seed"
    done
done
```

RPO adds the mean negative log likelihood of the chosen answer to the DPO loss. With `pair` it uses the prompt in the training row. With `problem` it also teaches the solution from the problem alone on repair examples. Both completions and the frozen reference still use the same repair prompt for their preference comparison. This second prompt adds work. It requires a nonzero RPO weight and at least one repair example.

Compare `response_pairs_sha256` for all three conditions, `pair_tokens_sha256` for mixed and anchor, and `chosen_prompt_sha256` for solver and anchor. The hashes should match within each comparison. Inspect `problem_supervision` and the per-step counters for extra passes. Hashes cover input order before shuffling. Match the training seeds, base, parent and optimizer settings too.

## Check where a token penalty helps

A preference can improve while particular tokens in the passing program become less likely. The optional `rpo_token_guard` adds a cost when a selected token's log probability falls more than 0.1 nat below the starting adapter. Both models see the same prefix of the passing program. The extra loss is half the mean excess drop on the selected positions in each pair. It sits outside the pair loss, so increasing the rejected program's penalty cannot cancel it.

Use an unchanged RPO control and three treatments from the same SFT parent. Run the following from a checkout with the training dependencies installed. Omit `--dry-run` after checking paths and inputs. On CUDA, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` in the training process before requesting deterministic operations.

```sh
python examples/paired_preferences.py --guard-study --deterministic \
    --model "$model" --adapter runs/parent --data private/verified/first.jsonl \
    --seeds 17 29 43 --batch 16 --micro-batch-tokens 2560 \
    --out runs/guard --dry-run
```

For a single stage use `--method dpo --preference-loss rpo --rpo-token-guard edits`. It requires the usual pair prompt and a positive RPO coefficient. The command works with single-device and replicated training. In a JSON or YAML stage, set `rpo_token_guard` to one of the following values or omit it for ordinary RPO.

| Value | Chosen positions |
| --- | --- |
| `edits` | Start of each differing block in a token alignment, or the next token after a deletion |
| `shifted` | Same count, rotated by half the answer length with wraparound |
| `all` | Every chosen token including EOS |

A different implementation can change many tokens without changing behavior. The `edits` positions identify textual differences, and can include formatting or renaming. See the [experimental protocol](../recipes/codeforge-coder-3b/results/edits/protocol.md) for alignment details and comparison rules. In `training.json` look at `token_guard.active / token_guard.observed` for the fraction exceeding the tolerance immediately before their updates. This measures the penalty during training. Evaluate actual passes separately.

## Match reference and policy batches

With BF16, the same frozen model can assign slightly different scores to the same token when neighboring examples or padding change. A small difference matters near a hinge threshold. The default reference pass groups rows across the full dataset for throughput. To use the same grouping for the parent and policy in one epoch, add `--reference-batching optimizer` to `codeforge train`, or put `"reference_batching": "optimizer"` in a DPO stage. This applies to DPO, DPO-Positive and RPO, including RPO with the token penalty. SimPO has no frozen parent.

Before the first update the trainer reproduces the seeded shuffle, rank assignment and microbatch partition. It caches only the scores each rank will need. Resuming from a checkpoint rebuilds them from the original parent. This option is limited to one epoch because a new shuffle changes batch membership. It may increase reference time. Repeating a shape does not guarantee identical results across devices, kernels or software versions.

For a numerical check with the `coder-3b` profile, keep the parent unchanged and compare global and optimizer-shaped reference passes against the same shuffled policy pass. The command reads local training pairs, never runs candidate programs and saves counts and costs by batch. It requires the original 3B environment, PEFT 0.18.1 and BF16 CUDA.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python examples/calibrate_token_guard.py \
  --model "$BASE" --adapter "$SFT" --data "$PAIRS" \
  --batch 16 --micro-batch-tokens 2560 --seed 17 --out runs/calibration.json
```

An active position in this check measures a numerical difference before learning. It cannot be subtracted from post-update activations to estimate a true effect. See the [matched comparison](../recipes/codeforge-coder-3b/results/matched/protocol.md) for the controls.

## Add real failed retries

Use [collected, judged attempts](collection.md) for training tasks only. `base`, `student` and `teacher` take first-only verdicts. The student and teacher inputs are optional. `retries` contains both the original first verdict and the real repair. Only one witnessed retry per initial program is supported. Files can be sharded by task. Use the same training cases as the historical audit and the local 3B tokenizer.

```bash
python examples/expand_preferences.py --model models/Qwen2.5-Coder-3B-Instruct \
    --tasks private/train.jsonl --history private/verified/first.jsonl \
    --audit private/check/verdicts.jsonl --base private/base-first.jsonl \
    --student private/student-first.jsonl --teacher private/teacher-first.jsonl \
    --retries private/retries.jsonl --out private/expanded
```

The expansion adds at most one new comparison per task. It takes the first passing base answer by trial number, falling back to a passing student and then teacher. The rejection is the earliest base wrong answer. If the chosen comparison is inconsistent, identical, a historical duplicate or outside the token budget, the task contributes no fresh pair. Fresh pairs are sorted by digest and trimmed to complete batches. There is no search for a replacement pair.

The historical pool is fixed. Only a visible wrong answer with an eligible changed, failed retry gets a repair prompt. Conflicting or over-budget retry evidence leaves that row problem-only. With at least one batch of such rows the output has three files. Use `replay.jsonl` with `--rpo-anchor pair` and `copy.jsonl` and `observed.jsonl` with `--rpo-anchor problem`. Otherwise only `replay.jsonl` is written. Inspect `counts.json` before training. The chosen targets and likelihood prompts must match across all arms. A changed rejection can change token counts even when step counts match.

## Inspect the first token where the answers differ

If a model copies fewer mistakes, check which tokens become more likely. The [first-divergence example](../examples/first_divergence.py) uses **training** pairs in which the rejected answer is an exact copy of the public failure. It first prepares the answer token IDs used by the trainer. It then gives the model the common prefix of both programs and inspects the distribution at the first difference. This is teacher forcing. The same model might have generated a different prefix by itself.

Start with a [public-context DPO pool](data.md#use-public-errors-in-preference-pairs). Filter out problem-only pairs and actual changed retries. Keep this file private.

```python
from codeforge.io import dump, read_jsonl

pairs = read_jsonl("runs/pairs-public/dpo.jsonl")
copied = [p for p in pairs if p["kind"] == "repair" and p["code"] == p["rejected"]]
if not copied:
    raise ValueError("No copy negatives with public feedback")
dump("runs/copied.jsonl", copied, lines=True)
```

Run from a checkout with the training dependencies installed. Repeat with a different local adapter or omit `--adapter` to score the base. Set `--profile` to the training profile. This example reads a generic chat model, defaults to BF16 CUDA and accepts `--device cpu` for small models.

```bash
python examples/first_divergence.py --model models/base --adapter adapters/dpo \
    --profile default --data runs/copied.jsonl --out runs/dpo-tokens.json
```

For each file, recorded in the order of the `--data` flags, `first` uses just the problem and `repair` adds the failed submission and public feedback. The answer prefix is identical. Before comparing models, match the row digest, prefix and label digest, tokenizer, profile and numeric precision.

- `mean_probability` gives each row equal weight. It separates the next token of the passing program, the original token and all remaining probability mass. An alternative token may lead to another valid program.
- `top_counts` uses the highest logit. Exact ties use the smaller token ID and count toward `ties`. `different_at_start` counts pairs with no common answer tokens.
- `--details` includes private probabilities in input order. The example never executes a program. Run actual [evaluation](evaluation.md) separately to measure correctness and unchanged completions.

## Compare checkpoints

Run [both evaluation views](evaluation.md) on development tasks. Report first and final passes on all tasks and recovery on the same frozen failures. A different number of failures per policy makes the conditional repair rates on their own errors hard to compare. Count timeouts and unchanged retries. Use `codeforge recheck --sensitivity` to measure execution variability.

Select the recipe and checkpoint **before** scoring any independent test outcomes. For a three-seed study, report each seed and the mean. Resample related problems together. Keep the original scores if rechecks disagree and report the size of the disagreement. See [baseline definitions](baseline-notes.md) for the objectives and their limits.
