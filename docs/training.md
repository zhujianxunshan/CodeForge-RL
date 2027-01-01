# Train local LoRA adapters

CodeForge keeps a full local causal language model in each training process. Choose local Transformers weights in safetensors format and a tokenizer with an EOS token. The [Qwen example](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct) uses an instruction model. Obtain the weights separately and check the model and data terms before sharing adapters.

For online GRPO on a GPU server without Docker, [keep the tests on a separate judge](separate-judge.md). The trainer sends sampled programs and receives a binary reward for each.

If the same task has wrong answers and execution failures, [compare two negative programs per prompt](paired-negatives.md) with DPO or RPO.

## Use more than one GPU on a node

Set `CUDA_VISIBLE_DEVICES` to the devices allocated to the job. Start the launcher once with `--devices N`, or set `devices` in an SFT or preference stage. Run the following from an environment with an NCCL-enabled PyTorch build and prepared training data.

```bash
CUDA_VISIBLE_DEVICES=0,1 codeforge train --method sft --device cuda --devices 2 \
    --model models/base --data private/sft.jsonl --batch 16 --out runs/parallel-sft
CUDA_VISIBLE_DEVICES=0,1 codeforge train --method dpo --device cuda --devices 2 \
    --model models/base --data private/dpo.jsonl --batch 16 \
    --adapter runs/parallel-sft --out runs/parallel-dpo
```

- `--batch 16` sets the **global optimizer batch**. Two workers normally process eight rows each. Worker count must fit inside a full batch. A short tail contributes exactly its actual rows, with no padding examples. The 3B profile requires complete batches. `--micro-batch-tokens` applies within a worker.
- Every GPU holds the full frozen base and one LoRA. Each worker reads the same files. A preference margin is computed once per pair at the start and shared. Workers divide the loss by the global denominator, sum LoRA gradients and then clip and update. Rank zero saves a single portable PEFT checkpoint. Reusing the same seed and global batch does not guarantee identical weights across hardware, reduction orders or padding settings.
- CodeForge uses a private, temporary file for rendezvous. Use a local output filesystem and run a single launcher. Do not nest it inside `torchrun`. For a small CPU check with Gloo use `--device cpu --devices 2`. GRPO, generation and evaluation remain single-device commands. Use isolated output directories for independent jobs.

See the [single-node checks](../recipes/codeforge-coder-3b/results/replicas/README.md) for the measured numerical differences.

## Request deterministic training operations

A training seed fixes shuffling and initialization. Floating-point reductions can still yield different weights. To ask PyTorch for deterministic operations on a particular machine, set the cuBLAS workspace for the command and pass `--deterministic`.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 codeforge train --method sft --device cuda \
    --model "$MODEL" --data train/sft.jsonl --seed 17 --deterministic \
    --out adapters/sft-17
```

For a configured experiment, set `"deterministic": true` in each training stage you want to check. Set the same environment variable before launching the experiment on CUDA. CPU fits need only the flag. Token previews report the request without testing kernels.

Each training process disables cuDNN benchmarking for that stage and asks PyTorch to raise on known nondeterministic operations that have no deterministic implementation. This can slow training. The training record includes the flag and, on CUDA, the workspace setting. Keep the device count, hardware, software, inputs and batching fixed when comparing two fits. Check both the loss history and the saved adapter digest. The option covers the training operations only. It cannot guarantee identical execution times, judge feedback, sampled outputs or results across platforms. See [PyTorch's reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html).

In a [3B check on one A100 host](../recipes/codeforge-coder-3b/results/generic/determinism.md), two independent default SFT runs with the same seed diverged at the second loss. Two runs requesting strict operations matched for 57 updates and exported identical adapter files. The CLI reproduced those weights. A separate pair of 115-step RPO fits also matched.

## Choose a model profile

For dense Qwen3.5 snapshots, use the separate [direct-answer profile and training environment](qwen35.md). It checks the chat template before prefilling the Python fence and keeps generation settings independent of the checkpoint's sampling defaults.

| Profile | Suitable model | Prompt |
| --- | --- | --- |
| `default` | Local instruction model with a chat template | User message rendered by the tokenizer |
| `fenced` | Chat model supporting an assistant prefix | Default user message followed by a prefilled Python code fence |
| `plain` | Local causal LM without a chat template | Plain instructions, optional BOS and no chat role markers |
| `coder-3b` | Qwen2.5-Coder-3B-Instruct using the research recipe | The pinned 3B prompts and optimizer settings |

Pass the same `--profile` for training and inference. In an experiment file use the top-level `profile` key. A base LM may need SFT on known solutions before it can emit a complete Python code block. Inspect the data audit before relying on self-generated examples.

If many responses contain prose around the requested code, try `--profile fenced` on a separate training or development run. The assistant's opening Python fence becomes part of the input. SFT and preference training score the program and closing fence, then EOS. At inference and during GRPO, decoding can stop when the fence closes. An answer without a closing fence stays invalid, even if the model emits EOS. This profile uses the model's own tokenizer and EOS ID. Check a few batches before scaling up because tokenizers differ in how they encode backticks. Keep invalid outputs in the evaluation denominator.

Fresh adapters target `q_proj` and `v_proj` when present. The generic profiles also recognize fused projections named `c_attn`, `query_key_value`, `qkv_proj` or `Wqkv`. The [cross-model checks](../recipes/codeforge-coder-3b/results/generic/README.md) cover Pythia, SmolLM2 and two Qwen sizes on A100 GPUs. The test suite fits and reloads tiny Qwen2 and GPT-2 models on CPU. Projection names alone cannot guarantee compatibility. The model must work in the installed Transformers version without running repository code. Use a small local batch to confirm the tokenizer, targets and reload path before scaling up.

## Check the installation on CPU

With the training extra installed, run `sh examples/check_prepared.sh` from a source checkout. This [offline example](../examples/check_prepared.sh) builds a tiny Qwen2 model, imports two labeled pairs, checks token budgets, trains SFT → DPO, reopens the completed run with `--resume` and compares the two adapters on the same programs. It runs no submissions. Inspect `runs/prepared-cpu/score-dpo/summary.json` for [changes in likelihood](evaluation.md#score-fixed-preference-pairs). Pass a fresh output directory as the first argument to run it again.

To test optional data readers, CPU training, save and reload, and two-process Gloo on tiny local models, install `python -m pip install '.[train,config,parquet]'` then run `sh scripts/check-optional.sh` from the source checkout. Docker integration tests require a separate opt-in. For real judge checks use an [isolated machine](judge.md).

Run these commands from the repository root. Python 3.11 or 3.12 is recommended for the training dependencies.

```bash
python -m pip install -e '.[train]'
codeforge train --help
HF_HUB_OFFLINE=1 python -m unittest discover -s tests -p test_training.py -v
```

The tests create a tiny random Qwen2 model and tokenizer locally. They check adapter updates, reloading, generation and input validation. The GRPO update test supplies deterministic responses and judge verdicts so it needs no Docker daemon. See the [judge tests](judge.md) to check actual container execution separately.

To exercise the [experiment runner](experiments.md) with real CPU training and a dedicated local Docker judge, run `sh examples/check_experiment.sh` from the checkout. It stops and resumes after collection and after training, verifies the SFT → DPO → GRPO adapter hashes, and checks that the dev report loads all stages. It uses a small synthetic training fixture.

## Check token lengths before loading weights

For a [prepared project](import-data.md#import-labeled-sft-or-preference-data), check all stages with the same profile and settings used for training.

```bash
codeforge experiment --config fit/experiment.json --until train --dry-run --check-tokens
```

**Before copying large weights.** With the training extra installed, put the matching `config.json`, tokenizer files and chat template in the configured `model` directory. Supply the prepared training files and any task catalog referenced by the configuration. You can leave the base and LoRA weights on the training machine.

```bash
codeforge experiment --config fit/experiment.json --until train --dry-run --tokenizer-only
```

The preview reports `weights_checked: false` and omits the run fingerprint. On the training host, repeat with `--check-tokens` and the full model. For each stage compare these fields under `token_budgets` with the preview and later with `train-NAME/adapter/training.json`.

- `normalized_rows_sha256` identifies the normalized input rows in file order, before assigning any alternative SFT prompts.
- `encoded_rows_sha256` identifies the actual encoded training rows before shuffling or scoring the reference. It includes prompt tokens, answer tokens where applicable and SFT edit weights. It catches changes to a chat template even when the sequence lengths stay equal. GRPO has only prompts at this point.

These values help diagnose differences between hosts. You still need to check the model, optimizer settings and rollout limits. The [CPU example](../examples/check_prepared.sh) verifies both digests for an SFT → DPO run.

For a single prepared stage, add `--dry-run` to the intended training command. With the training dependencies installed you only need the local model config and tokenizer files. This is useful on a laptop before sending any records to a GPU host.

```bash
codeforge train --method dpo --profile default --model study/models/base \
    --data study/private/dpo.jsonl --batch 8 --micro-batch-tokens 1536 \
    --out study/adapters/dpo --dry-run
```

This checks the training schema, effective context cap and actual prompt and answer tokenization, including any problem-only RPO supervision. It does not load weights, initialize workers, execute submitted code, contact a judge, or create the adapter directory. Keep the output path available for the actual run. The experiment-level [`--dry-run`](experiments.md) checks the stage plan. This command measures one available dataset.

- `tokens_per_epoch` lists totals, nearest-rank p50 and p95, and the maximum. `longest_sequence` uses the longer answer per pair or reserves a complete rollout on each GRPO prompt. Count `extra_prefix` and `extra_target` as additional work for RPO with problem-only supervision. Token counts exclude padding.
- `optimizer_steps` counts SFT or preference updates across epochs with a global optimizer batch. `main_rows_over_group_budget` counts examples too large to share a microbatch. They run alone. GRPO reports a completion budget, since groups without reward variation can skip updates.
- If any record exceeds a hard limit, inspect the indicated row before revising your dataset. The command never truncates it. A successful preview cannot confirm GPU memory, model-specific LoRA targets, adapter compatibility or correctness of training labels.

The [four-model check](../recipes/codeforge-coder-3b/results/generic/README.md) compares these estimates with actual training manifests.

## Train on your data

Use the [data builder](data.md) or [map existing labels](import-data.md#import-labeled-sft-or-preference-data) to prepare nonempty training files for the stages you plan to run. In the shell example, `runs/train` contains those files and `tasks.jsonl` contains the original task definitions. Choose a fresh output directory for each command.

```bash
MODEL=models/Qwen2.5-Coder-3B-Instruct
DATA=runs/train
TASKS=tasks.jsonl

codeforge train --method sft --model "$MODEL" --data "$DATA/sft.jsonl" \
    --tasks "$TASKS" --out adapters/sft --batch 8 --epochs 1

codeforge train --method dpo --model "$MODEL" --adapter adapters/sft \
    --data "$DATA/dpo.jsonl" --tasks "$TASKS" --out adapters/dpo --batch 4
```

Both stages accept a local starting adapter. Omitting `--adapter` creates fresh LoRA weights at rank 16 and alpha 32. Changing `--rank` sets alpha to twice that value for fresh adapters. Each run starts a new AdamW optimizer. The output directory contains a PEFT adapter that requires the same base model and tokenizer for inference. PEFT metadata can include local model paths, so inspect it before publication.

Each adapter includes a `training.json` manifest with effective settings, dependency versions, example counts, normalized training-row digest and SHA-256 hashes for the input and saved adapter weights. Providing `--tasks` adds a digest of the cases used by those training tasks. GRPO records the judge image ID, total completions, passes, groups and groups with varied rewards. This manifest omits prompts and local paths. Keep a separate record of the exact base model revision.

### Move a trained adapter to another machine

The original PEFT config and generated model card can contain the training machine's local paths. Export a separate inference copy with the training extra installed. Use the actual base identifier for your adapter.

```bash
codeforge export-adapter --adapter runs/repair/train-dpo/adapter \
    --base-id Qwen/Qwen2.5-Coder-3B-Instruct --out adapters/portable
cd adapters/portable
shasum -a 256 -c SHA256SUMS
```

The command reads a completed CodeForge training directory. It checks the weight hash, trainable parameter count, rank, LoRA matrix pairs for separate or fused projections and finite values on CPU, then writes the original safetensors bytes, a minimal inference config and a checksum file. It accepts the standard CodeForge causal language model LoRA layout, with zero dropout and alpha twice the rank. Custom tuners and checkpoints without a compatible training manifest need a separate export procedure.

Load the copy with the exact base and tokenizer used for training. The base ID is supplied by the operator and does not prove which revision was used. Export runs locally and excludes the generated card, private logs and data. Before distributing weights, check data permissions, model terms, attribution and the risk of memorization. Keep the original private run for provenance.

The `history` array records the batch number, epoch, cumulative optimizer steps and learning rate. SFT and DPO add batch loss. GRPO records passing completions, total rollouts and groups with unequal rewards. A flat step count can mean that all completions in a group received the same reward. The HTML report plots these traces separately because their units differ.

GRPO samples new programs during training. Prepare the [Docker judge](judge.md) and a trusted local image first. The following command creates a separate branch from SFT so you can compare its performance to the DPO branch with the same evaluation settings.

```bash
codeforge train --method grpo --model "$MODEL" --adapter adapters/sft \
    --data "$DATA/grpo.jsonl" --tasks "$TASKS" --out adapters/grpo \
    --samples 6 --temperature 0.8 --max-new-tokens 768 --batch 1
```

To run SFT → GRPO → DPO, use `--adapter adapters/grpo` and a fresh `--out` in the DPO command. The selected starting weights determine the DPO reference.

## Check for first-answer regressions

If ordinary SFT hurts first attempts, compare a smaller learning rate with [dynamic fine-tuning and first-answer KL](first-answer-kl.md). `--sft-loss dft` scales each supervised token by its current detached probability. `--first-kl 1` adds a frozen-base distribution target at the opening positions of first-answer examples. Compare `--first-kl-mode uniform` at the same number of positions to test whether placement matters. Always include the unchanged base. Report execution outcomes and training cost alongside the loss.

## Hold the target programs fixed

Two questions need different controls. [Changing the source pool](data.md#compare-first-answer-repair-only-and-mixed-sft) measures the effect of selecting genuine first answers or repairs. The question here is how much the failed program and feedback help when the correct solution stays the same.

Build the repair file **once**. Run each arm from the same base, using the same seed, batch size and order of input rows. One repair record contributes exactly one supervised target in each run.

```bash
codeforge build-data --input runs/collection.jsonl --sft-source repair --out runs/repairs
for view in repair problem balanced; do
    codeforge train --method sft --model "$MODEL" --tasks "$TASKS" \
        --data runs/repairs/sft.jsonl --sft-context "$view" \
        --batch 8 --seed 17 --out "adapters/$view-17"
done
```

| `--sft-context` | Information in the prompt |
| --- | --- |
| `repair` | Problem, failed program and public feedback |
| `problem` | Problem only, paired with the same corrected program |
| `balanced` | Half each, with a difference of at most one example per task and overall |

The problem-only targets come from successful repairs. Treat them as relabeled supervision. They give no evidence that the model solved those tasks on its first attempt. The balanced assignment is deterministic across training seeds. Different prompt lengths change input token counts and compute time.

All three settings enforce plain answer cross-entropy (`--edit-weight 1 --copy-penalty 0`). Omitting `--sft-context` keeps the usual training objective. With the 3B profile, the matched runs also skip length sorting within each batch to keep the exact example order.

Check `training.json` before comparing checkpoints. The source digest (`normalized_rows_sha256`), `target_sha256`, `target_tokens_sha256`, `supervised_tokens` and `steps` must agree. Compare `kinds` (source) with `prompt_kinds` (used for training) and inspect `input_tokens`. Use a separate development set to score independent solutions, self-repairs and repairs of a common set of mistakes.

The [matched training example](../examples/matched_sft.py) runs these checks automatically. It trains three independent adapters per seed, one after another. The default uses one device per fit. With a single repair, the balanced and problem-only prompts coincide. Use multiple tasks and examples for a meaningful comparison.

```bash
python examples/matched_sft.py --model "$MODEL" --tasks "$TASKS" \
    --data runs/repairs/sft.jsonl --batch 8 --seeds 17 29 43 \
    --out runs/prompts --dry-run
```

Add `--check-tokens` to inspect the budget for each prompt assignment. Both the SFT and [paired preference examples](preference-experiments.md#compare-dpo-rpo-and-simpo) support `--devices`, `--micro-batch-tokens` and `--checkpoint-every`. Set the same values for each condition. Remove both dry-run flags to train. Use `--resume` on the same inputs after an interruption. Each adapter lives under `runs/prompts/NAME/train-sft/adapter`, for example `repair17` or `balanced29` in place of `NAME`. The example writes local paths in its configuration files. Keep that directory private. For separate GPU and judge hosts, check task separation locally and omit `--tasks` from the GPU command.

## Rehearse an independent program during RPO

Use [independent replay](rpo-replay.md) to change the supervised examples while preserving the preference rows. The optional `--rpo-replay` file contains one SFT row per preference, with its own prompt and answer. The example includes an equal-count comparison and an offline CPU check.

## Compare repeated tasks with new tasks

The [coverage study](task-coverage.md) keeps the repair pool and the problem-only row budget fixed. It checks the effect of adding distinct tasks at SFT and then replacing redundant preference pairs at RPO.

## Reuse the 3B research settings

The optional `--profile coder-3b` applies to `train`, `generate`, `repair` and `run`. It uses the Qwen2.5-Coder-3B-Instruct task wording and prefills the opening Python fence. The trainer masks that prefix. The sampler stops each completion on a closing fence or end token and rejects unclosed truncations. With the BF16 CUDA base, use PEFT 0.18.1 for the adapter precision hook. CPU uses FP32, so token choices can differ.

The profile uses AdamW with betas (0.9, 0.95), rank 16, alpha 32 and one epoch of full batches. SFT normalizes cross-entropy across weighted answer tokens in the whole batch. The copy penalty applies only to repairs. Genuine first answers receive unit token weights and no copying penalty. SFT has 7% warmup with a minimum of two steps and cosine decay to 15% of peak. GRPO keeps the supplied order and rolls out repairs. DPO compares answer pairs with a frozen reference. The historical recipe uses first answers. The [3B recipe](../recipes/codeforge-coder-3b/README.md) gives stage commands, provenance checks and the differences from the original implementation.

### Cross-check the research implementation

The optional [CPU comparison](../examples/check_objectives.py) imports training functions from a trusted checkout of the original project. Use the training dependencies and run from this repository's root. No model weights, Docker or third-party training rows are needed.

```bash
git clone https://github.com/zhujianxunshan/CodeRepair-PostTraining.git runs/reference
git -C runs/reference checkout --detach 79b9125b8303e6d227aaa9b8bce4b823e4f9b890
python examples/check_objectives.py --reference runs/reference
```

The two implementations receive matching tiny networks and synthetic sequences over 12 seeds. The script compares SFT and DPO losses and gradients, then checks the parameters after both GRPO updates. It fixes the sampled responses and reward labels and uses a large SGD step to exercise clipping. The tolerance is 1e-5 relative and 1e-6 absolute in FP32. Real training uses AdamW, and full-scale results also depend on sampling, mixed precision and the judge.

## What each method optimizes

The following settings describe the default profile.

| Method | Training signal | Default learning rate |
| --- | --- | ---: |
| SFT | Answer tokens, including the Python code fence and EOS. On repairs, changed tokens receive 4× weight and the first divergence gets a copy penalty. | 1e-4 |
| DPO | Relative log likelihood of a passing first answer versus a wrong answer to the same question. | 4e-5 |
| GRPO | Binary execution reward for freshly sampled programs. All available training cases must pass. | 5e-6 |

**SFT.** Token weights are normalized per example, and examples are averaged per batch. The extra penalty is `-0.02 log(1-p)`, where `p` is the probability of copying the old token at the first difference. Use `--edit-weight 1 --copy-penalty 0` for ordinary answer-only cross-entropy.

**DPO.** The trainer precomputes one reference margin per pair before the first update. Each margin is the sum of chosen answer log probabilities minus the sum for the rejected answer. The loss is `softplus(-beta * (current_margin - reference_margin))`. The default `--beta` is 0.1. This keeps the reference fixed without loading a second full model.

**GRPO.** Each row provides one prompt. The trainer draws a group of completions, checks them with the judge, and standardizes binary rewards within the group. Missing EOS, malformed output or a failed test yields zero reward. The trainer skips equal-reward groups and takes two policy steps per batch with mixed groups. Both steps use the original token log probabilities and fixed advantages. Ratios are clipped to [0.8, 1.2], each completion has equal weight, and no KL penalty is applied. If every group has the same reward throughout its own samples, the command exits without saving an adapter.

### Preference losses and public failures

Keep `--method dpo` to select the pair trainer. Choose `--preference-loss dpo` (default), `--preference-loss rpo --rpo-alpha 0.2` or `--preference-loss simpo --beta 2 --simpo-gamma 1`. RPO adds a mean chosen-answer negative log likelihood term. SimPO compares mean token log probabilities with a margin, skipping the frozen reference. See the [equations and paper sources](baseline-notes.md). Matching data and update counts does not match runtime or tune every method equally.

For an experimental penalty on selected chosen tokens see [pair RPO with a token guard](preference-experiments.md#check-where-a-token-penalty-helps). Keep the no-penalty run as a control.

For [DPO-Positive](preference-experiments.md#protect-the-chosen-answer), use `--preference-loss dpop --beta 0.1 --dpop-lambda 5`. Only this loss accepts `dpop_lambda` in an experiment stage. The trainer caches the frozen chosen log probability and pair margin in a single reference pass. Each score is a sum over answer tokens. The penalty activates when the current chosen sum falls below its reference. Small numerical changes from precision or grouping can change which side of this threshold an answer falls on.

Use [public-error contexts](data.md#use-public-errors-in-preference-pairs) to train a preference on a repair prompt. The loss compares two completions of the same prompt. `training.json` records hashes of the ordered tokenized pairs with and without prompts. Compare these hashes and the training order before attributing a difference to the prompt.

`--rpo-anchor problem` keeps the DPO comparison on the repair prompt and evaluates the chosen-answer likelihood on the original problem alone. The default `pair` uses the same prompt for both terms. The [matched training walkthrough](preference-experiments.md) covers the data builder, three seeds, extra compute, and comparisons with actual failed retries.

### Group short rows without changing the optimizer batch

For SFT and pair training, try `--batch 16 --micro-batch-tokens 2560`. In a stage config use `micro_batch_tokens: 2560`. Each optimizer batch keeps its examples and gradient denominator. Within the batch, the trainer sorts by length, groups short rows, left-pads them and masks padding. Both branches of a preference pair count toward the budget. A row that exceeds the grouping budget runs alone and must still fit in memory. The separate `--max-length` limit always applies.

Grouped forwards require explicit position IDs. Start conservatively and watch memory. Grouping can change floating-point rounding and learned weights. Omit the option for serial reference runs. [A100 measurements](../recipes/codeforge-coder-3b/results/batching/README.md) include wall time, memory and observed drift.

## Operational limits

- Every data row must have `split=train`. Supplying `--tasks` checks the task ID, exact problem text and training split. GRPO requires this file. Additional cases on training tasks supply rewards. Keep evaluation tasks separate and check for near-duplicates before collecting data.
- `--device auto` selects CUDA if available and CPU otherwise. CUDA uses BF16 when supported. CPU uses FP32. The full model, one training example or DPO pair, and the generated group for a GRPO prompt must fit on one device. Reduce `--samples` or the rollout length for GRPO memory pressure. Container startup time can dominate small tasks.
- `--batch` counts training rows. Gradients accumulate one row at a time by default. The default profile keeps the last partial batch and uses a constant learning rate. The 3B profile requires full batches and schedules the SFT learning rate. The global gradient norm is clipped at 1.
- `--max-length` defaults to 4,096 tokens (3,650 for `coder-3b`) including prompt and answer, capped by the model context. Overlong examples fail validation. GRPO reserves the entire `--max-new-tokens` budget before sampling.
- Each epoch shuffles the data using `--seed` (default 17) except that 3B GRPO retains input order and 3B DPO defaults to seed 43. Training progress goes to stderr. Record data versions, model revisions, hardware, image digest and arguments alongside the adapter to compare runs. The standalone `train` command saves after the final epoch. Use [`checkpoint_every` in an experiment](experiments.md#resume-inside-a-training-stage) to recover SFT or preference training within an epoch.
