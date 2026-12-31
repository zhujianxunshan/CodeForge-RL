# Train local LoRA adapters

CodeForge trains one causal language model per process. Use a local Hugging Face chat model with a tokenizer chat template, EOS token, safetensors weights and `q_proj` / `v_proj` attention modules. The example uses [Qwen2.5-Coder-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct). Obtain the weights separately and check the model and data terms before sharing adapters.

## Check the installation on CPU

Run these commands from the repository root. Python 3.11 or 3.12 is recommended for the training dependencies.

```bash
python -m pip install -e '.[train]'
codeforge train --help
HF_HUB_OFFLINE=1 python -m unittest discover -s tests -p test_training.py -v
```

The tests create a tiny random Qwen2 model and tokenizer locally. They check adapter updates, reloading, generation and input validation. The GRPO update test supplies deterministic responses and judge verdicts so it needs no Docker daemon. See the [judge tests](judge.md) to check actual container execution separately.

## Train on your data

Use the [data builder](data.md) to prepare nonempty training files for the stages you plan to run. In the shell example, `runs/train` contains those files and `tasks.jsonl` contains the original task definitions. Choose a fresh output directory for each command.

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

GRPO samples new programs during training. Prepare the [Docker judge](judge.md) and a trusted local image first. The following command creates a separate branch from SFT so you can compare its performance to the DPO branch with the same evaluation settings.

```bash
codeforge train --method grpo --model "$MODEL" --adapter adapters/sft \
    --data "$DATA/grpo.jsonl" --tasks "$TASKS" --out adapters/grpo \
    --samples 6 --temperature 0.8 --max-new-tokens 768 --batch 1
```

To run SFT → GRPO → DPO, use `--adapter adapters/grpo` and a fresh `--out` in the DPO command. The selected starting weights determine the DPO reference.

## Reuse the 3B research settings

The optional `--profile coder-3b` applies to `train`, `generate`, `repair` and `run`. It uses the Qwen2.5-Coder-3B-Instruct task wording and prefills the opening Python fence. The trainer masks that prefix. The sampler stops each completion on a closing fence or end token and rejects unclosed truncations. With the BF16 CUDA base, use PEFT 0.18.1 for the adapter precision hook. CPU uses FP32, so token choices can differ.

The profile uses AdamW with betas (0.9, 0.95), rank 16, alpha 32 and one epoch of full batches. SFT normalizes cross-entropy across weighted answer tokens in the whole batch. The additional copy penalty stays per example. SFT has 7% warmup with a minimum of two steps and cosine decay to 15% of peak. GRPO keeps the supplied order and rolls out repairs. DPO compares first answers with a frozen reference. The [3B recipe](../recipes/codeforge-coder-3b/README.md) gives stage commands, provenance checks and the differences from the original implementation.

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

## Operational limits

- Every data row must have `split=train`. Supplying `--tasks` checks the task ID, exact problem text and training split. GRPO requires this file. Additional cases on training tasks supply rewards. Keep evaluation tasks separate and check for near-duplicates before collecting data.
- `--device auto` selects CUDA if available and CPU otherwise. CUDA uses BF16 when supported. CPU uses FP32. The full model, one training example or DPO pair, and the generated group for a GRPO prompt must fit on one device. Reduce `--samples` or the rollout length for GRPO memory pressure. Container startup time can dominate small tasks.
- `--batch` counts training rows. Gradients accumulate one row at a time. The default profile keeps the last partial batch and uses a constant learning rate. The 3B profile requires full batches and schedules the SFT learning rate. The global gradient norm is clipped at 1.
- `--max-length` defaults to 4,096 tokens (3,650 for `coder-3b`) including prompt and answer, capped by the model context. Overlong examples fail validation. GRPO reserves the entire `--max-new-tokens` budget before sampling.
- Each epoch shuffles the data using `--seed` (default 17) except that 3B GRPO retains input order and 3B DPO defaults to seed 43. Training progress goes to stderr. Record data versions, model revisions, hardware, image digest and arguments alongside the adapter to compare runs. The trainer saves only after the final epoch and has no mid-run optimizer recovery.
