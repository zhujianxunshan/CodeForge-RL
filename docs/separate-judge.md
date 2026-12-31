# Train GRPO with the tests on another machine

[Training guide](training.md) · [Judge isolation](judge.md) · [中文指南](zh-CN.md)

Online GRPO needs a reward before each policy update. The GPU machine may have no Docker daemon, and you may want to keep hidden training cases on a private judge. The standalone `train` command supports a synchronous exchange of JSON files. The trainer samples the programs. A separate judge tests them in Docker and sends one bit per sample back to the trainer.

This option requires two trusted endpoints with the same CodeForge version. You supply the private file transport. CodeForge starts no network listener and needs no SSH or Docker access on the trainer. Anyone able to modify replies can change training. File digests detect mismatched batches and accidental changes. Restrict access to both endpoints and the transport. Only run generated code in a [disposable judge environment](judge.md), without host mounts available to submissions.

## 1. Prepare the training states on the judge

Start with [a task catalog](import-data.md) and a local copy of this repository. Use the core installation on the judge. The [prompt exporter](../examples/grpo_prompts.py) accepts an entire private catalog and emits only training rows.

```bash
python examples/grpo_prompts.py --tasks private/tasks.jsonl \
    --prompts first --out private/grpo.jsonl
```

For a mix of first attempts and repairs use `--prompts both --attempts private/judged.jsonl` with trusted [scored attempts](collection.md). This adds at most one repair per task using the earliest public wrong answer or runtime error with feedback. For repairs alone, choose `--prompts repair`. The `coder-3b` profile accepts only repair prompts and requires complete batches. The default profile supports all three choices.

Review `private/grpo.jsonl` before transfer. The exporter copies the task ID, statement, split, prompt kind and case digest plus the failed code and public feedback for repairs. It excludes test arrays and submitted solutions as targets. Any examples already in the problem statement or feedback remain visible. Keep the full task catalog on the judge.

## 2. Start one training job

Transfer `grpo.jsonl` to a private directory on the training host with the training dependencies and a compatible local chat model. Each job needs an unused output path and an unused reward directory. The trainer retains generated token IDs in memory until that batch is scored.

```bash
codeforge train --method grpo --model models/base --device cuda \
    --data private/grpo.jsonl --out runs/grpo/adapter \
    --batch 2 --samples 4 --max-new-tokens 512 --temperature 0.8 \
    --reward-dir private/exchange --reward-wait 1800 \
    --image python:3.12-alpine --timeout 3
```

Use `--adapter path/to/sft` to start from a compatible local LoRA. Choose the image and timeout on both endpoints. Prefer the exact local image ID when available. Keep the reply directory outside all model and adapter directories. For a one-host job with a local isolated judge, omit both reward flags and provide `--tasks private/tasks.jsonl`.

## 3. Transfer and judge each batch

The trainer writes `000001.request.json`, then waits for `000001.reply.json`. Only transfer completed files. On the receiving side, write a temporary file and rename it atomically in the destination directory. Use a private location with no concurrent writers. Transport only outgoing requests to the judge and outgoing replies to the trainer.

For a single request, on the judge run

```bash
codeforge judge-rewards --tasks private/tasks.jsonl \
    --request inbox/000001.request.json --out inbox/000001.reply.json \
    --image python:3.12-alpine --timeout 3 --workers 1
```

For multiple batches, use the [bounded judge loop](../examples/judge_queue.py) on the judge in place of the command above. Create a private inbox for this run. For six rows and a batch of two in one epoch, expect three batches. In general, multiply the number of epochs by the rounded-up batch count per epoch.

```bash
mkdir -m 700 inbox
python examples/judge_queue.py --tasks private/tasks.jsonl \
    --directory inbox --batches 3 --wait 1800 --workers 1 \
    --image python:3.12-alpine --timeout 3
```

The directory loop handles scoring only. Transfer each reply before waiting for the next request. If the loop is interrupted, reuse completed replies and score the next missing file with the single-request command. The trainer stops on timeout, a malformed reply or a changed judge image or worker count. A stopped GRPO trainer requires a fresh run. The SFT and DPO [optimizer recovery option](experiments.md#resume-inside-a-training-stage) does not cover online sampling.

## 4. Interpret the update

- A request carries a random run identifier, batch number, sample count, task IDs, task fingerprints, generated programs in order, timeout and image setting. The judge requires a matching training ID, statement fingerprint and test fingerprint. It uses the operator's local image and timeout. It rejects evaluation IDs.
- A reply contains the request digest, package version, pinned image ID, worker count and ordered binary rewards. There is no program text, case data or failure message in it. A reward of one requires passing all available tests. An empty or truncated completion earns zero.
- The trainer keeps the same group order and generated tokens. Groups with constant rewards produce no policy gradient. Each batch with at least one varying group gets two clipped updates. If every group is constant the command reports that it did no updates and exports no adapter.
- See `training.json` for batches, rollout counts, passes, mixed groups, updates, judge configuration and the digest of the exchange. Protect both sides' JSON files. Reward counts depend on the sampled training prompts. Use a separate [fixed-budget evaluation](evaluation.md) to assess model quality.

See the [3B and 7B integration results](../recipes/codeforge-coder-3b/results/generic/README.md#does-online-grpo-work-with-an-isolated-judge) for the measured rollout and update counts.
