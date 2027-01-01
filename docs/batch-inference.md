# Collect first answers and retries on a separate GPU

[中文](zh-CN.md#在另一台机器上批量生成程序) · [Training](training.md) · [Judging](judge.md) · [Online GRPO](separate-judge.md)

Use this workflow when the model and the test cases live on different machines. Start from your [private catalog](import-data.md). The judge needs Docker and the core package. The inference host needs a local Hugging Face causal LM and the `train` extra. Install the same CodeForge version on both. Use private transport between trusted endpoints and a fresh working directory for each run.

| Transfer | Send | Keep on the judge |
| --- | --- | --- |
| Judge → model | `questions.jsonl` | Task catalog and all test cases |
| Model → judge | `first.jsonl` and `first.jsonl.meta.json` | |
| Judge → model | `failures.jsonl` | Full first verdicts, hidden failures and answers |
| Model → judge | `retry.jsonl` and `retry.jsonl.meta.json` | |

The request files contain task IDs, split, problem text and case digests. Retry requests add trial number, failed source and public feedback. Review statements and feedback before sharing them. A problem statement may contain examples or other private text. A case digest checks consistency. It does not hide a predictable input.

For function definitions and `check(candidate)` tests, start with [the Python function importer](python-functions.md). The same batch commands will prompt for the complete function and skip retries.

## 1. Prepare one split on the judge

```bash
codeforge prepare-requests --tasks private/tasks.jsonl --split train \
  --out questions.jsonl
```

## 2. Generate programs on the model host

```bash
codeforge predict --model models/base --input questions.jsonl \
  --samples 3 --greedy-first --temperature 0.75 --seed 17 \
  --batch-size 8 --max-input-tokens 8192 --max-new-tokens 768 \
  --out first.jsonl
```

The example collects a greedy first program and two samples per training problem. For a one-attempt evaluation, omit `--samples`, `--greedy-first` and `--temperature`. To sample every trial, use a positive temperature without `--greedy-first`. Sampled [pass@k](evaluation.md) excludes the greedy trial.

The default profile uses a chat template. Use `--profile plain` for a base model without chat roles or `--profile coder-3b` for the original Qwen recipe. If a chat model frequently adds commentary, [`--profile fenced`](training.md#choose-a-model-profile) starts the code block for it. An optional `--adapter DIR` loads one local LoRA. The command defaults to CUDA. Use `--device cpu` for a small model.

### Diagnose missing programs

Add `--diagnostics` to `codeforge predict` for aggregate counters in the command's JSON output. Keep this flag unchanged on resume. The prediction JSONL and protocol contain the same fields with or without it. The counters include batches restored from the journal. They exclude prompts and post-stop padding. Each stop token counts toward the generated length.

| Field under `diagnostics` | Interpretation |
| --- | --- |
| `output_tokens` | New tokens across all requests, including invalid responses |
| `invalid_tokens` | New tokens from responses that yielded no program |
| `stops` | Number of completions per stop reason |
| `invalid_by_stop` | Number yielding no extracted program, grouped by the same stop reason |

`limit` means the generation used its entire budget without a stop marker. `eos` and `fence` mean an end token or a code fence ended generation, even on the last allowed token. `other` is a shorter output without a recognized stop. Counts omit absent categories. A stop reason alone cannot tell you whether the program was correct. For example, `qwen35-direct` may generate EOS before closing its Python fence. That response yields no program. A complete fence may also contain malformed Python that goes on to fail in the judge.

If `invalid_by_stop.limit` is high, check output length on development problems before increasing the budget. Keep matched budgets for every model in a comparison. A new budget is a separate experiment. Missing output stays in the original denominator.

### Use multiple GPUs on one host

Run one launcher on the devices assigned to your job. For four visible GPUs, add `--devices 4`. Each process loads its own copy of the base and optional adapter. The full model and one batch must fit on each GPU. Allow host memory for the concurrent loads.

```bash
codeforge predict --model models/base --input questions.jsonl \
  --devices 4 --batch-size 8 --max-input-tokens 8192 \
  --max-new-tokens 768 --seed 17 --out parallel.jsonl
```

The parent determines the batches before assigning work. Each whole batch stays on one GPU. The assignment balances a token estimate that includes the decode budget. The parent checks the completed batches and restores input order. The same flag works on retry requests. Use `--device cpu --devices 2` to check two local processes with a small model.

Batch limits apply per replica. Keeping them fixed preserves grouping and per-batch seeds, even when the number of devices changes. Generated text can still differ across hardware or runtime versions. Use the same device count when resuming a run or comparing checkpoints. After a failure, keep the private `.partial` directory and add `--resume` to the same command. Completed batches are checked before reuse. The CLI reports `reused_batches` and the number of replicas assigned unfinished batches as `active_replicas`.

**When are more replicas worthwhile?** In a [3B pilot with 24 first answers and 24 fixed retries](../recipes/codeforge-coder-3b/results/generic/prediction.md#what-changes-when-complete-batches-run-on-different-gpus), moving from one A100 to four cut the command time from 157 to 122 seconds for first answers and from 175 to 127 seconds for retries. It took about three times as many GPU-seconds. All generated programs matched with the same batch grouping. For small, independent jobs, compare running several one-GPU commands concurrently with assigning every device to one short queue. Use the same batch sizes and measure the whole invocation on your host.

## 3. Score the first programs and prepare retries on the judge

```bash
codeforge judge --tasks private/tasks.jsonl --input first.jsonl \
  --workers 2 --out judged.jsonl
codeforge prepare-requests --tasks private/tasks.jsonl \
  --first-verdicts judged.jsonl --out failures.jsonl
```

Keep `judged.jsonl` with its metadata. Only programs that failed a public test receive a retry. Empty completions, successful first answers and hidden-only failures are excluded. If there are no observable failures, use `judged.jsonl` as your final file and skip the next two commands.

## 4. Retry once on the model host

```bash
codeforge predict --model models/base --input failures.jsonl \
  --batch-size 8 --max-input-tokens 8192 --max-new-tokens 768 \
  --out retry.jsonl
```

Each retry keeps the original task and trial. You can change the adapter for this command. Report the result as a two-stage policy. Use the same model, adapter and profile for both commands to evaluate one policy.

## 5. Join on the judge

```bash
codeforge judge --tasks private/tasks.jsonl --input retry.jsonl \
  --first-verdicts judged.jsonl --workers 2 --out complete.jsonl
codeforge build-data --input complete.jsonl --out train
```

The join checks task identities, case fingerprints and the retry mask. The prediction sidecar binds retries to the exact failed programs and public feedback. The judge scores only the new programs and retains every original trial. For a dev or test split, [evaluate](evaluation.md) the joined file instead of building training data.

## Batching and recovery

In a [24-task training check](../recipes/codeforge-coder-3b/results/generic/prediction.md), batching cut 3B first-answer decode time from 165 to 38 seconds. Eleven parsed responses changed. Repeat a small run with identical settings before using a faster configuration in a comparison.

- The planner groups prompts by trial and length, then writes results in the original task order. Each batch is limited by both the number of rows and the longest input length multiplied by the number of rows. A single oversized prompt fails before generation. Leave memory for the new tokens as well.
- Each batch gets its own deterministic seed from the phase, trial, requested seed and ordered task IDs. Different grouping can change generated programs even at zero temperature. Keep batch limits and software fixed when comparing policies.
- After interruption, repeat the same command with `--resume`. A private `.partial` directory holds checksummed batches. The command checks the request data, model files, options and planned groups before reuse. If the model or batch size changes, start a fresh output.
- The prediction sidecar records decoding settings, model and adapter digests, library versions and sampling schedule. Keep it next to the programs. The [generic judge](collection.md#use-your-own-generation-backend) also accepts third-party files without metadata, which cannot establish the same provenance.
