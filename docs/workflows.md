# Workflows for Python code models

[Home](../README.md) · [中文指南](zh-CN.md) · [Full experiment configuration](experiments.md) · [Command examples](../examples/)

Use the smallest workflow that matches your inputs. You can replay existing verdicts, train from labeled programs or start with test cases and collect examples. Work from the root of a source checkout for the commands below.

| Starting point | What to run |
| --- | --- |
| JSON, JSONL, CSV or Parquet problems | [Import the catalog](import-data.md) and [check cross-split overlap](import-data.md#check-overlap-before-training) |
| Problems with supplied Python solutions | [Judge training solutions alongside model attempts](import-data.md#use-solutions-already-in-the-dataset) |
| Labeled solutions or chosen/rejected columns | `codeforge init fit --prepared` creates an [SFT and DPO project](import-data.md#import-labeled-sft-or-preference-data) with a field map and optional token checks |
| Single-turn chat solutions or preference pairs | [Import message arrays](import-data.md#import-single-turn-chats) and check that both answers address the same problem |
| Successful repairs and independently sampled solutions | [Match correct programs for the same task](solution-sources.md) and train three SFT → RPO variants |
| Existing SFT, DPO or GRPO files | [Recheck training labels against executable tests](verify-data.md) |
| A GPU for generation and a private test catalog | [Generate on one or more GPUs](batch-inference.md) and retry only public failures |
| A GPU trainer and a separate private judge | [Exchange GRPO batches and binary rewards](separate-judge.md) without copying tests to the GPU |
| A local model and problems | [Collect attempts, train adapters and compare stages](experiments.md#start-from-a-task-catalog) |
| Prepared SFT and DPO files for your own model | [Generic configuration](../examples/experiments/generic.json) with [Pythia, SmolLM2 and Qwen checks](../recipes/codeforge-coder-3b/results/generic/README.md) |
| Prepared files using the original 3B profile | [Train SFT and DPO without sending tests to the GPU](../examples/experiments/prepared.json) with `--until train` |
| A local base and a downloaded adapter | [Evaluate both on your development set](../examples/experiments/adapter.json) |
| A solver and a different repair adapter | [Switch LoRAs on one base](collection.md#use-a-different-adapter-for-retries) or [compare both controls](../examples/experiments/two-stage.json) |
| A larger preference margin after training | [Check chosen and rejected likelihoods separately](evaluation.md#score-fixed-preference-pairs) before interpreting the gain |
| Better first answers with a risk of losing repair skill | [Limit regressions on fixed mistakes](experiments.md#protect-repair-skill-while-improving-first-answers) during development selection |
| Paired checkpoints trained with several seeds | [Compare gains and losses by task or contest](evaluation.md#compare-multiple-training-seeds) with `codeforge compare-seeds` |
| Two repair adapters and an existing solver | [Check if repair gains transfer](evaluation.md#does-a-better-repairer-help-a-different-solver) with `compare-seeds --retry-transfer` |
| Judged runs from another machine | [Replay offline](experiments.md#replay-existing-runs) with optional training curves |

The [experiment guide](experiments.md) covers JSON and YAML, dry runs, recovery, fixed failures and selecting a checkpoint without using test results.

For a controlled study, [compare verified training pairs](preference-experiments.md). Keep the chosen programs fixed while changing the prompt or substituting a real failed retry. Check [execution stability](evaluation.md#estimate-how-much-a-rerun-could-change-the-result) before interpreting small differences.

## Inspect the demo datasets

To see all five hand-written problems and their individual attempts, run the lower-level demo.

```bash
codeforge demo --out runs/demo
cat runs/demo/evaluation/report.md
```

The demo replays **10 hand-written attempts on 5 original problems** with verdicts recorded in Docker. It works without a GPU, model, Docker daemon or network connection after installation. These examples illustrate the file formats. They carry no model performance claim. See the [sample report](../examples/report.md) or [rejudge the examples](collection.md#verify-the-demo).

| Under `runs/demo/` | Contents |
| --- | --- |
| `tasks.jsonl`, `candidates.jsonl`, `trajectories.jsonl` | Problems, raw programs and scored attempts |
| `train/sft.jsonl` | 3 verified examples spanning independent solutions and repairs |
| `train/dpo.jsonl` | 2 passing / wrong first-answer pairs from the same problem, matched by length |
| `train/grpo.jsonl` | 2 failed programs with public feedback for fresh rollouts |
| `train/review.jsonl` | 1 problem without a usable solution |
| `train/audit.json` | How many first answers and repairs were selected, how many tasks contributed both and how many test fingerprints were missing |
| `evaluation/report.{html,md,json}` | Per-split results for browsers, code reviews and scripts |

Commands refuse to overwrite existing outputs. Choose a fresh path for each run.

To compare training data sources, [build first-answer, repair-only and mixed SFT files](data.md#compare-first-answer-repair-only-and-mixed-sft) from the same scored attempts. Changing `--sft-source` leaves DPO pairs and GRPO states unchanged. To isolate the prompt, [hold the target programs fixed](training.md#hold-the-target-programs-fixed) and change only `--sft-context`.

## Work with your own problems

Use one JSON object per line. Each task has a stable ID, a split (`train`, `dev` or `test`), a problem statement and stdin/stdout examples. Keep the hidden cases outside the problem statement.

```json
{"id":"double","split":"train","problem":"Read an integer n and print twice its value.","public":[{"input":"2\n","output":"4\n"}],"hidden":[{"input":"-7\n","output":"-14\n"}]}
```

Already have a local CodeContests export? [Import it](collection.md#import-a-local-codecontests-export) with `codeforge import-codecontests --train train.jsonl --dev valid.jsonl --out tasks.jsonl`. The importer reads test cases and descriptions and leaves out contestant submissions.

You can supply your own programs, or use a local Hugging Face chat model. For the latter, install the training extra and prepare a [dedicated Docker judge](judge.md). The example below assumes a local model, enough memory for one device and a pre-pulled Python image. Increase the sample count when you need more successes or failures per problem.

```bash
python -m pip install -e '.[train]'
MODEL=models/Qwen2.5-Coder-3B-Instruct
codeforge validate --tasks tasks.jsonl
codeforge run --tasks tasks.jsonl --split train --model "$MODEL" \
    --samples 4 --out runs/collection.jsonl
codeforge build-data --input runs/collection.jsonl --out runs/train
codeforge train --method sft --model "$MODEL" --tasks tasks.jsonl \
    --data runs/train/sft.jsonl --out adapters/sft
```

A public failure can trigger **one** retry. A hidden-only failure gets no retry and no feedback. The builder drops evaluation tasks, deduplicates Python syntax trees and excludes inconsistent pass/fail labels. Some pools may be empty. Inspect `counts.json` before [training SFT, DPO or GRPO](training.md).

## Measured comparisons

[Read the experiment results](../recipes/codeforge-coder-3b/experiments.md) for independent evaluation, development comparisons and a short command to reproduce the tables offline. Each linked study includes its own sample counts and limitations.

| Question | Measured result |
| --- | --- |
| Can we teach independent solving just by hiding the incorrect code? | On 176 development tasks, converting half of the repair examples to problem-only prompts [reduced first-pass accuracy by 2.46 points](../recipes/codeforge-coder-3b/results/contexts/README.md). |
| Does a better repairer always raise the final score? | A [second DPO model](../recipes/codeforge-coder-3b/results/extension/README.md) fixed 23 of 854 frozen mistakes. Both DPO models passed 90 of their own 981 trajectories. |
| Did switching preference losses help? | On 176 dev problems across three seeds, [RPO solved two more cases than DPO](../recipes/codeforge-coder-3b/results/preferences/README.md) in 528 attempts. The 95% paired interval includes zero. |
| Did teaching the model to avoid copies fix more bugs? | [Showing the failed program during training](../recipes/codeforge-coder-3b/results/conditioning/README.md) cut exact copies from 33 to zero on the same 447 retries. Successful repairs went from 34 to 32. |
| What happened after rechecking old training labels? | Of 2,048 historical pairs, 26 negatives passed and 15 positives failed the recovered tests. [Rebuild and compare three RPO variants](../recipes/codeforge-coder-3b/results/anchor/README.md) with verified pairs. |
| What if the negative is a real failed edit? | With the same positives and prompts, [rejecting an actual failed edit](../recipes/codeforge-coder-3b/results/expansion/README.md) yielded 95 final passes, versus 101 when rejecting a copy. The paired interval includes zero. |
| Can I change the loss or group short sequences? | [DPO, RPO and SimPO](baseline-notes.md) share a pair trainer. [Short A100 benchmarks](../recipes/codeforge-coder-3b/results/batching/README.md) compare serial and grouped fits. |
