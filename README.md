# CodeForge-RL

**Post-train Python code models with execution feedback. Track what changes on the first attempt, after a retry, and on the same set of mistakes.**

[中文指南](docs/zh-CN.md) · [Run an experiment](docs/experiments.md) · [Collect attempts](docs/collection.md) · [Build datasets](docs/data.md) · [Train](docs/training.md) · [Read a report](docs/evaluation.md) · [Docker judge](docs/judge.md)

A repair model gets a broken program and a test failure. A solver gets just the problem. In the [original Qwen2.5-Coder experiments](https://github.com/zhujianxunshan/CodeRepair-PostTraining), repair training helped the former while first answers slipped on two external subsets. CodeForge makes it possible to collect both kinds of examples and check that trade-off when training your own adapters.

```text
Problems ──► first answers ──► Docker tests ──► one repair on a public failure
                                  │                         │
                                  └───── judged attempts ◄──┘
                                              │
                         ┌────────────────────┴────────────────────┐
                       train                                   dev / test
                SFT · DPO · GRPO                     first · final · fixed repairs
```

For local data, use the [JSON, JSONL, CSV and Parquet importer](docs/import-data.md). Choose a chat or plain base model and train LoRA adapters with SFT, DPO, RPO, SimPO or GRPO. SFT and preference training also support [multiple GPUs on one node](docs/training.md#use-more-than-one-gpu-on-a-node). On a shared machine, [save optimizer state at regular intervals](docs/experiments.md#resume-inside-a-training-stage) and resume interrupted training. The framework targets Python programs with standard input and output.

Before reserving a GPU, [check how many tasks and targets each stage adds](docs/experiments.md#check-what-supervision-each-stage-adds) and [check token lengths and update counts](docs/training.md#check-token-lengths-before-loading-weights) with your own data, model config and tokenizer.

## Open your first report

The core package runs on Python 3.9+ with no runtime dependencies. On macOS or Linux, install it from source or use a matching wheel from [Releases](https://github.com/zhujianxunshan/CodeForge-RL/releases). The commands below follow this branch.

```bash
git clone https://github.com/zhujianxunshan/CodeForge-RL.git
cd CodeForge-RL
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
codeforge init demo
codeforge experiment --config demo/experiment.json
```

Open **`demo/runs/first/report/report.html`** in a browser. The offline example compares a repeated mistake with a recorded correction on the same failed submission. It uses hand-written programs and requires no GPU, Docker, model download or network connection after installation.

| Starting point | What to run |
| --- | --- |
| JSON, JSONL, CSV or Parquet problems | [Import the catalog](docs/import-data.md) and [check cross-split overlap](docs/import-data.md#check-overlap-before-training) |
| Problems with supplied Python solutions | [Judge training solutions alongside model attempts](docs/import-data.md#use-solutions-already-in-the-dataset) |
| Labeled solutions or chosen/rejected columns | `codeforge init fit --prepared` creates an [SFT and DPO project](docs/import-data.md#import-labeled-sft-or-preference-data) with a field map and optional token checks |
| Single-turn chat solutions or preference pairs | [Import message arrays](docs/import-data.md#import-single-turn-chats) and check that both answers address the same problem |
| Successful repairs and independently sampled solutions | [Match correct programs for the same task](docs/solution-sources.md) and train three SFT → RPO variants |
| Existing SFT, DPO or GRPO files | [Recheck training labels against executable tests](docs/verify-data.md) |
| A GPU for generation and a private test catalog | [Generate on one or more GPUs](docs/batch-inference.md) and retry only public failures |
| A GPU trainer and a separate private judge | [Exchange GRPO batches and binary rewards](docs/separate-judge.md) without copying tests to the GPU |
| A local model and problems | [Collect attempts, train adapters and compare stages](docs/experiments.md#start-from-a-task-catalog) |
| Prepared SFT and DPO files for your own model | [Generic configuration](examples/experiments/generic.json) with [Pythia, SmolLM2 and Qwen checks](recipes/codeforge-coder-3b/results/generic/README.md) |
| Prepared files using the original 3B profile | [Train SFT and DPO without sending tests to the GPU](examples/experiments/prepared.json) with `--until train` |
| A local base and a downloaded adapter | [Evaluate both on your development set](examples/experiments/adapter.json) |
| A solver and a different repair adapter | [Switch LoRAs on one base](docs/collection.md#use-a-different-adapter-for-retries) or [compare both controls](examples/experiments/two-stage.json) |
| A larger preference margin after training | [Check chosen and rejected likelihoods separately](docs/evaluation.md#score-fixed-preference-pairs) before interpreting the gain |
| Better first answers with a risk of losing repair skill | [Limit regressions on fixed mistakes](docs/experiments.md#protect-repair-skill-while-improving-first-answers) during development selection |
| Paired checkpoints trained with several seeds | [Compare gains and losses by task or contest](docs/evaluation.md#compare-multiple-training-seeds) with `codeforge compare-seeds` |
| Two repair adapters and an existing solver | [Check if repair gains transfer](docs/evaluation.md#does-a-better-repairer-help-a-different-solver) with `compare-seeds --retry-transfer` |
| Judged runs from another machine | [Replay offline](docs/experiments.md#replay-existing-runs) with optional training curves |

The [experiment guide](docs/experiments.md) covers JSON and YAML, dry runs, recovery, fixed failures and selecting a checkpoint without using test results.

For a controlled study, [compare verified training pairs](docs/preference-experiments.md). Keep the chosen programs fixed while changing the prompt or substituting a real failed retry. Check [execution stability](docs/evaluation.md#estimate-how-much-a-rerun-could-change-the-result) before interpreting small differences.

## Use a real 3B adapter

[CodeForge-Coder-3B on Hugging Face](https://huggingface.co/shiyunliu/CodeForge-Coder-3B) · [Training and evaluation recipe](recipes/codeforge-coder-3b/README.md) · [中文复现指南](recipes/codeforge-coder-3b/zh-CN.md)

**Built with Qwen.** Load the 14 MB PEFT adapter once on Qwen2.5-Coder-3B-Instruct. The original experiment trained it on execution-verified repairs, sampled new corrections with GRPO, then used 2,048 pairs of first answers for DPO. The recipe shows how to run the released checkpoint, prepare your own data and compare two models on identical failures. The adapter and base are for non-commercial research and evaluation under the [Qwen Research License](https://huggingface.co/shiyunliu/CodeForge-Coder-3B/blob/main/LICENSE.txt).

### What changed on 109 Codeforces problems?

On a replay of 85 contests, the adapter passed **79/981 first attempts**, up from 45/981. After one allowed repair, it passed **90/981**. It also timed out more often, from 36 to 109 first attempts. Both models saw the same 854 failures in a separate repair test. The base fixed none and the adapter fixed 12. See the [paired report and limitations](recipes/codeforge-coder-3b/results/README.md).

Recalculate the table and 95% intervals from anonymous contest counts with only Python 3.9+ in a source checkout.

```bash
R=recipes/codeforge-coder-3b
python3 "$R/summarize.py" "$R/results/contest-counts.json"
```

### When the best solver and repairer differ

In a separate [176-problem development study](recipes/codeforge-coder-3b/results/dev/README.md), GRPO solved 24 problems and fixed one more. The released DPO adapter fixed 11 of the same 146 failures, taking the two-stage system to 35/176. The study also follows a fresh SFT → DPO training run, three retry prompts and a check of all first-answer timeouts. Recalculate the paired comparison with `python3 "$R/matrix.py" --counts "$R/results/dev/dev-matrix.json" --compare grpo/dpo grpo/grpo`.

### Which change mattered?

| Question | Measured result |
| --- | --- |
| Can we teach independent solving just by hiding the incorrect code? | On 176 development tasks, converting half of the repair examples to problem-only prompts [reduced first-pass accuracy by 2.46 points](recipes/codeforge-coder-3b/results/contexts/README.md). |
| Does a better repairer always raise the final score? | A [second DPO model](recipes/codeforge-coder-3b/results/extension/README.md) fixed 23 of 854 frozen mistakes. Both DPO models passed 90 of their own 981 trajectories. |
| Did switching preference losses help? | On 176 dev problems across three seeds, [RPO solved two more cases than DPO](recipes/codeforge-coder-3b/results/preferences/README.md) in 528 attempts. The 95% paired interval includes zero. |
| Did teaching the model to avoid copies fix more bugs? | [Showing the failed program during training](recipes/codeforge-coder-3b/results/conditioning/README.md) cut exact copies from 33 to zero on the same 447 retries. Successful repairs went from 34 to 32. |
| What happened after rechecking old training labels? | Of 2,048 historical pairs, 26 negatives passed and 15 positives failed the recovered tests. [Rebuild and compare three RPO variants](recipes/codeforge-coder-3b/results/anchor/README.md) with verified pairs. |
| Can I change the loss or group short sequences? | [DPO, RPO and SimPO](docs/baseline-notes.md) share a pair trainer. [Short A100 benchmarks](recipes/codeforge-coder-3b/results/batching/README.md) compare serial and grouped fits. |

## Inspect the demo datasets

To see all five hand-written problems and their individual attempts, run the lower-level demo.

```bash
codeforge demo --out runs/demo
cat runs/demo/evaluation/report.md
```

The demo replays **10 hand-written attempts on 5 original problems** with verdicts recorded in Docker. It works without a GPU, model, Docker daemon or network connection after installation. These examples illustrate the file formats. They carry no model performance claim. See the [sample report](examples/report.md) or [rejudge the examples](docs/collection.md#verify-the-demo).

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

To compare training data sources, [build first-answer, repair-only and mixed SFT files](docs/data.md#compare-first-answer-repair-only-and-mixed-sft) from the same scored attempts. Changing `--sft-source` leaves DPO pairs and GRPO states unchanged. To isolate the prompt, [hold the target programs fixed](docs/training.md#hold-the-target-programs-fixed) and change only `--sft-context`.

## Work with your own problems

Use one JSON object per line. Each task has a stable ID, a split (`train`, `dev` or `test`), a problem statement and stdin/stdout examples. Keep the hidden cases outside the problem statement.

```json
{"id":"double","split":"train","problem":"Read an integer n and print twice its value.","public":[{"input":"2\n","output":"4\n"}],"hidden":[{"input":"-7\n","output":"-14\n"}]}
```

Already have a local CodeContests export? [Import it](docs/collection.md#import-a-local-codecontests-export) with `codeforge import-codecontests --train train.jsonl --dev valid.jsonl --out tasks.jsonl`. The importer reads test cases and descriptions and leaves out contestant submissions.

You can supply your own programs, or use a local Hugging Face chat model. For the latter, install the training extra and prepare a [dedicated Docker judge](docs/judge.md). The example below assumes a local model, enough memory for one device and a pre-pulled Python image. Increase the sample count when you need more successes or failures per problem.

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

A public failure can trigger **one** retry. A hidden-only failure gets no retry and no feedback. The builder drops evaluation tasks, deduplicates Python syntax trees and excludes inconsistent pass/fail labels. Some pools may be empty. Inspect `counts.json` before [training SFT, DPO or GRPO](docs/training.md).

## Check whether the model improved

Keep the task set and decoding budget fixed. To study independent solving, run both models from scratch. To isolate repair, reuse the same first programs and public feedback. Try `--strategy rewrite` to withhold the failed program or `--strategy resample` to give the model just the original problem. The [evaluation guide](docs/evaluation.md) shows how to freeze the first verdicts.

```bash
codeforge evaluate --baseline runs/base.jsonl --input runs/tuned.jsonl \
    --strict --bootstrap 2000 --out runs/comparison
```

The report flags first-answer regressions, lists tasks gained and lost, and shows a paired repair change only when first answers, verdicts, feedback and retry masks agree. Optional 95% bootstrap intervals resample whole tasks so that repeated trials stay together.

With multiple sampled answers per task, add [`--pass-at 1 2 4`](docs/evaluation.md#sampled-first-answers) to see how often at least one of k first attempts succeeds. The report excludes greedy trials and repairs. Use [`codeforge recheck`](docs/evaluation.md#review-first-answer-timeouts) to rerun distinct passing and timed-out programs one at a time while preserving the original verdicts.

## Verify the implementation

```bash
python -m unittest discover -s tests -v
# Optional, with Docker, a local python:3.12-alpine image and the train extra
CODEFORGE_DOCKER_TESTS=1 python -m unittest discover -s tests -v
sh examples/check_cpu.sh
sh examples/check_experiment.sh
```

The [CPU check](examples/check_cpu.sh) builds a tiny Qwen2 model from scratch, teaches it two programs for a toy problem, runs live generation and Docker judging, then verifies SFT → DPO → GRPO adapter updates and a fixed-input comparison. It downloads no model weights. It tests integration using a memorized training task.

The [experiment check](examples/check_experiment.sh) also exercises staged recovery, adapter export, reloading, and switching adapters on the same base.

## Scope and safety

- Compatible local causal language models in safetensors format. SFT and preference training support one or more devices on one node. Online GRPO and generation use one device per process.
- Python 3 programs using the standard library, stdin and stdout. The judge compares whitespace-separated output tokens. Interactive problems and special checkers need a different judge.
- Use a disposable judge host or VM for generated programs. Docker shares a kernel with its host. CodeForge never falls back to running submitted programs directly on the host. Read the [isolation limits](docs/judge.md#operating-boundaries).
- The repository contains code and original teaching fixtures. Obtain models, external datasets and submission rights separately. The historical experiments and their measurements live in [CodeRepair-PostTraining](https://github.com/zhujianxunshan/CodeRepair-PostTraining).

[MIT license](LICENSE)
