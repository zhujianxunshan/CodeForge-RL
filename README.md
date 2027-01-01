# CodeForge-RL

**Train a Python code model on your own problems and measure what changes on the first attempt, after feedback and on identical mistakes.**

[中文指南](docs/zh-CN.md) · [Experiment results](recipes/codeforge-coder-3b/experiments.md) · [Workflows](docs/workflows.md) · [Training](docs/training.md) · [Evaluation](docs/evaluation.md) · [3B model](https://huggingface.co/shiyunliu/CodeForge-Coder-3B) · [Releases](https://github.com/zhujianxunshan/CodeForge-RL/releases)

We built CodeForge after a [code repair experiment](https://github.com/zhujianxunshan/CodeRepair-PostTraining) exposed a trade-off. After repair training the model fixed more broken programs, but first-answer accuracy fell on two external subsets. The framework lets you train on both independent solutions and repairs, then check each skill separately.

```text
Problems → generate programs → run tests → retry a public failure once
                                 │                    │
                                 └───── verdicts ─────┘
                                            │
                   ┌────────────────────────┴────────────────────┐
             Training splits                           Development and test
          solutions · repairs · pairs                 first · final · fixed repairs
                   │
             SFT · DPO / RPO / SimPO / DPOP · GRPO
```

Use a local Hugging Face causal model with a supported architecture. Fine-tune LoRA adapters with PyTorch and PEFT. You can start with a labeled table, or build examples from test results. The [compatibility checks](recipes/codeforge-coder-3b/results/generic/README.md) cover Pythia, SmolLM2 and Qwen2.5-Coder 3B and 7B.

For dense Qwen3.5 text weights, use the [separate training environment](docs/qwen35.md). If first answers regress, [compare ordinary SFT, dynamic fine-tuning and a KL constraint](docs/first-answer-kl.md) with the same training data.

## Open your first report

The core package needs Python 3.9+ on macOS or Linux. Try the offline example with no GPU, model download or Docker installation.

```bash
git clone https://github.com/zhujianxunshan/CodeForge-RL.git
cd CodeForge-RL
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
codeforge init demo
codeforge experiment --config demo/experiment.json
```

Open **`demo/runs/first/report/report.html`**. Two policies receive the same hand-written first attempts. One repeats a wrong answer and the other fixes it. All verdicts are recorded. You can also [inspect the generated training files](docs/workflows.md#inspect-the-demo-datasets).

## Train from a table of solutions

**Try a real optimizer step on CPU.** Install the training dependencies with `python -m pip install '.[train]'` and run `sh examples/check_prepared.sh`. This [offline check](examples/check_prepared.sh) builds a tiny local model, trains two adapters and scores the same pairs before and after DPO. It requires no Docker or downloaded weights.

For SFT → DPO, start with a file containing `id`, `split`, `question`, `chosen` and `rejected`. Each answer should be a Python program. Only training rows are accepted. Edit the generated field map to match your columns. The [two-row example](examples/import-data/preferences.json) lets you check the import before switching to your data.

```bash
python -m pip install '.[train]'
codeforge init fit --prepared
PAIRS=examples/import-data/preferences.json
for method in sft dpo; do
    codeforge import-training --method "$method" --input "$PAIRS" \
        --mapping fit/training-map.json --out "fit/private/$method.jsonl"
done
```

Put a compatible local model in `fit/models/base`. The [starter configuration](examples/experiments/generic.json) uses CUDA and a chat template. For a small CPU test set `device` to `cpu`. For a plain model set `profile` to `plain`.

```bash
codeforge experiment --config fit/experiment.json --until train --dry-run --check-tokens
codeforge experiment --config fit/experiment.json --until train
```

The first command checks task overlap across stages and actual token lengths. If the weights are on a different machine, replace `--check-tokens` with [`--tokenizer-only`](docs/training.md#check-token-lengths-before-loading-weights) to preview the same data locally. The second trains on the chosen solutions, then continues from that adapter on the preference pairs. Look in `fit/runs/fit/train-dpo/adapter/` for the final adapter and `training.json`. With unchanged inputs you can [resume interrupted runs](docs/experiments.md#resume-inside-a-training-stage). The two-row example verifies the file formats and training steps. Measure performance with a real training set and an independent evaluation.

[Map JSON, JSONL, CSV, Parquet or single-turn chats](docs/import-data.md) · [Train just one stage](docs/training.md#train-on-your-data) · [Check for SFT regressions](docs/first-answer-kl.md) · [Compare preference losses](docs/preference-experiments.md) · [Use several GPUs](docs/training.md#use-more-than-one-gpu-on-a-node)

## Work with your own problems

For problems with stdin/stdout tests, [import the catalog](docs/import-data.md), [check split overlap](docs/import-data.md#check-overlap-before-training) and prepare a [dedicated Docker judge](docs/judge.md). Generated programs are untrusted. Run the judge on an isolated machine or VM.

| Starting point | Workflow |
| --- | --- |
| A problem set and a local model | [Collect, judge, build data, train and compare stages](docs/experiments.md#start-from-a-task-catalog) |
| Existing programs and tests | [Verify solutions](docs/import-data.md#use-solutions-already-in-the-dataset) or [recheck labels](docs/verify-data.md) |
| Passing references and incorrect model attempts | [Build test-confirmed negatives with one-token edits](docs/mutations.md) |
| A GPU host and a private judge | [Batch inference on one or more GPUs](docs/batch-inference.md) or [online GRPO with remote rewards](docs/separate-judge.md) |
| A base and an adapter | [Compare two checkpoints](examples/experiments/adapter.json), or [switch adapters for retries](docs/collection.md#use-a-different-adapter-for-retries) |

When a public test fails, the model can try once more with its first program and public feedback. Hidden-only failures get no retry. The [dataset builder](docs/data.md) retains training examples, deduplicates syntax trees and excludes conflicting verdicts. Importing a labeled file alone cannot verify program correctness.

## Check whether the model improved

1. **First answer** measures independent solving. Track timeouts alongside pass rates.
2. **Final pass rate** counts attempts that pass either on the first answer or on the one allowed retry.
3. **Fixed repairs** reuse the baseline's exact failures and feedback. This isolates how well each model fixes the same programs.

```bash
codeforge evaluate --baseline runs/base.jsonl --input runs/tuned.jsonl \
    --strict --bootstrap 2000 --out runs/comparison
```

Use [strict comparisons](docs/evaluation.md) with matching tasks, budgets and judge settings. The tool reports newly solved and lost tasks. It measures paired repairs only when the first answers and feedback match. You can [limit regressions during development](docs/experiments.md#protect-repair-skill-while-improving-first-answers), [compare training seeds](docs/evaluation.md#compare-multiple-training-seeds) and [repeat timeout checks](docs/evaluation.md#estimate-how-much-a-rerun-could-change-the-result).

## Use a real 3B adapter

**Built with Qwen.** The [released 3B LoRA](https://huggingface.co/shiyunliu/CodeForge-Coder-3B) runs on Qwen2.5-Coder-3B-Instruct. It learned from execution-verified repairs, used GRPO for fresh attempts, then used 2,048 pairs of first answers for DPO. The base and adapter are restricted to non-commercial research and evaluation under the [Qwen Research License](https://huggingface.co/shiyunliu/CodeForge-Coder-3B/blob/main/LICENSE.txt).

[Run the adapter](recipes/codeforge-coder-3b/README.md) · [中文复现指南](recipes/codeforge-coder-3b/zh-CN.md) · [Study protocols](recipes/codeforge-coder-3b/protocols/README.md)

On a [historical replay of 109 Codeforces problems](recipes/codeforge-coder-3b/results/README.md), first passes rose from 45 to 79 in 981 attempts. First timeouts also rose from 36 to 109. On 854 identical public failures the base fixed none and the adapter fixed 12. This replay includes one greedy and eight sampled first answers per problem.

In a [development experiment](recipes/codeforge-coder-3b/results/conditioning/README.md) we kept the 2,048 preference pairs and changed the prompts to expose the rejected program and public error where available. On 447 fixed retries, copies fell from 33 to zero. Successful repairs went from 34 to 32. The [other controlled experiments](docs/workflows.md#measured-comparisons) track how the objective, prompt and verified labels affect both skills.

## What carried over to new problems?

On [416 Codeforces problems](recipes/codeforge-coder-3b/results/external/results.md), the bare 3B, released 3B and an additional bare 7B comparison finished at **14, 23 and 24 solves** with at most one repair. The released adapter had more first-answer timeouts than the other two.

In a separate three-seed comparison on those problems, a recipe trained on rejudged examples gained 17 final passes over RPO and lost 13. The change was +0.32 percentage points, with a 95% paired interval of −0.56 to +1.32. It fixed one fewer program on the identical errors. We kept the existing public adapter.

[Follow the experiments](recipes/codeforge-coder-3b/experiments.md) from the repair trade-off through data scaling, preference methods and transfer to 4B. Recompute the aggregate comparisons offline with Python 3.9 or newer.

```bash
python3 -BS recipes/codeforge-coder-3b/reproduce.py
```

## Verify the implementation

```bash
python -m unittest discover -s tests -v
# With the train extra
sh examples/check_prepared.sh
# Also requires a dedicated Docker judge with a local python:3.12-alpine image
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
