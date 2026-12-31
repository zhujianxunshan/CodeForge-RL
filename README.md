# CodeForge-RL

**Post-train Python code models with execution feedback. Track what changes on the first attempt, after a retry, and on the same set of mistakes.**

[中文指南](docs/zh-CN.md) · [Collect attempts](docs/collection.md) · [Build datasets](docs/data.md) · [Train](docs/training.md) · [Read a report](docs/evaluation.md) · [Docker judge](docs/judge.md)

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

## Try it offline

The core package needs Python 3.9+ and has no runtime dependencies. For an offline install, download the wheel from [Releases](https://github.com/zhujianxunshan/CodeForge-RL/releases) and run `python -m pip install --no-index codeforge_rl-0.2.0-py3-none-any.whl` in its directory. To install from source, use Git and Python as follows.

```bash
git clone https://github.com/zhujianxunshan/CodeForge-RL.git
cd CodeForge-RL
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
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
| `evaluation/report.{md,json}` | Per-split results for humans and scripts |

Commands refuse to overwrite existing outputs. Choose a fresh path for each run.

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

Keep the task set and decoding budget fixed. To study independent solving, run both models from scratch. To isolate repair, reuse the exact same first programs and public feedback with `repair --replace-repairs`. A third comparison asks whether feedback helps more than an extra sample. Use `--strategy resample` to give the second attempt just the problem. See the [evaluation guide](docs/evaluation.md).

```bash
codeforge evaluate --baseline runs/base.jsonl --input runs/tuned.jsonl \
    --bootstrap 2000 --out runs/comparison
```

The report flags first-answer regressions, lists tasks gained and lost, and shows a paired repair change only when first answers, verdicts, feedback and retry masks agree. Optional 95% bootstrap intervals resample whole tasks so that repeated trials stay together.

## Verify the implementation

```bash
python -m unittest discover -s tests -v
# Optional, with Docker, a local python:3.12-alpine image and the train extra
CODEFORGE_DOCKER_TESTS=1 python -m unittest discover -s tests -v
sh examples/check_cpu.sh
```

The [CPU check](examples/check_cpu.sh) builds a tiny Qwen2 model from scratch, teaches it two programs for a toy problem, runs live generation and Docker judging, then verifies SFT → DPO → GRPO adapter updates and a fixed-input comparison. It downloads no model weights. It tests integration using a memorized training task.

## Scope and safety

- Single-device LoRA training for compatible local causal language models. The CLI accepts local safetensors weights. No hosted model service or distributed trainer is required.
- Python 3 programs using the standard library, stdin and stdout. The judge compares whitespace-separated output tokens. Interactive problems and special checkers need a different judge.
- Use a disposable judge host or VM for generated programs. Docker shares a kernel with its host. CodeForge never falls back to running submitted programs directly on the host. Read the [isolation limits](docs/judge.md#operating-boundaries).
- The repository contains code and original teaching fixtures. Obtain models, external datasets and submission rights separately. The historical experiments and their measurements live in [CodeRepair-PostTraining](https://github.com/zhujianxunshan/CodeRepair-PostTraining).

[MIT license](LICENSE)
