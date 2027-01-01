# Should I collect more problems or repeat verified solutions?

A repair set built from successful model attempts can overrepresent easy questions. One way to test whether this matters is to keep the existing repairs and add the same number of problem-only training examples to two runs. Spend one budget on repeats and the other on new tasks.

| Run | Extra SFT solutions | RPO pairs | SFT parent |
| --- | --- | --- | --- |
| `narrow` | Repeat solutions on previously covered tasks | Original | Narrow, same seed |
| `broad` | One solution per task, including new tasks | Original | Broad, same seed |
| `spread` | Reuse the broad checkpoint | Replace redundant pairs with new tasks | Broad, same seed |

The first comparison changes which **problems** receive supervision. It can also change solution length and difficulty. The second changes the preference data while preserving the starting weights and update budget. Neither comparison controls every token or the amount of compute. See the [3B experiment plan](../recipes/codeforge-coder-3b/results/breadth/protocol.md) for one configuration.

## Prepare the data

Start with a training-only task catalog. Run [verify-data](verify-data.md) on your original repair SFT rows and problem-only preference pairs. Keep its `verdicts.jsonl` and verified training files together. Supply two more sets of [judged first attempts](evaluation.md) as follows.

- One reference program per task, including both previously covered and additional tasks. Reference code can come from a trusted source you are allowed to use. Rejudge the programs on the same cases as your base attempts. No retries belong in these files.
- One or more attempts from the base model. Use distinct trial numbers per problem. Optional `--check` files can contain other separately judged first attempts. These are used only to detect conflicting labels.

Run the builder on the trusted judge side. It reads verdicts and does not execute programs. Review programs, source licenses and inputs before training. Run all untrusted programs only in a separate isolated [judge environment](judge.md).

```bash
python examples/balance_task_coverage.py \
  --tasks private/train.jsonl \
  --repairs private/check/verified/sft.jsonl \
  --pairs private/check/verified/dpo.jsonl \
  --review private/check/verdicts.jsonl \
  --references private/reference-judgments.jsonl \
  --base private/base-judgments.jsonl \
  --budget 1536 --batch 32 --min-new 512 --by-source \
  --out private/coverage
```

Adjust `--budget` and `--min-new` for smaller datasets. Omit `--by-source` if IDs lack a `source/task` prefix. With source matching, every new problem occupies the same row as a repeated example from its own source in the control. The builder fills a whole number of SFT batches while keeping all eligible previously covered references. It rejects an infeasible design. It checks catalog fingerprints and verifies the existing labels and feedback against the supplied verdicts. This cannot establish the authenticity of verdict files someone else gave you.

Review `audit.json` for unique problems, unique rows, repeats, failed checks and the number of replacements. An original problem always retains at least one pair. For each new problem the script takes the earliest eligible wrong answer, excluding parse failures, contradictory verdicts and program pairs that differ by more than a factor of two in lexical token count. If no replacement qualifies, only the first two runs are available.

## Run SFT and RPO

Install [training dependencies](training.md). Copy just the prepared row files and their audit to the trainer, keeping the tests on the judge. Set `MODEL` to the local model directory. The example assumes a chat template. See [profiles](training.md#choose-a-model-profile) for plain models or the research format.

```bash
python examples/train_task_coverage.py \
  --data private/coverage --model "$MODEL" --out runs/coverage-sft \
  --seeds 17 29 43 --batch 32 --micro-batch-tokens 2560 \
  --dry-run --check-tokens
```

Repeat without `--dry-run --check-tokens` to train. Use `--resume` after an interruption. Pass the SFT output directory as `--parents` to start the second stage. Choose a batch size that divides the number of pairs. The main example uses 1,840 pairs.

```bash
python examples/train_task_coverage.py \
  --data private/coverage --model "$MODEL" --parents runs/coverage-sft \
  --out runs/coverage-rpo --seeds 17 29 43 --batch 16 \
  --micro-batch-tokens 2560 --dry-run --check-tokens
```

Again, remove the two preview flags to fit. Use the same [deterministic options](training.md#request-deterministic-training-operations) in both stages for the 3B comparison. Broad and spread use one shared SFT adapter per seed. The script verifies training data, seed and parent weight digests. Evaluate [the same first mistakes](evaluation.md) in all arms and measure first answers and final solves separately. A repaired answer on a different failure pool is a different comparison.

## 中文说明

训练题的覆盖范围会影响独立解题吗？先固定全部修复训练样本，用同样多的首答样本做两组微调。`narrow` 重复旧题的参考解，`broad` 让每道题只出现一份参考解，把剩余名额给新题。两组的题源和样本量可以配平，题目难度与答案长度仍可能不同。两组随后使用同一份 RPO 数据。`spread` 从每个种子的 `broad` 权重继续训练，保留原有每道题至少一对偏好样本，把部分重复名额换成新增题的正确参考解和基座错误程序。

上面三条命令依次构建样本、检查 SFT 和检查 RPO。输入必须是训练集。用 `verify-data` 生成原有标签的复判记录，另备每题至多一个参考解的判题文件和基座首答判题文件。两类判题文件都只包含首答。没有来源前缀时去掉 `--by-source`。小数据集需调小新增样本上限、最少新题数和批大小。

检查通过后去掉 `--dry-run --check-tokens` 才会训练。RPO 使用完成的 SFT 输出目录。只把准备好的训练行和审计文件复制到训练机。测试用例留在隔离判题端。评估时分别报告首答、一次可见反馈后的最终通过率和固定错误池的修复率。
