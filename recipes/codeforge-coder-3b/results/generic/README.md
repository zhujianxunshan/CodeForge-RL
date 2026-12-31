# Can the same training configuration run on a second base model?

[Runnable configuration](../../../../examples/experiments/generic.json) · [Measured counts](measurements.json) · [Model requirements](../../../../docs/training.md#choose-a-model-profile)

Both Qwen2.5-Coder-Instruct sizes completed the same default-profile SFT → DPO chain in [this revision](https://github.com/zhujianxunshan/CodeForge-RL/commit/c9d99d2d51709d75cdb919f03edd23b40564ff1e). Each used one A100 40 GB and local safetensors. This checks the training and loading paths. It does not compare model quality.

| Base | SFT rows / updates | DPO pairs / updates | Trainable parameters | Training command | Repeat with completed stages |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-Coder-3B-Instruct | 61 / 8 | 27 / 4 | 3,686,400 | 44.99 s | 14.58 s |
| Qwen2.5-Coder-7B-Instruct | 61 / 8 | 27 / 4 | 5,046,272 | 90.66 s | 36.25 s |

A frozen 3B policy proposed 891 first answers for 297 training tasks, one greedy answer and two samples per task. We judged these against public and hidden training cases locally. The default 1.4 length-ratio limit, one example per task and first-answer SFT selection gave the rows above. Only the training records left the judge. The checks used PyTorch 2.10.0, Transformers 4.57.6 and PEFT 0.18.1, BF16, rank 16 on query and value, global batch 8 and a 1,536-token grouping budget. Both stages exercised an incomplete last batch. Seeds were 17 for SFT and 43 for DPO.

The training command includes input hashing, model loading and both fits. The repeat verifies files on disk. Neither is a steady-state speed measurement. We ran each size once on a different host. The checks compared the DPO parent digest to the resulting SFT weights, checked the training trajectories for finite losses and confirmed that a completed resume preserved both weight files and their modification times. Each adapter exported with a public base ID. Loading the two adapters on one base and switching from DPO to SFT and back reproduced the initial nonempty response on a short deterministic prompt. These tiny fits do not enter the performance comparison.

## Try with your own data

Run the following from a source checkout with the training dependencies installed. Start from your **judged training** file, keeping tests on the isolated judge. Review the data audit and check that both training pools are nonempty.

```bash
mkdir -p study
codeforge build-data --input private/training-trajectories.jsonl \
  --sft-source first --per-task 1 --out study/private
cp examples/experiments/generic.json study/experiment.json
```

Place a compatible local chat model under `study/models/base`. Change `profile` to `plain` if your tokenizer has no chat template. Keep each base in a separate study directory. To use another machine, transfer just the training configuration, model and required SFT and DPO records.

```bash
codeforge experiment --config study/experiment.json --until train --dry-run
codeforge experiment --config study/experiment.json --until train
codeforge experiment --config study/experiment.json --until train --resume
```

The two adapters are in `study/runs/fit/train-sft/adapter` and `study/runs/fit/train-dpo/adapter`. For a quality comparison, evaluate on disjoint tasks using the [evaluation protocol](../../../../docs/evaluation.md).

## 中文摘要

使用同一份训练配置，在两台机器上分别用单张 A100 跑通 3B 和 7B 的 SFT、DPO、已完成阶段恢复、导出和双适配器切换。两次实验都包含 61 条首答和 27 个偏好对，最后一个 batch 均未填满。核对了上游权重、输出文件、参数数量和训练日志。此处只验证工程流程，耗时包含读盘和校验，不能用来判断模型能力。
