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

## Does resuming partway through a stage reproduce the weights?

We tested [optimizer recovery](../../../../docs/experiments.md#resume-inside-a-training-stage) separately from the completed-run checks above. For each model size we trained two fresh adapters on the same A100 host, one GPU per run. Both used the same inputs, software, seeds and batches as above with `"checkpoint_every": 2` in each stage. The control ran continuously. In the other run a test harness replaced the Python interpreter after writing SFT update 4 of 8, then again after writing DPO update 2 of 4. Each new process reopened the original config with `--resume`. DPO recomputed its reference scores from the completed SFT adapter before restoring the optimizer.

| Base | Resumed at SFT / DPO | One snapshot | Same SFT / DPO weight files | Largest loss difference |
| --- | --- | ---: | --- | ---: |
| 3B | 4 / 2 | 42.3 MiB | yes / yes | 0 |
| 7B | 4 / 2 | 57.8 MiB | yes / yes | 0 |

The [checksums and measurements](recovery.json) let you compare the full numeric histories and final safetensors files. Both stages matched byte for byte in these short tests. We tested interruption immediately after a successful write. [CPU tests](../../../../tests/test_training.py) also exercise a failed write, a damaged file, a snapshot copied from the wrong stage and recovery with two Gloo workers. The interpreter replacement emitted a Python resource tracker warning while cleaning up a semaphore on exit. All four services exited successfully. Different device counts, kernels or libraries can change results.

在相同主机上分别训练 3B 和 7B，每个尺寸各做一组连续训练和一组中途重启。两种模型在 SFT 第 4 步和 DPO 第 2 步重启，恢复后逐步损失与最终适配器均与各自的连续训练相同。这里验证的是断点恢复，训练数据规模与运行次数不足以判断模型优劣。

## 中文摘要

使用同一份训练配置，在两台机器上分别用单张 A100 跑通 3B 和 7B 的 SFT、DPO、已完成阶段恢复、导出和双适配器切换。两次实验都包含 61 条首答和 27 个偏好对，最后一个 batch 均未填满。核对了上游权重、输出文件、参数数量和训练日志。此处只验证工程流程，耗时包含读盘和校验，不能用来判断模型能力。
