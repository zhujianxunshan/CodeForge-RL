# Training and generation checks across model families

[Runnable configuration](../../../../examples/experiments/generic.json) · [Measured counts](measurements.json) · [Model requirements](../../../../docs/training.md#choose-a-model-profile)

For the effect of batch size and code formatting on generation, see the [24-task training check](prediction.md).

For repeated training, see [the same-seed experiment](determinism.md). Compare all 57 SFT losses and all 115 RPO losses, then check whether the exported files were identical.

## Which model families completed both stages?

We ran the [generic configuration](../../../../examples/experiments/generic.json) with the same 61 SFT examples and 27 preference pairs on four bases. Each run used one 40 GB A100. Only the model, paths and prompt profile changed. Pick `plain` for a tokenizer without a chat template. For a chat model, start with `default` and consider `fenced` if the model adds prose around programs. Use the same profile for training and inference.

| Base | Profile | Attention layers adapted | Parameters trained | Longest sequence in tokens, SFT / DPO |
| --- | --- | --- | ---: | ---: |
| [pythia-160m](https://huggingface.co/EleutherAI/pythia-160m) | `plain` | `query_key_value` | 589,824 | 1,250 / 1,285 |
| [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | `fenced` | `q_proj`, `v_proj` | 1,638,400 | 1,340 / 1,359 |
| [Qwen2.5-Coder-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct) | `fenced` | `q_proj`, `v_proj` | 3,686,400 | 1,232 / 1,256 |
| [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) | `fenced` | `q_proj`, `v_proj` | 5,046,272 | 1,232 / 1,256 |

All four runs completed eight SFT updates and four DPO updates. The DPO parent digest matched the SFT weights. We checked finite losses, reran with `--resume` and confirmed that neither adapter was rewritten. After export, we loaded both adapters on a shared base, generated a short greedy response with DPO, switched to SFT and switched back. The second DPO token sequence matched the first exactly on each model.

The [run records](compatibility.json) include weight digests and base revisions. The Qwen sources record a commit and SHA-256 for each file. The other two bases use one repository revision each. These checks establish compatibility for the tested configurations only. They do not rank models by loss or solution quality.

用同一份训练数据在四个基座上各跑一轮 SFT 和 DPO。Pythia 使用纯文本提示和融合注意力投影，另外三个聊天模型使用预填代码块。四组均通过权重校验、已完成阶段恢复、导出和适配器切换测试。更换分词器时，请重新核对序列长度和上下文限制。

### Start with one table of preferences

We ran [`codeforge init fit --prepared`](../../../../docs/import-data.md#import-labeled-sft-or-preference-data) on macOS and imported the same 27 training comparisons twice. The accepted programs became 27 independent SFT targets. The full pairs became 27 DPO examples. With Pythia-160M, `plain` prompts, the CPU device and a batch size of eight, each stage completed four updates. DPO started from the SFT adapter. Resuming the completed project left both weight files and training logs unchanged. The [record](prepared-cpu.json) gives token counts and adapter hashes. This is an installation and training check. No programs were evaluated for accuracy.

### Do the comparison scripts train the same data?

On the same Mac we converted those 27 preference pairs into [single-turn chat pairs](../../../../docs/import-data.md#import-single-turn-chats) with a shared prompt. Importing them restored every byte. Starting from the same SFT parent, the [comparison script](../../../../examples/paired_preferences.py) fitted DPO, RPO and SimPO with seed 43 and a global batch of eight. Each run reached four updates and saved optimizer state every two. DPO reproduced the adapter hash from the two-stage experiment above. All three [training records](paired-check.json) have identical answer token totals. A completed resume left the artifacts unchanged.

A second [offline check](sft-check.json) used a synthetic Qwen2 fixture and five repair rows with two CPU workers. Across the three SFT prompt variants, the number of supervised tokens and the target token sequences matched. Each run made two updates, including a last global batch of one. The fixture checks training mechanics only.

### Can a laptop check the token budget?

For a complete project, `codeforge experiment --config fit/experiment.json --until train --dry-run --check-tokens` reports lengths by stage. It caught a missing chat template on Pythia before training. After choosing the matching profile, we reproduced the earlier token reports for both stages on Pythia-160M, SmolLM2-360M and Qwen2.5-Coder-3B.

We removed the weights from the input directories for a separate [`train --dry-run` check](../../../../docs/training.md#check-token-lengths-before-loading-weights). The tokenizer and configuration alone reproduced the token totals logged by all eight training stages. The per-stage row counts and optimizer steps also matched. For every base, four preference pairs exceeded the 1,536-token grouping budget and each formed a microbatch of one. The grouped width counts both answer branches. The [per-model budgets](token-budgets.json) include the longest sequences and the number of oversized rows. No example was truncated.

## Qwen with the default chat profile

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

## Recovery with more than one GPU

We repeated the interruption test with one process and a full copy of the base model on each A100. The global batch was still eight. For each configuration, the control used the same number of GPUs as the resumed run. After saving SFT update 4 and DPO update 2 the harness checked that the snapshot included CPU and CUDA random states for **every rank**, stopped all workers with a planned exception and started a fresh process group with `--resume`.

| Base | A100s per run | Continuous / restarted | Largest loss difference | Identical SFT / DPO weight files |
| --- | ---: | ---: | ---: | --- |
| 3B | 4 | 141 s / 289 s | 0 | yes / yes |
| 7B | 2 | 205 s / 378 s | 0 | yes / yes |

The [per-stage checksums and comparisons](parallel-recovery.json) cover all eight SFT and four DPO updates. Every final tensor matched exactly within each configuration. Wall time includes worker startup, model loading and any recomputation. PyTorch warned that a synchronization barrier used the current CUDA device. Each process had selected its own device and all four jobs completed. This check leaves the behavior under a device-count change, arbitrary process failure or node loss open.

在同一台机器上分别用 4 张 A100 训练 3B、用 2 张训练 7B。每种配置各做一次连续训练和一次中断恢复，在 SFT 第 4 步和 DPO 第 2 步保存后重启全部进程。核对各进程的 CPU 和 CUDA 随机数状态记录后，逐步比较损失和最终权重。两组的损失差和权重差均为零。这里的对照始终保持卡数相同。

## Does online GRPO work with an isolated judge?

We used [separate training and judging machines](../../../../docs/separate-judge.md) for two short fits. Each model sampled four completions per prompt on a single A100. A private Docker judge checked the programs and returned ordered binary rewards. The GPU received the prompt data and test fingerprints. All 57 test cases stayed on the judge.

| Fresh base | Rollouts passing | Groups with both outcomes | Policy updates | Job time |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-Coder-3B-Instruct | 3/24 | 2/6 | 4 | 181 s |
| Qwen2.5-Coder-7B-Instruct | 9/24 | 3/6 | 6 | 175 s |

**These are training counts on three deliberately selected problems.** From 594 training tasks, 17 met the length, public feedback and prior mixed-outcome criteria. We took three small cases, one first-answer prompt and one repair prompt per problem. Each batch contained two prompts. A batch with at least one mixed group produced two policy updates. All eight completions failed in the last 3B batch, so it correctly skipped the update. Neither adapter enters model selection.

We checked each request and reply digest, recomputed the rollout and update counts, and verified the exported weight files against the training logs. The [batch histories](separate-judge.json) include configuration, elapsed time and checksums. The times include waiting for a shared judge. The [CPU regression test](../../../../tests/test_training.py) also compares direct and separate scoring on identical sampled tokens.

两种模型各在一张 A100 上完成在线 GRPO 训练。判题机保留全部 57 个用例，逐批返回二值奖励。3B 的最后一批 8 个程序全部失败，训练器按预期跳过该批更新。3 道训练题经过刻意筛选，仅用于检查异机判题、参数更新和导出流程，不能据此比较模型效果。

## 中文摘要

使用同一份训练配置，在两台机器上分别用单张 A100 跑通 3B 和 7B 的 SFT、DPO、已完成阶段恢复、导出和双适配器切换。两次实验都包含 61 条首答和 27 个偏好对，最后一个 batch 均未填满。核对了上游权重、输出文件、参数数量和训练日志。此处只验证工程流程，耗时包含读盘和校验，不能用来判断模型能力。
