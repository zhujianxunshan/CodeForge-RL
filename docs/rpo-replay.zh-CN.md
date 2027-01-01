# 偏好训练中同时练习独立解题

[English](rpo-replay.md) · [训练参数](training.md) · [TACO 数据准备](taco-training.zh-CN.md)

安装训练依赖后，在仓库根目录运行 `sh examples/check_replay.sh`，即可用合成样本在 CPU 上离线训练三个小型适配器，并核对偏好词元摘要和更新次数。

一道题可能产生多份错误程序，从而构成多条偏好对。常规 RPO 在每次比较时，都会再对正确程序算一次监督损失。CodeForge 可以保留所有偏好比较，同时把部分重复的监督训练机会分给其他题目。

## 准备两张表

第一张是偏好对，第二张是独立的 [SFT 表](training.md#train-on-your-data)。行数必须完全一致。第 `i` 条偏好对与第 `i` 条监督样本一起进入同一次更新，**每个答案都使用自己对应的题面**。训练器会先把两张表对齐再共同打乱。请勿单独打乱其中一张表。

```bash
codeforge train --method dpo --preference-loss rpo --rpo-alpha 0.2 \
  --data private/pairs.jsonl --rpo-replay private/replay.jsonl \
  --model models/base --adapter adapters/sft --device cuda \
  --batch 16 --micro-batch-tokens 2560 --out adapters/replayed --dry-run
```

去掉 `--dry-run` 即可训练。在实验配置中，将 DPO 阶段设为 `"preference_loss": "rpo"`，再加入 `"rpo_replay": "private/replay.jsonl"`。相对路径以配置文件所在目录为准。这个选项用于已准备好数据的训练阶段。两张表都只能包含训练集记录。若指定 `--tasks`，目录中也要包含用于回放的训练题。同一标识必须对应一致的题面和测试摘要。仍需单独检查不同标识下的近重复题面。

- 独立解题使用 `kind=first`，修复使用 `kind=repair`。修复样本须包含错误程序及公开反馈。监督项只计算目标答案的平均负对数似然，不对修改位置加权，也不加复制惩罚。监督表不放负例。
- `--rpo-replay` 会替换原监督项，不与 `--rpo-anchor` 或 `--rpo-token-guard` 同用。`--rpo-alpha` 必须为正。支持两个负例，每条偏好记录仍只计算一次监督项。
- 词元预览中的 `extra_prefix` 和 `extra_target` 对应额外的提示和答案。独立前向会增加耗时和显存开销。`--micro-batch-tokens` 用于分组，单条长样本仍可能超出这个预算。两张表都参与断点恢复校验。`training.json` 分别记录偏好词元摘要、监督样本统计和额外词元数。

## 比较不同的分配方法

[分配脚本](../examples/replay_coverage.py)要求偏好对和监督样本都只看题面。额外的训练题每题提供一份通过测试的答案。先排除评测题和近重复项。脚本本身不判题。

```bash
python examples/replay_coverage.py \
  --pairs private/pairs.jsonl --solutions private/verified/sft.jsonl \
  --seed 17 --out private/allocations
```

若 `N` 条偏好对涉及 `U` 道题，脚本最多引入 `N − U` 道新题。输出包括三份监督表和 `allocation.json`。比较时固定偏好对、初始权重、优化器参数和随机种子，依次替换监督表。

| 文件 | 如何选择监督样本 | 对照目的 |
| --- | --- | --- |
| `same.jsonl` | 每行继续使用原题及其正确答案 | 检查单独前向带来的差异 |
| `random.jsonl` | 在所有行中随机替换固定数量的样本 | 控制新题的数量和内容 |
| `coverage.jsonl` | 每道原题先留一个位置，再替换重复位置 | 在保留全部原题的同时增加覆盖面 |

后两组引入完全相同的新答案，顺序也一致。被替换的原答案可能在难度、长度和内容上有差异。行数相同仍需比较总词元数。建议额外运行不带 `--rpo-replay` 的常规 RPO，它复用偏好计算的前向结果，与 `same.jsonl` 可能存在数值差异。

## 损失计算

对第 `i` 个偏好对，先求正确程序与错误程序的答案词元对数概率之和的差，再减去冻结父模型上的同一差值，记为 `m_i`。把对应监督样本的答案词元对数概率均值记为 `h_i`，包含结束词元。逐行计算 `softplus(−β m_i) − α h_i`，再按优化器批次取平均。存在两个负例时，只替换[偏好项的计算方式](paired-negatives.zh-CN.md)。额外监督样本的题面和答案均不参与偏好差值与参考模型计算。

[Liu 等人的公式 4.5](https://arxiv.org/abs/2405.16436v3) 将模仿学习项与偏好项分开。这里研究的是如何为模仿学习项分配经过执行验证的程序。实际效果需要分别检查首答、一次重试后的最终通过率，以及在同一批错误程序上的修复率。
