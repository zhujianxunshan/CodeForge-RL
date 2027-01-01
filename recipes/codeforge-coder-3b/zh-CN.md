# 用 CodeForge 训练和评测代码模型

**Built with Qwen** · [模型下载](https://huggingface.co/shiyunliu/CodeForge-Coder-3B) · [原实验记录](https://github.com/zhujianxunshan/CodeRepair-PostTraining/blob/main/docs/extension.md) · [可执行命令](README.md) · [实验设计与选型规则](protocols/README.md)

这个案例从一个具体问题出发。模型看到失败程序和报错后，经常把旧代码原样交回去。修复训练能让模型更愿意改，但只给题面时，它在部分外部题集上的表现反而下降。后续训练重新利用了采集阶段留下的首答，把同一道题的正确解法和长度接近的错误解法配对，训练模型在第一次作答时选出更好的程序。

这里公开的是原项目最终的 `dpo43` 检查点，已转成 PEFT LoRA。CodeForge 提供兼容的训练流程、数据整理工具和独立回测。基座与适配器仅供非商业研究或评测，见 [Qwen Research License](https://huggingface.co/shiyunliu/CodeForge-Coder-3B/blob/main/LICENSE.txt)。模型仓库只包含最终适配器及说明。工具代码使用 MIT 许可。

## 先看已有结果

[各组训练改动与配对结果](experiments.zh-CN.md) · [实验协议](protocols/README.md) · [离线复算脚本](reproduce.py)

在仓库根目录运行 `python3 -BS recipes/codeforge-coder-3b/reproduce.py`。选项 `--dev-only` 只看开发集，`--supplemental` 加入补充研究，`--json` 输出逐组统计。先看独立检验，再看用于解释结果的开发集对照。

在 [416 道单独评测的题目](results/external/results.zh-CN.md)上，发布版 3B 首答通过 21 题，允许一次修复后通过 23 题。原始 3B 分别为 13 和 14 题，[另加的 7B 对照](results/reference7b/results.zh-CN.md)为 24 和 24 题。发布版首答超时次数也更多。新方案与 RPO 的三种子主比较仍无法确认优势。另有 [APPS 与 TACO 小样本迁移结果](results/transfer/results.zh-CN.md)。

要检查模型是否依赖错误程序，可以用[同一批正确代码做提示对照](contexts.md)。每个随机种子分别训练三份独立的 LoRA，区分完整修复、只看题面和两者各半。脚本会核对目标 token、训练步数和权重，再用同一批开发题测首答与修复。

从同一个修复检查点出发，先固定 2,048 对首答，[比较 DPO、RPO 和 SimPO](results/preferences/zh-CN.md)。再固定 DPO 和全部答案，[改变公开反馈的比例](results/conditioning/zh-CN.md)。两组实验都追踪原样照抄的失败程序有多少被改对，并提供逐种子汇总和复算命令。

接着[复判历史程序并重新筛选训练样本](results/anchor/zh-CN.md)，保留 1,824 条修复记录和 1,840 对偏好样本。固定正负例和偏好提示，只在额外监督正确程序时去掉原错误和报错。三个种子合计，最终通过数从 105 增至 109，首答通过数从 87 降至 84。差异的区间都包含零。全程只给题面的对照组在开发集上最终通过 114 次，按原规则进入独立评测。

再新增 304 对程序，在 2,144 对训练样本中选出 333 条，比较[两种失败的修复](results/expansion/zh-CN.md)。把原样照抄的负例替换成模型实际改错的程序，开发集首答通过数从 73 增至 83，最终通过数从 101 降至 95。两项差异的配对区间都包含零。

[176 道开发题的实验报告](results/dev/zh-CN.md)比较了原模型三个训练阶段、两次新训练、不同模型分工和六组重试策略。报告附匿名比赛计数、训练损失和单进程复判结果。只比较独立作答时，`compare.py` 可以传 `--own-only`。有同一批错误的修复结果时再传 `--fixed 文件路径`，计算配对修复率。

已有基座和适配器时，复制[评测配置](../../examples/experiments/adapter.json)，修改本地路径，运行 `codeforge experiment --config adapter.json`，即可比较首答、一次修复后的结果和相同错误的修复率。配置中的路径相对于配置文件。运行程序前请准备[独立的 Docker 判题环境](../../docs/judge.md)。

[109 道题的回测报告](results/zh-CN.md)分别列出独立解题、允许修一次和修复同一批错误的结果。下载源码后在仓库根目录运行以下命令即可复算表格和区间，只需要 Python 3.9 或以上版本。

```bash
R=recipes/codeforge-coder-3b
python3 "$R/summarize.py" "$R/results/contest-counts.json"
python3 "$R/summarize.py" "$R/results/contest-counts.json" --pass-at 1 2 4 8
```

`--pass-at` 单独计算随机采样的首答表现。每题先剔除第 0 次贪心首答和全部修复，只用剩余 8 次等温度采样。按 [Chen 等人的公式 1](https://arxiv.org/abs/2107.03374)，统计从每题采样结果中无放回抽取 k 份时至少一份通过的比例，再对题目等权平均。匿名计数无法确认解码安排，只有第 0 次为贪心、后续为同一设置下独立采样时才适用。

## 先试一次生成

在仓库根目录运行。建议单独建立 Python 环境，先安装与设备匹配的 PyTorch 2.10.0。正式回测使用支持 BF16 的 A100。下面的示例只生成一份程序，不执行生成代码。

```bash
R=recipes/codeforge-coder-3b
BASE=models/Qwen2.5-Coder-3B-Instruct
LORA=adapters/CodeForge-Coder-3B
python -m pip install -r "$R/requirements.txt" .
hf download Qwen/Qwen2.5-Coder-3B-Instruct \
    --revision 488639f1ff808d1d3d0ba301aef8c11461451ec5 \
    --include '*.safetensors' '*.json' '*.txt' LICENSE --local-dir "$BASE"
hf download shiyunliu/CodeForge-Coder-3B \
    --revision 5d2af90565812eec034e3ab8a724f9f775b07c4b --local-dir "$LORA"
python "$R/verify.py" --model "$BASE" --adapter "$LORA"
codeforge demo --out runs/example
codeforge generate --model "$BASE" --adapter "$LORA" --profile coder-3b \
    --tasks runs/example/tasks.jsonl --split test --temperature 0 \
    --samples 1 --out runs/one-answer.jsonl
```

`verify.py` 会检查 10 个基座文件、适配器摘要和 144 个 LoRA 张量。36 层注意力的 q、v 投影各有一组秩 16、alpha 32 的矩阵，共 3,686,400 个可训练参数。使用时只需加载这份最终增量一次。CPU 使用 FP32，CUDA 回测采用 BF16 基座、FP32 适配器，并在残差相加前将增量舍入 BF16。不同设备和批次可能生成不同程序。

## 数据从哪里来

从 CodeContests 训练分区筛出 1,816 道可以自动判分的题。不同批次合计收集了 37,660 份首答和 69,702 次修复尝试。模型负责生成程序，部分程序来自历史提交。程序化流程负责执行验证、去重、配对和抽样。

| 训练阶段 | 实际使用的数据 | 如何构造 |
| --- | --- | --- |
| 修复 SFT | 1,538 道题，8,192 条样本 | 4,096 对历史错误与正确提交，2,048 条模型修复历史错误，2,048 条模型修复自己的错误 |
| 在线 GRPO | 384 道题，384 个失败状态 | 只给题目、失败程序和公开反馈，训练时每个状态重新生成 6 份程序并执行 |
| 首答 DPO | 501 道题，2,048 对程序 | 从同题的首答中，挑选测试通过的正例和可以运行但结果错误的负例，生成长度比不超过 1.4 |

三个阶段有重叠，合计使用 1,543 道不同的题。偏好训练中有 196 个负例通过了公开样例、在训练保留用例上答错。它们只提供训练标签。DPO 提示只包含题面。评测题和评测反馈都不进入训练样本。

如果要换成自己的数据，请先取得使用许可，按题目、比赛和相似内容划分训练集、开发集和测试集。`curate.py` 从已验证的训练候选池抽取指定比例的修复样本和同题偏好对。`prepare.py` 将筛选后的 JSONL 或压缩 JSONL 转为统一格式，检查重复、数据划分、用例和可选判题证据。具体字段及命令见[数据准备](data.md)。公开仓库不含原始题面、历史提交、训练行或隐藏用例。

如果使用 CodeForge 自己采集训练样本，可以先用同一套环境独立判题两次。运行 [`review.py`](data.md#start-from-codeforge-outputs) 核对程序、用例摘要和两次判定，导出稳定的首答候选与可见失败。若两份记录还保留了同一个模型的修复尝试，可加 `--self-repairs` 导出两次都通过的自修复样本。

如果没有历史提交，可先跑[小规模示例](data.md#start-from-codeforge-outputs)。同一模型生成首答和修复程序，判题端分别执行两次。从重复判定一致的候选中各取一条修复和一对正误首答，再用 `--batch 1` 验证训练流程。若样本不足，筛选程序会报告缺口。在线 GRPO 还需要同组采样中同时出现成功和失败。

`curate.py dpo --evidence` 会把与每个偏好对匹配的判定、生成长度和程序摘要另存为 JSONL。传给 `prepare.py --evidence` 后，程序会检查题面、正误标签、长度、代码和语法树。两步请使用相同的 Python 次版本。该文件只记录已有判题结果。

新采集的 SFT、DPO、偏好对证据和 GRPO 数据都会保留判题用例指纹。若有完整训练题库，建议给 `prepare.py` 添加 `--strict-cases`，逐条核对用例、大小写规则和输出上限。`audit.json` 会分别统计核对成功、只有指纹、原始记录缺失指纹的样本数。原始档案没有保存当时的指纹，转换时给 GRPO 绑定的题库只能约束后续训练。

## 怎样训练

`--profile coder-3b` 复用原实验的提示语，提前填入 Python 代码块起始标记，训练只计算答案部分的损失。每阶段训练一轮，前一阶段输出作为下一阶段的起点。准备好 `private/prepared` 目录后，使用下面的命令。GRPO 需要在[隔离判题环境](../../docs/judge.md)中运行，请先准备好本地 Docker 镜像。

```bash
T=private/prepared
codeforge train --profile coder-3b --method sft --model "$BASE" \
    --data "$T/sft.jsonl" --out adapters/repair-sft
codeforge train --profile coder-3b --method grpo --model "$BASE" \
    --adapter adapters/repair-sft --data "$T/grpo.jsonl" --tasks "$T/tasks.jsonl" \
    --out adapters/repair-grpo
codeforge train --profile coder-3b --method dpo --model "$BASE" \
    --adapter adapters/repair-grpo --data "$T/dpo.jsonl" --out adapters/first-dpo
```

- SFT 每批 32 条，种子 17，峰值学习率 1e-4。修改位置的词元权重为 4，按整批有效词元总权重归一化。只在新旧程序首次分歧处，以 0.02 的系数惩罚继续复制旧词元。
- GRPO 每批 6 个状态，每个状态采样 6 次，种子 17，温度 0.8，学习率 5e-6。通过全部训练用例奖励为 1，同组奖励没有差别时跳过。有有效分组时做两次更新，概率比裁剪范围为 0.8 至 1.2。
- DPO 每批 16 对，打乱种子 43，学习率 4e-5，β 为 0.1。对比完整答案的对数概率之和，扣除训练开始时冻结的参考值。原始 2,048 对数据对应 128 次更新。

已逐条核对原始归档中的训练输入和编码。CodeForge 使用 PEFT 和逐条梯度累积，原项目使用自定义 LoRA 和动态微批。采样随机数顺序、计算精度与执行环境可能影响结果。复用这套流程需要自备数据，不能据此承诺重新训练得到完全相同的权重。

还可以用[数值对照脚本](../../docs/training.md#cross-check-the-research-implementation)检验训练计算。两套实现使用相同的微型网络、合成词元、固定的采样结果和奖励。12 个种子下，SFT、DPO 的损失及梯度、GRPO 两次更新后的参数都通过了 FP32 容差检查。

## 怎样公平比较

批量推理时应保留预测目录下的 `run.json`、每轮结果和校验文件。合并生成结果、判题后，将每份 JSONL 与同名的 `.meta.json` 一起保存。新版工具能核对生成设置、基座文件摘要、判题环境，以及模型实际收到的错误程序和公开反馈。原有 109 题档案缺少自动记录的协议，只能做描述性比较。

要研究提示内容带来的变化，可以按[六组重试实验](retries.md)操作。先固定一次首答，再分别让模型看完整错误程序与反馈、只看反馈、只看原题。每种提示分为贪心和温度 0.75 采样两组。批次和批内题目顺序在六组间保持一致，每批单独设定种子。对每次公开失败都只允许一次重试，不能从六个答案里挑一个正确的计分。

[完整评测命令](README.md#evaluate-three-settings)分三组运行。前两组分别让基座和适配器独立作答并修自己的错误，第三组让适配器重做基座的同一批失败。先执行公开用例，只有可见失败才允许一次贪心修复。仅隐藏用例失败时不提供反馈。空程序和未闭合的截断回答计失败，保留在分母中。

`replay.py problems` 只导出题号、分区与题面。`replay.py failures` 在公开失败时追加试次、失败程序和反馈。原始用例始终留在判题端。`judge --first-verdicts` 固定首次判题结果，只执行新提交的修复程序，避免同一段程序再次运行时因超时波动改变重试资格。

首答和修复后总通过率都按所有试次计算。固定错误修复率先在每道有公开失败的题内计算，再对这些题等权平均。`compare.py` 以整场比赛为单位配对重采样 10,000 次，给出百分点变化的 95% 区间。反复使用的题集只能视为回测。分数仅代表选定问题、候选程序和保留用例。
