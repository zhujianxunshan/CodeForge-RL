# CodeForge-RL 中文指南

[English](../README.md) · [完整实验与对照表](../recipes/codeforge-coder-3b/experiments.zh-CN.md) · [示例报告](../examples/report.md) · [原始研究项目](https://github.com/zhujianxunshan/CodeRepair-PostTraining)

CodeForge-RL 用程序运行结果构建代码模型的训练数据，支持 LoRA 微调、单机多卡训练和训练前后对比。它分别回答三个问题。

1. 只给题目，模型第一次能否写对？
2. 公开测试失败后允许修改一次，最终能多解对多少题？
3. 给两个模型完全相同的错误代码和报错，哪个更会修？

原来的 3B 项目发现，模型学会修复后，在部分外部题集上独立解题的表现下降。这个工具把成功首答、修复轨迹和同题正误答案分别筛选出来，方便复查不同训练方法对两种能力的影响。

我们又固定了 2,048 对正负例，在 176 道开发题上对照 [DPO、RPO、SimPO](../recipes/codeforge-coder-3b/results/preferences/zh-CN.md)。三个训练种子合计 528 次作答，RPO 最终比 DPO 多通过 2 次，区间仍包含零。继续在训练时[展示错误程序与报错](../recipes/codeforge-coder-3b/results/conditioning/zh-CN.md)，固定重试中的照抄次数从 33 次降到零，修复成功次数却从 34 次降至 32 次。

随后复判了 7,623 份历史程序。在恢复的训练用例上，2,048 对程序中有 26 个负例通过、15 个正例失败。旧用例缺少指纹，原因可能包括用例变化。[重新筛选后的三组 RPO 实验](../recipes/codeforge-coder-3b/results/anchor/zh-CN.md)中，只看题面的方案最终通过 114/528 次。给出同一批失败再单独测修复时，另两组分别修好 34 和 35 次，略高于该方案的 33 次。差异的配对区间包含零。

另一个问题是，模型读过报错、改了程序却仍然答错，这种[真实失败的修改](../recipes/codeforge-coder-3b/results/expansion/zh-CN.md)适合当负例吗？固定题目、报错和正确答案，在 2,144 对训练样本中替换 333 个负例。相较于把原样照抄作为负例，开发集首答多通过 10 次，但允许一次重试后的总通过数少了 6 次，两项差异的区间都包含零。

**独立检验。** 在 416 道 Codeforces 题上，基座 3B、发布版 3B 及另加的基座 7B 最终分别通过 14、23 和 24 题。三种子主对照另行统计。复判数据上的新方案比 RPO 多通过 4 次，最终通过率相差 +0.32 个百分点，95% 区间为 −0.56 到 +1.32。在相同的错误程序上，新方案少修好 1 次。我们保留了原发布模型。

如需复算，在仓库根目录运行 `python3 -BS recipes/codeforge-coder-3b/reproduce.py`。加 `--supplemental` 可加入 [TACO 自建留出集](../recipes/codeforge-coder-3b/results/coverage-replay/zh-CN.md)、[4B 模型](../recipes/codeforge-coder-3b/results/modern/zh-CN.md)和[首答保持对照](../recipes/codeforge-coder-3b/results/retention/zh-CN.md)。这些命令只使用匿名计数，在本地重算差值和区间。

## 安装与入口

在 macOS 或 Linux 上准备 Python 3.9 或更高版本，运行以下命令。安装后即可离线整理数据和复算判题记录。实际训练需额外安装 `train` 依赖。

```bash
git clone https://github.com/zhujianxunshan/CodeForge-RL.git
cd CodeForge-RL
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

| 已有材料 | 建议从这里开始 |
| --- | --- |
| Python 函数声明和测试 | [导入 HumanEval 格式并评估函数](python-functions.zh-CN.md) |
| 先试一份样例 | [不使用 GPU 或 Docker 的离线报告](#先打开一份实验报告) |
| 正确答案或同题正负例 | [导入数据并串联 SFT 和 DPO](#拿自己的数据开始) |
| 已经有通过的参考答案和模型的错答 | [改动单个词元并判题，构建与正确程序写法接近的负例](mutations.zh-CN.md) |
| 同题有答错、运行错误或超时的程序 | [按错误类型配对，比较双负例训练方法](paired-negatives.zh-CN.md) |
| 题面和测试用例 | [从自己的题库开始](#从自己的题库开始)，运行模型生成的程序前请先准备[隔离判题环境](judge.md) |
| 分开的训练机和判题机 | [跨机器批量生成](#在另一台机器上批量生成程序)与[分离式 GRPO](separate-judge.md) |
| 多个候选检查点 | [评测与选型](#读懂评测与选型)、[多个训练种子比较](#比较多个训练种子) |
| 想复现实验 | [已发布的 3B 模型](#先试已训练的-3b-模型)和[实验设计](../recipes/codeforge-coder-3b/protocols/README.md) |

## 拿自己的数据开始

手头只有题面和正确代码，或带有 `chosen`、`rejected` 的偏好表时，用 [`codeforge import-training`](import-data.md#import-labeled-sft-or-preference-data) 映射字段。它支持 JSON、JSONL、CSV 和 Parquet。可以只准备 SFT，也可以从同一份表分别提取正确代码和偏好对。若来源没有划分字段，确认只有训练数据后再加 `--assume-train`。有测试用例时，用 `--tasks` 核对题目身份，再用 `verify-data` 复判程序。仅做格式转换无法验证程序正确性。

安装后直接运行 `codeforge init fit --prepared`，即可生成[两阶段训练配置](../examples/experiments/generic.json)和字段映射。假设训练文件包含 `id`、`split`、`question`、`chosen`、`rejected` 五列，且 `split` 均为 `train`，可按以下步骤导入。列名不同时先修改 `fit/training-map.json`。

```bash
python -m pip install '.[train]'
codeforge init fit --prepared
PAIRS=/path/to/my-pairs.jsonl
for method in sft dpo; do
    codeforge import-training --method "$method" --input "$PAIRS" \
        --mapping fit/training-map.json --out "fit/private/$method.jsonl"
done
```

如果原始数据是单轮对话，可用 [`import-training --chat`](import-data.md#import-single-turn-chats) 导入 `messages`、`prompt` 与 `completion`，或带有 `chosen` 和 `rejected` 的对话偏好对。每条用户消息只放题面，助手消息放程序。两侧各自带题面时必须逐字相同。训练会按所选模型的格式重建提示。多轮修复数据请单独提供错误代码与公开报错。

已有 CodeForge 格式的 `sft.jsonl` 和 `dpo.jsonl` 时，运行初始化命令后直接将文件放到 `fit/private/`。将本地基座放到 `fit/models/base`。默认配置使用 CUDA 和模型的对话模板。无对话模板时，将 `fit/experiment.json` 中的 `profile` 改为 `plain`。用小模型在 CPU 上试跑时，将 `device` 改为 `cpu`。

```bash
codeforge experiment --config fit/experiment.json --until train --dry-run --check-tokens
codeforge experiment --config fit/experiment.json --until train
```

第一条命令会用本地分词器逐阶段[核查实际 token 长度](training.md#check-token-lengths-before-loading-weights)，结果按阶段列在 `token_budgets` 下，会核对本地权重文件摘要，不创建模型。去掉 `--check-tokens` 可只检查文件和训练计划。第二条命令开始训练。DPO 接着 SFT 的权重训练。输入和配置未变时，添加 `--resume` 可以续跑。

如果权重只在 GPU 服务器上，本地的 `fit/models/base` 只需放对应的 `config.json`、分词器文件和对话模板。安装训练依赖后可先检查所有阶段的输入。

```bash
codeforge experiment --config fit/experiment.json --until train --dry-run --tokenizer-only
```

这个模式跳过基座和适配器权重检查，返回 `weights_checked: false`，不产生续跑用的指纹。在服务器上用完整权重执行 `--dry-run --check-tokens`，将各阶段的 `normalized_rows_sha256`（规范化后的样本）与 `encoded_rows_sha256`（实际编码后的训练输入）和本地结果逐项核对。后者能发现长度相同、内容不同的提示模板。训练完成后可在各阶段的 `adapter/training.json` 复核这两项。

普通预检也会给出 [`prepared_data`](experiments.md#check-what-supervision-each-stage-adds)。先看每阶段只有首答、只有修复、两者都有的题数。再看后续阶段新增的题数 `new_tasks`、沿用的正确答案数 `targets_seen_earlier`，以及负例原样复制错误程序的次数 `rejected_copies`。例如用同一张表的 `chosen` 先做 SFT 再做 DPO，DPO 增加了负例，新增题数为零。若总表的 `targets_also_rejected` 大于零，说明同一道题的同一份代码曾同时用作正例和负例，应核查来源与测试是否一致。以上按题目 ID 和完全相同的程序文本统计，不执行代码。

Pythia、SmolLM2 和 Qwen 两个规格已有[训练与适配器切换记录](../recipes/codeforge-coder-3b/results/generic/README.md)。分阶段训练后建议在独立开发集上同时检查首答、一次重试和固定错题修复。

训练集的每道题需要可公开的样例和隐藏测试。开发或测试集若只有隐藏测试，把 `public` 设为 `[]`，或在整组用例映射时指定 `--public-count 0`。这类题只计首答，系统不会将隐藏测试结果发给模型。可参考[导入示例](import-data.md)。多份参考解的筛选、跨题库去重与隔离判题见 [TACO 训练集示例](taco-training.zh-CN.md)。

如果只有一份从未用于训练、统一标记为 `train` 的题库，可以用 `split-tasks` 按比赛或来源分组。已有官方划分时请保留原划分。准备 JSON 文件，将每道题的 ID 对应到来源组，例如 `{"a": "第1场", "b": "第1场", "c": "第2场", "d": "第3场"}`。题面相似或测试完全相同的题会进一步合并，互相关联的几个组也会合并。参数指定的是合并后的组数。没有来源信息时可以用 `--by-task` 替代 `--groups`。工具依然检查文本和测试用例。

```bash
codeforge split-tasks --tasks private/pool.jsonl --groups private/groups.json \
    --dev-groups 1 --test-groups 1 --seed experiment-1 --out private/split
```

相同种子和题库下，打乱输入顺序不会改变分组归属。只用 `train.jsonl` 构建训练数据，`dev.jsonl` 用于开发，`test.jsonl` 留作最终评测。保留 `summary.json` 和数据文件，用于核对样本数、划分及文件摘要。[分组规则](import-data.md#reserve-source-groups-before-training)

在判题机运行 `codeforge audit-overlap --tasks tasks.jsonl --out overlap.json` 检查训练、开发、测试集之间的交叉重复。分文件存储时可多次指定 `--tasks`。默认只报告重复 ID、整套输入输出相同、规范化题面相同和文本相似度达到 80% 的统计。相似度按连续五个字符组成的集合计算 Jaccard 系数。附加 `--examples 20` 可在本地查看题目 ID，`--fail-on-match` 让命中时的退出码为 1。工具不会自动删题。翻译或大幅改写仍需人工核对。[检查方法](import-data.md#check-overlap-before-training) · [3B 项目实测](../recipes/codeforge-coder-3b/results/overlap/README.md)

- **混合监督。** `kind: first` 用题面和正确程序训练独立解题，`kind: repair` 额外使用错误程序和公开反馈。SFT 可以混合这两种来源。仅修复样本会计算改动位置权重与复制惩罚。
- **真实重试。** 对相同训练轨迹分别运行 `build-data --dpo-context copy` 和 `observed`。两组选用同一批确实改过代码、仍答错的重试，分别把原样照抄和实际失败的修改作为负例。进入偏好提示的始终是首答的公开错误。其余题保留首答对。详见[数据构建](data.md#learn-from-actual-failed-edits)。
- **题库自带参考解。** 如果基座在部分题上没有生成正确程序，可用 [`codeforge import-solutions`](import-data.md#use-solutions-already-in-the-dataset) 把训练集的参考解和模型首答合并。用 `judge` 在隔离环境重新判题，再用 `build-data` 筛选通过的正例和同题负例。这些混合样本只能用来训练，模型准确率须在独立题上另测。
- **训练机与判题机分离。** 训练机缺少 Docker 或不宜保存隐藏测试时，用 [GRPO 分离判题](separate-judge.md)。先导出首答或修复提示，训练机采样后只发送每批待判程序与校验信息。判题端在 Docker 中执行，并返回顺序对应的 0/1 奖励。文件需经私有渠道传输，两个端点都要受信任。
- **多卡训练。** 用 `CUDA_VISIBLE_DEVICES` 限定已分配的卡，给 SFT 或偏好训练指定 `--devices 2 --batch 16`。每次更新合计使用 16 条样本。每张卡需要装下完整基座。GRPO 和推理仍使用单设备。[多卡说明](training.md#use-more-than-one-gpu-on-a-node)列出了使用条件。

## 先打开一份实验报告

安装后运行下面两条命令。基础版只依赖 Python 3.9 及以上版本，示例在 macOS 或 Linux 上可以离线运行。

```bash
codeforge init demo
codeforge experiment --config demo/experiment.json
```

用浏览器打开 **`demo/runs/first/report/report.html`**。这个例子模拟了两种重试方式。一种照抄错误程序，另一种使用事先记录的修正答案。两组首答完全相同，最终通过率的差别来自第二次提交。示例只说明评测口径。

| 手上的材料 | 入口 |
| --- | --- |
| 本地基座和自己的题库 | 用 [live.yaml](../examples/experiments/live.yaml) 采集首答、筛选数据、训练 SFT 和 DPO，比较每个阶段 |
| 已经整理好的训练数据 | 用 [prepared.json](../examples/experiments/prepared.json) 配合 `--until train`，只把训练样本送到 GPU |
| 已经下载的 3B 模型和适配器 | 用 [adapter.json](../examples/experiments/adapter.json) 同时评测基座与适配器 |
| 想让一个模型先答，另一个负责修复 | 用 [two-stage.json](../examples/experiments/two-stage.json) 固定首答模型，比较相同错误上的修复效果 |
| 已经判过分的结果 | 用 [replay.json](../examples/experiments/replay.json) 在本地复算，支持导入训练曲线，不需要 GPU |

### 从自己的题库开始

在源码目录安装可选依赖，并按[判题指南](judge.md)准备独立的 Docker 判题环境。下面的命令生成单阶段训练配置。把基座放到 `study/models/base`，题库放到 `study/tasks.jsonl`，至少准备互不重合的训练题和开发题。

```bash
python -m pip install '.[train,config]'
codeforge init study --live --format yaml
cfg=study/experiment.yaml
codeforge experiment --config "$cfg" --dry-run
codeforge experiment --config "$cfg" --until collect
cat study/runs/first/data/counts.json
codeforge experiment --config "$cfg" --resume --until train
codeforge experiment --config "$cfg" --resume
```

配置中的相对路径以配置文件所在目录为准。预检会读取题库和本地权重文件，核对参数、输入和阶段顺序，不加载模型或启动 Docker。新目录下只运行一次不带 `--until` 的命令即可执行全流程。分阶段运行时，先看各类样本数量。没有同题的正确和错误首答，就没有可用于 DPO 的偏好对。

恢复时，工具会检查模型、配置、输入和已完成阶段的文件摘要。采集中断可以复用已完成的尝试。默认从被中断阶段的起始权重重新训练。修改数据或超参数后应使用新的输出目录。

在首次启动前，可以给实验配置中的 SFT、DPO、RPO、DPOP 或 SimPO 阶段加上 `"checkpoint_every": 25`。这样每 25 次全局参数更新保存一次，最后一次更新也会保存。中断后给原命令加上 `--resume`，即可从最近一次成功写入的快照继续。程序校验数据、模型、配置和快照摘要，恢复 LoRA、AdamW 状态和各进程的随机数状态。DPO、RPO 和 DPOP 会先用原始父模型重算参考分数。更换硬件可能引入数值差异。快照保存在本地运行目录，完成该阶段后清除。[配置示例与存储开销](experiments.md#resume-inside-a-training-stage)

### 在另一台机器上批量生成程序

如果 GPU 机器上没有 Docker，或者测试用例需要保存在本地，可以把生成和判题分开。两端安装同一版 CodeForge。先在判题机导出训练题的题面、编号、数据划分和用例摘要。

```bash
codeforge prepare-requests --tasks private/tasks.jsonl --split train --out questions.jsonl
```

只把 `questions.jsonl` 发给推理机。以下命令为每道题生成 1 份贪心首答和 2 份随机采样的首答。没有对话模板的基座加上 `--profile plain`。做单次贪心评测时，去掉 `--samples 3 --greedy-first --temperature 0.75`。

```bash
codeforge predict --model models/base --input questions.jsonl \
  --samples 3 --greedy-first --temperature 0.75 --seed 17 \
  --batch-size 8 --max-input-tokens 8192 --out first.jsonl
```

单机有多张已分配的 GPU 时，可以在首答或修复的 `predict` 命令上加 `--devices 4`，用一个进程启动四个模型副本。每张卡需放得下完整模型和一个批次。主进程先按统一规则分批，再把完整批次分给各卡，最后按输入顺序合并。每批的采样种子与卡号无关。中断后保留 `.partial` 目录，用相同的参数和卡数加 `--resume`。命令会报告复用的批次数和实际参与生成的副本数。详见[多卡推理](batch-inference.md#use-multiple-gpus-on-one-host)。

[24 条首答与 24 条固定修复请求的实测](../recipes/codeforge-coder-3b/results/generic/prediction.md#what-changes-when-complete-batches-run-on-different-gpus)中，3B 首答从单卡的 157 秒降到四卡的 122 秒，修复从 175 秒降到 127 秒。计时包含进程启动和模型加载。保持分批方式不变，三种卡数的输出一致。四卡占用的总 GPU 时间约为单卡的三倍。若有多组独立短实验，可以优先让每张卡分别跑一组，按实际吞吐决定是否增加单组卡数。

把 `first.jsonl` 及其 `.meta.json` 一起传回判题机。保留首答结果，只为公开样例失败的程序导出修复请求。如果没有符合条件的失败记录，直接使用 `judged.jsonl` 作为最终结果。

```bash
codeforge judge --tasks private/tasks.jsonl --input first.jsonl --workers 2 --out judged.jsonl
codeforge prepare-requests --tasks private/tasks.jsonl \
  --first-verdicts judged.jsonl --out failures.jsonl
```

只把 `failures.jsonl` 发到推理机。每个请求包含原题、原始错误程序、公开反馈和试次编号。推理机运行 `codeforge predict --model models/base --input failures.jsonl --out retry.jsonl`。将 `retry.jsonl` 和 `retry.jsonl.meta.json` 一同传回判题机。

```bash
codeforge judge --tasks private/tasks.jsonl --input retry.jsonl \
  --first-verdicts judged.jsonl --workers 2 --out complete.jsonl
codeforge build-data --input complete.jsonl --out train
```

判题机核对原始错误程序和反馈，只执行重试程序。开发集和测试集用 `evaluate` 做评估。批量预测中断后，保持模型、输入、参数和输出路径不变，追加 `--resume` 即可复用已完成的批次。显存紧张时可以减少 `--batch-size` 或 `--max-input-tokens`，改参数后换一个输出文件。对照实验应固定批次设置。[24 道训练题上的实测](../recipes/codeforge-coder-3b/results/generic/prediction.md)显示，即使采用贪心解码，改变批次也可能改变生成结果。[完整说明](batch-inference.md)

给 `codeforge predict` 加上 `--diagnostics`，命令会汇总生成的 token 数和停止原因。`output_tokens` 统计所有生成，`invalid_tokens` 只统计没能提取出程序的输出。`stops` 和 `invalid_by_stop` 分别统计全部输出和无效输出的停止原因。只计到停止标记，排除输入和后续填充。恢复任务时保持这个选项不变，汇总会包含已恢复的批次。

- `limit` 表示用完生成预算仍未出现停止标记。`eos` 和 `fence` 分别表示遇到结束符和代码块结尾，即使它们恰好出现在最后一个允许生成的位置。`other` 表示提前结束且没有识别到终止标记。
- 比如 `qwen35-direct` 在代码块闭合前就生成了结束符，这一条会计入无效输出。成功提取出的程序也有可能运行失败。两者都要保留在评测分母中。若要增加生成上限，在开发集单独做对照并保持各组预算相同。

### 固定正确代码，只改变训练提示

如果想知道模型是否过度依赖错误代码，先用 `build-data --sft-source repair` 导出一份通过测试的修复样本。用同一份文件从同一基座分别训练三次。`train --sft-context repair` 保留题面、错误代码和公开反馈，`problem` 只保留题面，`balanced` 将两种提示各分配一半，每道题内相差最多一条。三个设置都使用普通交叉熵，关闭编辑加权和复制惩罚。

三组的目标程序都来自成功的修复。即便训练时只展示题面，也不能把这些样本算作模型真实的独立首答。比较前先核对 `training.json` 中的目标程序摘要、监督 token 摘要和更新步数，再分别看开发集首答、固定错误修复和最终通过数。[完整命令](training.md#hold-the-target-programs-fixed)

偏好差距拉开时，正确程序的生成概率也可能一起降低。可用 `--preference-loss dpop --dpop-lambda 5` 测试 DPO-Positive，只对低于初始值的正例增加惩罚。参考值是答案 token 的对数概率之和。用 `score-pairs` 对同一批程序分别计分，再用开发题检查首答和修复。详见[公式与例子](baseline-notes.zh-CN.md)和[三组对照命令](preference-experiments.md#protect-the-chosen-answer)。

如果手上已有 SFT 适配器和同题偏好对，可以用[对照脚本](preference-experiments.md#compare-dpo-rpo-and-simpo)从同一个起点分别训练 DPO、RPO、SimPO。使用 `--seeds 17 29 43` 会依次训练九份适配器。`--dry-run --check-tokens` 先列出每个条件的序列长度和更新次数。`--checkpoint-every 25` 每隔 25 步保存状态，中断后用 `--resume` 续跑。比较三种方法时请在同一批开发题上看通过率，各目标的训练损失尺度不同。

如果已经准备好修复数据，可以直接运行[多种子训练脚本](../examples/matched_sft.py)。默认每个种子按顺序训练三份独立适配器。先加 `--dry-run` 检查输入，确认后去掉这个参数开始训练。中断后使用 `--resume` 继续。3B 模型的分机推理和判题命令见[完整对照流程](../recipes/codeforge-coder-3b/contexts.md)。

```bash
python examples/matched_sft.py --model models/base --data runs/repairs/sft.jsonl \
    --batch 8 --seeds 17 29 43 --out runs/prompts --dry-run
```

### 首答训练该用什么样的正确代码

把一次成功修复当成标准答案时，去掉错误程序和反馈后，它仍然是一份看过错误才写出的代码。为了检验答案来源的影响，可以固定每一行的题目，在相同的题面提示下，分别监督原来的修复答案和一份独立生成、通过同一套测试的首答。保留纯修复组作参照。

[数据构建和训练脚本](solution-sources.md)会按题目和 Python 语法树去重，排除已用于训练的程序，按代码长度配对，先做 SFT，再使用同一份偏好数据做 RPO。在 3B 实验里，1,824 条样本中有 682 条匹配成功，涉及 339 道题。替换前后两组输入均为 888,916 个 token，答案总量只差 14 个 token。单条答案仍有长短差异，详见[样本核验](../recipes/codeforge-coder-3b/results/targets/data-audit.json)。

这项补充实验有 3 种数据构成，每种跑 3 个种子，每轮 SFT 都接一轮 RPO。18 次训练共更新 1,548 步，成功训练累计使用 6,082 个 A100 卡秒，未计数据生成和判题。在仓库根目录运行 `python3 -BS recipes/codeforge-coder-3b/verify_targets.py` 可复核父权重、输入摘要、步数和学习率记录，无需安装深度学习依赖。

### 读懂评测与选型

每个候选模型先独立解题，只在公开样例明确失败时重试一次。开启 `fixed_repairs: true` 后，还会单独给每个候选模型同一批基座错误程序和公开反馈，便于区分首答变化和修复能力变化。只有隐藏测试失败、输出无效的程序都不获得重试。

可选的 `select` 只用于严格匹配的开发集对照。默认要求最终通过率提高、首答通过率不降、首答超时率不上升。阈值单位都是百分点。没有候选满足条件时保留基线。推荐依据是本次观测值，仍需结合配对区间判断稳定性。测试集只能在独立评测配置里评估已固定的模型。

若希望首答进步时保住修复能力，可以在 `select` 中写入 `{"metric":"first_rate","max_fixed_repair_drop_pp":0}`。在线实验同时打开 `evaluation.fixed_repairs`。这样会让每个候选模型修复基线的同一批公开错误，先计算每道题的修复率，再对有错误的题等权平均。即使候选的首答更好，题均修复率下降也会被排除。基线没有可重试的错误时，无法检验这项条件，仍保留基线。

离线回放要为每个检查点提供 `fixed` 文件，解码记录要明确标出适配器身份。`report.json` 中的 `selection.decisions` 会给出每个候选的题均修复率变化和未入选原因。省略该选项时沿用原规则。[配置与统计示例](experiments.md#protect-repair-skill-while-improving-first-answers)

默认基线是裸基座。用 `baseline_adapter` 可以指定另一个已训练的首答模型。开启 `fixed_repairs` 后，报告里的 `fixed` 表示基线先答、候选模型修复，`comparisons` 表示各模型自己答、自己修。自动选型只比较后一组。可直接修改[两阶段对照配置](../examples/experiments/two-stage.json)。

如果只想跑一个组合，`codeforge run` 可以让两份投影配置相同的 CodeForge LoRA 共用同一个基座。`--adapter` 负责首答，省略时用裸基座。公开用例失败时，工具切换到 `--retry-adapter` 指定的模型。下一题会切回首答模型。两份权重需要匹配相同基座，且不会叠加。运行前准备好[隔离判题环境](judge.md)。

```bash
codeforge run --model models/Qwen2.5-Coder-3B-Instruct --profile coder-3b \
    --adapter adapters/solver --retry-adapter adapters/repairer \
    --tasks tasks.jsonl --split dev --temperature 0 --samples 1 \
    --out runs/solver-then-repairer.jsonl
```

报告会分别给出公开样例超时和通过公开样例后的超时。比较第二次提交时，`repair` 看题面、原程序和反馈，`rewrite` 看题面和反馈，`resample` 只看题面。两组失败输入和重试位置一致时才报告配对重试变化。只有两组都使用 `repair` 时才把它称为固定错误修复效果。

默认网页不包含题面、源代码和测试用例。启用 `evaluation.include_code` 后会展示少量代码差异。JSON 报告可能带有题号，训练目录含原始数据，请在分享前检查。更多参数见[实验配置说明](experiments.md)。

### 偏好差距变大，正确答案的概率也一定会升高吗？

不一定。假设正确与错误答案的平均对数概率从 −1、−2 变成 −1.5、−3，差距从 1 增加到 1.5，正确答案本身的平均对数概率反而降低了。用 [`codeforge score-pairs`](evaluation.md#score-fixed-preference-pairs) 在训练前后对同一批答案打分，传入 `--reference` 后读取 `summary.json`。

`change.task_mean` 先对同题的多个偏好对求平均，再对题目求平均。`chosen_per_token` 和 `rejected_per_token` 分别表示两种答案的平均对数概率变化。`margin_up_chosen_down` 统计每个 token 的偏好差增大、正确答案分数同时变低的比例，分母包含所有样本。该命令不执行程序。模型能否答对新题，仍需用独立题目生成和判题。

[3B 模型的实际打分结果](../recipes/codeforge-coder-3b/results/likelihood/zh-CN.md)也出现了这种情况。只给题面时，DPO 组的正例平均分下降 0.04419，负例下降 0.10542，分差反而增加 0.06123。报告同时列出了四种训练方法在题面和修复提示下的两侧得分。

### 比较多个训练种子

每个 `--pair` 后依次填训练种子、基线判题文件、候选模型判题文件。保留对应的 `.meta.json`。下面用两次训练演示，固定推理参数，对比同一批开发题。`--seed` 只控制区间估计的随机抽样。

```bash
codeforge compare-seeds \
    --pair 17 runs/dpo17/own.jsonl runs/rpo17/own.jsonl \
    --pair 29 runs/dpo29/own.jsonl runs/rpo29/own.jsonl \
    --bootstrap 10000 --seed 17 --out runs/dpo-vs-rpo
```

若要比较修复能力，每个种子再加一组 `--fixed 17 runs/dpo17/fixed.jsonl runs/rpo17/fixed.jsonl`，所有组共用原程序、判题结果和公开反馈。首答和修复记录都要覆盖完整题目，包括无法重试的题目。题目来自同一场比赛时，可用 `--groups contests.json` 把相关题目放在一起抽样。映射文件形如 `{"sum":"round1","sort":"round1","maze":"round2"}`，需覆盖本次评测的全部题号。

[三种子实例](../recipes/codeforge-coder-3b/results/preferences/paired-seeds.json)中，RPO 比 DPO 多解出 15 个题次，另有 13 个题次退步，合计从 99/528 变为 101/528。按比赛配对抽样，最终通过率变化为 +0.38 个百分点，95% 区间为 −1.95 到 +2.61。区间反映题目抽样的波动，训练波动需另外看每个种子的结果。详见[配对条件与统计口径](evaluation.md#compare-multiple-training-seeds)。

### 擅长修复基座错误的模型，也能修好新模型的错误吗？

`codeforge compare-seeds --retry-transfer` 会分别计算同一对修复模型在两批错误上的变化。`--pair` 中两份结果必须来自完全相同的首答和公开反馈，只有修复模型可以变化。`--fixed` 则对同一批基座错误使用这两个修复模型。命令会核对权重摘要、题目、试次、测试摘要和判题参数。

例如，替换修复模型后，在当前模型的 80 个错误中多修好 4 个，在基座的 100 个错误中多修好 10 个。两边的修复率分别提高 5 和 10 个百分点，`repair_gain_gap_pp` 为 −5 个百分点。这个数表示修复收益随错误来源变化的程度。最终通过率仍按全部作答计算。详见[命令和统计定义](evaluation.md#does-a-better-repairer-help-a-different-solver)。

### 把训练好的 LoRA 拷到另一台机器

PEFT 自动生成的说明和配置可能包含本地路径。用 [export-adapter](training.md#move-a-trained-adapter-to-another-machine) 检查训练记录与权重是否匹配，导出原始权重、精简配置和校验文件。命令只在本机运行。请填写实际使用的基座标识，另行记录基座版本。[Qwen3.5 导出示例](qwen35.md#export-an-adapter)适用于标准 LoRA。PEFT 0.19 新增的两个可选配置字段可以为空，启用对应变体的适配器仍会被拒绝，避免导出后丢失推理所需设置。

```bash
codeforge export-adapter --adapter runs/repair/train-dpo/adapter \
    --base-id Qwen/Qwen2.5-Coder-3B-Instruct --out adapters/portable
```

## 先试已训练的 3B 模型

[Hugging Face 权重](https://huggingface.co/shiyunliu/CodeForge-Coder-3B) · [中文训练与评测指南](../recipes/codeforge-coder-3b/zh-CN.md) · [数据选择与核验](../recipes/codeforge-coder-3b/data.md)

**Built with Qwen**。约 14 MB 的 CodeForge-Coder-3B 是原项目最终的 LoRA 适配器，叠加到 Qwen2.5-Coder-3B-Instruct 上即可使用。它先学习修复错误，再用 GRPO 按执行结果训练，最后通过 2,048 对独立首答做偏好训练。按[基座许可](https://huggingface.co/shiyunliu/CodeForge-Coder-3B/blob/main/LICENSE.txt)，模型仅供非商业研究和评测。

使用 `--profile coder-3b` 可以复用原实验的提示词、代码块起始标记和训练设置。

### 109 道题上，模型进步在哪里？

同一批 109 道 Codeforces 题，每题首答 9 次。基座通过 45/981 次，适配器通过 **79/981** 次，允许修复一次后分别通过 45 和 **90** 次。适配器首答超时也从 36 次升到 109 次。单独让两个模型修复基座的 854 次公开失败，基座修对 0 次，适配器修对 12 次。[中文报告](../recipes/codeforge-coder-3b/results/zh-CN.md)列出了覆盖题数、题均修复率和不确定性。

下载源码后，在仓库根目录执行以下命令，即可从匿名数据复算表格和 95% 区间。只需要 Python 3.9 及以上版本。

```bash
R=recipes/codeforge-coder-3b
python3 "$R/summarize.py" "$R/results/contest-counts.json"
```

### 首答和修复分工有什么效果？

另一组 [176 道开发题的实验](../recipes/codeforge-coder-3b/results/dev/zh-CN.md)中，GRPO 首答通过 24 道，自己修对 1 道。让已公开的 DPO 修复同一批 146 份错误，它修对 11 份，组合最终通过 35 道。报告同时列出新训练模型的首答、修复和超时情况，以及六种重试设置的对照。可用以下命令复算这组开发集差异。

```bash
R=recipes/codeforge-coder-3b
python3 "$R/matrix.py" --counts "$R/results/dev/dev-matrix.json" --compare grpo/dpo grpo/grpo
```

## 一次离线体验

安装基础版只需 Python 3.9 或更高版本。以下命令适用于 macOS 和 Linux。

如需离线安装，可以从 [Releases](https://github.com/zhujianxunshan/CodeForge-RL/releases) 下载对应版本的 wheel，再执行 `python -m pip install --no-index 文件名.whl`。本页命令对应当前源码版本。

```bash
git clone https://github.com/zhujianxunshan/CodeForge-RL.git
cd CodeForge-RL
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
codeforge demo --out runs/demo
cat runs/demo/evaluation/report.md
```

安装后，演示不需要网络、模型、GPU 或 Docker。每次运行请选择新的输出路径，工具会拒绝覆盖已有结果。

演示包含 **5 道自编题和 10 次手写首答**，判题结果由 Docker 实际执行得到。用这些例子可以检查文件格式和筛选逻辑。演示分数不能代表任何模型的能力。

| 输出 | 内容 |
| --- | --- |
| `runs/demo/tasks.jsonl` | 题面、数据划分、公开用例和隐藏用例 |
| `runs/demo/candidates.jsonl` | 首答和可选的修复代码 |
| `runs/demo/trajectories.jsonl` | 判题状态和可用于修复的公开反馈 |
| `runs/demo/train/sft.jsonl` | 3 条监督样本，包括独立首答和成功修复 |
| `runs/demo/train/dpo.jsonl` | 2 对来自同一道题、长度接近的正确与错误首答 |
| `runs/demo/train/grpo.jsonl` | 2 个含公开反馈的错误程序，训练时重新采样并执行 |
| `runs/demo/train/review.jsonl` | 1 道尚无可用正解的题目，留待人工复核或补采样 |
| `runs/demo/evaluation/` | 分训练、开发、测试集输出 HTML、Markdown 和 JSON 报告 |

以第一题为例，题目要求输入整数并输出两倍。一个首答误写成乘三，收到“输入 2，预期 4，实际 6”的反馈后改对。另一个首答直接写对。前者能提供修复训练输入，后者能教模型独立解题。两个首答还可以组成一对偏好数据。

## 用自己的数据

每行写一道题，保存为 UTF-8 编码的 `tasks.jsonl`。同一题内的测试输入要互不重复，`split` 取 `train`、`dev` 或 `test`。隐藏测试不会进入提示词。

```json
{"id":"double","split":"train","problem":"读入整数 n，输出它的两倍。","public":[{"input":"2\n","output":"4\n"}],"hidden":[{"input":"-7\n","output":"-14\n"}]}
```

如果已有获授权的 CodeContests 本地 JSONL 文件，可用下面的命令按数据划分导入。示例每个划分最多取 20 道可用题，移除 `--limit` 可读取全部。导入器默认使用公开和私有用例，不导入参赛者提交。需要先排除交互题、多解题或依赖特殊判题器的题目。详见[导入格式](collection.md#import-a-local-codecontests-export)。

```bash
codeforge import-codecontests --train train.jsonl --dev valid.jsonl --test test.jsonl \
    --limit 20 --out runs/catalog.jsonl
```

如果已有模型生成的程序，按下面的格式写入 `candidates.jsonl`。同题的 `trial` 不得重复。程序字段直接写 Python 源码。

```json
{"id":"double","trial":0,"first":"print(int(input()) * 3)","repair":"print(int(input()) * 2)"}
{"id":"double","trial":1,"first":"print(int(input()) * 2)"}
```

判题前在独立、可清理的环境里准备 Docker 和可信 Python 镜像。每个用例在新容器中执行，禁用外网、限制内存和进程数。容器共享宿主机内核，处理不可信代码时应使用专用虚拟机，避免放入凭据或私人文件。判题器不会在 Docker 失效时改用本机执行。

```bash
docker pull python:3.12-alpine
codeforge validate --tasks tasks.jsonl
codeforge judge --tasks tasks.jsonl --input candidates.jsonl --out runs/judged.jsonl
codeforge build-data --input runs/judged.jsonl --out runs/train
codeforge evaluate --input runs/judged.jsonl --out runs/report
```

只用 `train` 生成训练数据。程序按 Python 语法树去重，判题结果矛盾的程序会被跳过。仅在公开用例失败时提供一次修复机会。通过公开用例但在隐藏用例上出错的程序不会收到隐藏信息，也不会触发修复。

## 在 CPU 上验证完整训练流程

推荐 Python 3.11 或 3.12。只有 CPU 时，可以先试一个完整的监督微调和偏好训练示例。

```bash
python -m pip install '.[train]'
sh examples/check_prepared.sh
```

[这个示例](../examples/check_prepared.sh)在本地初始化一个微型模型，导入两条自己编写的偏好对，预检分词长度，再做 SFT 和 DPO。它会核对训练步数和父权重，使用 `--resume` 重新打开已完成的训练，最后分别计算两版模型对相同答案的打分。结果保存在 `runs/prepared-cpu/score-dpo/summary.json`。无需下载模型，也不执行数据里的程序。再次运行时可以给脚本传入一个新目录。

如果还想测采样、判题和 GRPO，先在隔离环境里准备 Docker 和上面的镜像，再从仓库根目录运行。

```bash
python -m pip install -e '.[train]'
sh examples/check_cpu.sh
```

脚本在本地初始化微型 Qwen2 模型，让它记住一道题的两个候选程序，再执行采样、容器判题、数据筛选、SFT、DPO、GRPO 和固定首答复测。它会检查各阶段的适配器权重确实变化。无需下载预训练模型。若硬件或依赖版本导致采样全对或全错，GRPO 会跳过没有奖励差异的组。这个测试只检查软件流程。

如需核对迁移前后的训练计算，请使用[数值对照脚本](training.md#cross-check-the-research-implementation)。脚本在 CPU 上以 12 个随机种子生成小型网络和合成输入，比较两套代码的 SFT、DPO 损失及梯度，再比较 GRPO 连续两步更新后的参数。它会导入指定的原项目代码。此项检查无需模型权重或 Docker。

## 拿到现成训练集时先核对标签

[导入工具](import-data.md)支持 JSON、JSONL、CSV 和 Parquet 题库。已准备好监督微调、偏好对和强化学习样本时，可以用 [verify-data](verify-data.md) 把样本关联回训练题目，并在隔离环境重新运行。它会去重、替换过期的公开反馈、剔除不再成立的正负标签，记录按原因统计的删除数量。先加 `--dry-run` 检查工作量。正式执行需要专用 Docker 判题机。测试和错误轨迹应留在本地。

```bash
codeforge verify-data --tasks private/tasks.jsonl --sft private/sft.jsonl \
    --dpo private/dpo.jsonl --out runs/check --dry-run
```

已有 LoRA 时，实验文件中的 `starting_adapter` 决定采集和续训的起点。`baseline_adapter` 单独决定评测对照。想测继续训练带来的增益，可以把两项都设为原适配器路径，并去掉第一阶段的 `rank`。

## 训练自己的模型

如果聊天模型经常在代码块前后添加解释，可以单独比较 `--profile fenced`。该选项在助手回复开头预填 Python 代码块标记，训练时只对后面的代码、结束标记和 EOS 计算目标损失。生成和 GRPO 仍要求代码块完整闭合，未闭合的输出按无效处理。请先在小批训练题上观察格式，再用独立题目评测正确率。训练和推理要使用相同的提示格式。

准备带 EOS 的本地分词器和 safetensors 权重。没有聊天模板时，训练与生成都用 `--profile plain`。新建 LoRA 优先匹配 `q_proj` 和 `v_proj`，通用模式也识别部分融合投影。参见[模型兼容说明](training.md#choose-a-model-profile)。示例显式选用 CPU，3B 模型在 CPU 上做全流程训练会很慢，也需要较多内存。实际选择设备时请评估资源。

```bash
MODEL=models/Qwen2.5-Coder-3B-Instruct
codeforge run --tasks tasks.jsonl --split train --model "$MODEL" --device cpu \
    --samples 4 --out runs/collected.jsonl
codeforge build-data --input runs/collected.jsonl --out runs/selected
codeforge train --method sft --model "$MODEL" --tasks tasks.jsonl --device cpu \
    --data runs/selected/sft.jsonl --out adapters/sft
```

- SFT 默认交替选取正确首答和成功修复。训练修复样本时，默认给改动位置 4 倍权重，并在首个分歧位置惩罚照抄旧代码。
- DPO 对比同题的独立正确首答和错误首答。用训练前的模型预先计算参考分数，节省一份模型驻留内存。
- GRPO 对每个输入重新生成一组程序，在训练题上判题，以是否完全通过作为奖励。全组奖励相同则跳过。整次训练没有有效更新时不会保存适配器。

采集被中断时可以用同一命令追加 `--resume`。单独调用 `train` 时，在最后一个 epoch 后保存适配器。需要阶段内恢复时，请使用带 `checkpoint_every` 的 `experiment` 配置。三种训练方式可以分开使用，先检查 `counts.json` 中对应样本是否充足。

要排查模型是否偏向修复，可以用同一份判题记录，分别指定 `build-data --sft-source first`、`repair` 和 `mixed`，输出到三个目录。它只改变 SFT 选择，另外三份文件保持一致。查看 `audit.json`，核对入选的首答、修复、两者覆盖的题数和缺失测试指纹的记录数。混合模式不会强行凑成一比一。对照训练时还应控制更新步数和训练预算。[完整示例](data.md#compare-first-answer-repair-only-and-mixed-sft)可直接在自编样例上运行。

每个适配器目录包含 `training.json`，记录超参数、依赖版本、训练数据指纹和适配器权重校验值。GRPO 还记录执行通过数和有效分组数。正式实验应另行记录基座模型的准确版本。分享适配器前请检查 PEFT 自动生成的模型卡和配置文件，其中可能含有本地路径。

### 首答退步时，如何检查监督训练

先保留同一个基座、同一份训练文件和采样顺序，比较原学习率和较小的学习率。保持其他条件一致，再在 `codeforge train --method sft` 后加入下表的参数。完整用法见[首答训练对照](first-answer-kl.md)。

| 训练方式 | 额外参数 |
| --- | --- |
| 交叉熵 | `--sft-loss ce` |
| 动态微调（DFT） | `--sft-loss dft` |
| DFT 加均匀位置约束 | `--sft-loss dft --first-kl 1 --first-kl-mode uniform` |
| DFT 加开头位置约束 | `--sft-loss dft --first-kl 1 --first-kl-mode prefix` |

[DFT 论文公式 9](https://arxiv.org/html/2508.05629v1#S3.E9) 用当前模型对目标 token 的预测概率调整梯度，权重本身不求导。这里保留了已有的编辑权重与复制惩罚。设 `--edit-weight 1 --copy-penalty 0` 可以单看动态加权的作用。

首答约束只用于从基座新建的 LoRA。固定正确答案的前文，比较基座和训练模型在同一位置的全词表概率，用正向 KL 散度约束变化。默认每行最多取 16 个受监督位置，包括训练配置实际监督的结束标记。短答案全部取用。`uniform` 在整个答案上等距取点，`prefix` 从开头连续取点。两组的参考前向次数和受约束位置数可以在 `training.json` 中核对。

评测时分开看首答通过数、一次修复后的最终通过数以及固定错题上的修复率。教师强制下的 KL 变小，不能说明模型独立写出的程序一定更好。

### 同一个种子训练两次，权重一定相同吗？

不一定。固定随机种子可以控制初始化和训练样本顺序，浮点运算的顺序仍可能变化。希望复查同一台机器上的两次训练时，可以在 `codeforge train` 命令加 `--deterministic`，或在实验配置的训练阶段写入 `"deterministic": true`。CUDA 训练要在启动命令前指定 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，CPU 只需打开选项。

启用后，每个训练进程在本阶段关闭 cuDNN 自动测速，并要求 PyTorch 遇到已知没有确定性实现的算子时报错。训练可能变慢。请固定硬件、依赖、批次和输入顺序，对比 `training.json` 的损失轨迹和适配器摘要。这个选项无法消除判题超时波动，也不保证跨平台得到相同的权重。参见[命令示例](training.md#request-deterministic-training-operations)。

在[同一台 A100 服务器的重复实验](../recipes/codeforge-coder-3b/results/generic/determinism.md)中，默认设置下两次 SFT 的损失从第 2 步开始不同。使用严格算子后，57 步 SFT 和另两次 115 步 RPO 都分别得到逐步一致的损失和完全相同的权重文件。

### 对比训练方法

保持 `--method dpo`，用 `--preference-loss` 切换 `dpo`、`rpo`、`dpop` 和 `simpo`。[公式与论文](baseline-notes.zh-CN.md)列出了参考模型和长度归一化的差异。用 `build-data --dpo-context mixed` 或 `public`，可把部分或全部符合条件的错误首答和公开反馈放进提示词，让模型学习偏好正确解法而非照抄错误程序。这里的正确程序来自独立首答。

SFT 与偏好训练可试用 `--micro-batch-tokens 2560`。它在同一优化器批次内按长度分组，不截断样本。显存、舍入和训练结果可能变化。两组 128 条样本的 [A100 小规模计时](../recipes/codeforge-coder-3b/results/batching/README.md)中，SFT 从 24.48 秒降至 14.82 秒，DPO 从 55.48 秒降至 29.98 秒。

可以从[固定答案的提示词实验](../recipes/codeforge-coder-3b/results/contexts/zh-CN.md)了解为什么把修复记录改成首答格式可能导致退化，也可以从[固定错误的对照实验](../recipes/codeforge-coder-3b/results/extension/zh-CN.md)了解为什么同一批错误上修得更好，端到端正确率却可能持平。

### 区分原样复制和实际失败的重试

先用 `verify-data` 在隔离的判题机上重新执行程序。`examples/verified_preferences.py` 从同一批通过测试的解答构建三种提示，分别只给题目、给一半可见错误、给全部可见错误。`examples/expand_preferences.py` 支持为每道训练题补充一对经过验证的正负样本，并对比两类负例。一类是直接复制原来的错误程序，另一类是模型读完公开报错后实际改过、再次被判错的程序。只把真实观察到的报错放进提示。

如果同一道题有多条偏好对，可将部分重复监督换成其他经过验证的题目。详见[独立解题回放与等行数对照](rpo-replay.zh-CN.md)。在仓库根目录运行 `sh examples/check_replay.sh` 即可用 CPU 核对三种分配方式。

使用 `--method dpo --preference-loss rpo --rpo-anchor problem` 时，偏好损失仍比较同一条修复提示下的两个程序。额外的正确答案监督只看题目，用来检验模型能否在缺少报错时独立解题。这个设置会额外计算一次题面和正确答案。详见[训练命令和数据检查](preference-experiments.md)。

用 `codeforge recheck --sensitivity` 对原先通过和超时的程序去重，单进程重判。`sensitivity.json` 分开记录原始通过数、两次都通过的数量和复查结果。原先通过的首答如果复查时产生新的公开错误，就没有对应的真实重试。这类题会计入最终通过数的上下界之差。[复查指南](evaluation.md#estimate-how-much-a-rerun-could-change-the-result)列出了字段含义。

评估复制行为时，给两个模型相同的失败程序、公开反馈和重试机会。用 `codeforge evaluate` 比较两份修复结果。开发集报告的 `splits.dev.comparison.transitions.repairs` 是逐次配对的计数表，行代表原模型，列代表新模型。看 `copy_failed` 这一行就能区分原样复制失败后，有多少次改了代码仍然失败，有多少次改完真正通过。仅去掉首尾空白后比较文本。若原样复制也能通过，应复核超时、空白字符和执行稳定性。[命令与计数说明](evaluation.md#did-fewer-copies-turn-into-successful-repairs)

## 怎么判断有没有进步

用独立开发集分别运行基座和训练后的模型，保持题目、采样数、温度和执行限制一致。然后执行下列命令。

```bash
codeforge evaluate --baseline runs/base.jsonl --input runs/tuned.jsonl \
    --strict --bootstrap 2000 --out runs/compare
```

请把每份生成结果与同名的 `.meta.json` 一起保存。严格模式会核对测试指纹、提示模板、温度、随机种子、生成长度上限、判题镜像、并发数、超时限制和重试机会。两版模型各自重试全部可见错误即可，错误总数可以不同。缺少记录的旧文件仍能去掉 `--strict` 做描述性比较，报告会提示哪些条件无法确认。

如果每题独立采样了 8 次，可以在 `codeforge evaluate` 后加 `--pass-at 1 2 4 8`，也可以在实验配置的 `evaluation` 中写 `"pass_at": [1, 2, 4, 8]`。报告按题平均，估计从随机首答里选 k 次、至少有一次通过的概率。普通采样保留全部首答。3B 批量脚本会额外生成一次贪心首答，工具读取解码记录后会将它剔除。修复不计入该指标，空答案仍算失败。缺少采样记录或各题次数不齐时会报错，避免把不同口径的结果混在一起。

要检查机器负载是否影响判题，可以在隔离的判题机上执行以下命令。先看去重后有多少程序，确认后去掉 `--dry-run` 运行。若只关心首答超时，加上 `--first-only --status timeout`。

```bash
codeforge recheck --tasks tasks.jsonl --run base=runs/base.jsonl \
    --run tuned=runs/tuned.jsonl --out runs/stability --dry-run
```

`recheck` 使用原镜像和原时限，单进程复判首答与重试中通过或超时的程序。同题同测试、源码完全相同的程序只运行一次。`summary.json` 中 `groups` 按去重程序统计，`policies` 按原始尝试统计。`confirmed_final_passes` 只保留两次判题都通过的结果。原先超时、复判通过的情况单独记录，原分数和重试机会保持不变。运行中断后可用 `--resume` 继续。

报告分别给出首答和最终通过率、首答和最终覆盖率、超时率和原样复制率。若要比较修复能力，可以先单独保存可信的首答判题结果，让两版模型对同一批可见失败作答。使用 [`judge --first-verdicts`](evaluation.md#freeze-the-original-verdicts-for-a-controlled-replay) 固定首答，仅对新提交的重试程序判题。只有两边的首答、判题反馈和重试位置完全相同时，才会计算题均修复率变化。

还可以追加 `--strategy resample`，让模型在相同失败位置只看题面再写一次，与读报错修复做对照。工具会单独标记重写结果，避免将其当成修复样本。`--bootstrap 2000` 会按整道题成对抽样 2,000 次，给出变化量的 95% 区间。同一道题的多次作答一起参与抽样。少于两道符合条件的题时省略区间。

更多示例见[数据采集](collection.md)、[样本筛选](data.md)、[训练参数](training.md)、[成对评测](evaluation.md)和[判题隔离](judge.md)。仓库包含 MIT 许可的工具代码及自编示例，外部题库、模型权重和历史提交需要自行取得相应使用授权。

### 后来又拿到一组隐藏用例，如何复核通过的程序？

在原来的判题环境里，给原题库配一个补充文件。补充文件只需要覆盖有新增测试的题，题号、题面、分区、比较方式和输出上限保持一致。`public` 设为空列表，`hidden` 只放新增的测试。程序会拒绝重复的输入，并把同题同代码合并判一次。

```bash
codeforge audit-passes --tasks original.jsonl --extra-tasks additional.jsonl \
    --run base=runs/base.jsonl --run tuned=runs/tuned.jsonl \
    --out runs/additional --dry-run
```

先检查覆盖量，再在隔离判题机上去掉 `--dry-run`。只检查原先通过的程序，沿用原判题镜像和时限，单进程执行。不会重新生成程序或引入新的重试。中断后加 `--resume` 恢复。结果保留原分，分开显示两套用例都通过的次数、没有新增测试的次数和新增失败的原因。`retained` 包含未覆盖的原通过程序，`passed_both` 只统计两次都通过的程序。详见[计算示例](evaluation.md#audit-passes-with-additional-cases)。

## 上卡前检查训练长度

在单阶段命令 `codeforge train` 末尾加 `--dry-run`。本机只需训练依赖、基座配置和分词器，可查实际提示和答案的 token 总数、中位数、95 分位及最大长度。SFT 和 DPO 还会给出优化步数，GRPO 则给出计划采样数和最多生成的 token 数。它不会加载权重、启动判题或写入适配器。`experiment --dry-run` 用来查看整体流程，两者用途不同。参见[命令和计算口径](training.md#check-token-lengths-before-loading-weights)。

## 增加题目还是重复已有样本

如果可用题目集中在模型本就容易解出的部分，可以做[等样本量的题目覆盖对照](task-coverage.md)。固定修复数据，先比较 SFT 中加入新题和重复旧题，再从同一权重出发比较 RPO 是否需要增加偏好对覆盖的题目。脚本会检查判题记录、各题来源、训练预算和父权重。

## 如何判断模型为什么少照抄了

[首个分歧位置分析](preference-experiments.md#inspect-the-first-token-where-the-answers-differ)只读训练样本，不执行程序。固定一份通过测试的代码和一份公开失败的代码，把两段答案完全相同的开头交给模型，比较下一步选中参考答案、沿用原错误或选择其他 token 的概率。分别用纯题面、带错误与反馈的提示进行对照。模型实际生成时可能在更早的位置走向另一种解法，最终仍要用独立题和相同错误池测通过率。
