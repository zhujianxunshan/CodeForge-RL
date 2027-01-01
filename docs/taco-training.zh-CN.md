# 从 TACO 构建代码训练集

[English](taco-training.md) · [导入自有数据集](import-data.md) · [判题环境](judge.md)

一道题往往有多份参考解，直接拿来训练可能引入错误标签。这个例子先用已有题库排除重叠，再筛选候选程序，最后通过隔离判题挑选训练样本。仓库只提供脚本和文件摘要。获取数据前请查阅 [TACO 数据卡及原始题目的使用条款](https://huggingface.co/datasets/BAAI/TACO/tree/d593ed0a2becbbc952230bb89be09189bf1056dc/ALL)。

## 1. 排除已用题目

将固定版本的 9 个训练分片按原文件名放在同一个目录中。在仓库根目录运行下面的命令。`--exclude` 可以多次使用，建议加入全部开发集、测试集和需要排除的旧训练题库。

```bash
python -m pip install '.[parquet]'
python examples/taco_training.py --shards private/taco/ALL \
  --exclude private/dev.jsonl --exclude private/test.jsonl \
  --exclude private/previous-train.jsonl --out private/candidates
codeforge validate --tasks private/candidates/tasks.jsonl
```

[脚本](../examples/taco_training.py) 在解析前逐一核对[每个分片](../examples/taco-train.json)的大小与 SHA-256，再以每批 32 条的方式读取七个字段。这个步骤不运行数据集脚本或参考解，也不下载模型。

- **题型**　保留五个来源的标准输入输出题，过滤需要补全函数的题、已识别的图片题、带链接的题、部分多解题和长度超出 120 至 4,096 字符的题面。
- **测试**　每题至少有四组不同的短输入及非空输出。去掉首尾空白后相同的输入若对应冲突答案，则排除该题。按摘要顺序最多取六组，第一组用作公开测试，其余作为隐藏测试。这是本例构造的划分，评分口径与原 TACO 评测有差异。
- **候选程序**　将参考解按摘要排序，保留第一份符合 Python 语法、长度、依赖及输入输出条件的程序。用 `ast.unparse` 统一格式，再复核语法树并去重。通过静态筛选的程序仍可能有错误或风险。
- **去重**　遇到 `cf/<contest>/<index>` 这种已有题目标识时，排除对应的整场 Codeforces 比赛。其他检查包括题目标识、所选完整测试集、归一化题面，以及字符五元组的 Jaccard 相似度是否达到 60%。候选池内部有重复时保留先出现的记录。对部分没有比赛标识的来源，按单道题分组。

查看 `summary.json` 中的剔除数量和题源分布。如果还要进一步划分训练与评测数据，先用 `groups.json` 将相关任务划到同一侧，再使用训练标签。翻译题、同题异名、部分测试用例重合、等价程序和预训练接触仍有可能漏检。

需要单独留出评测题时，在这里按[来源分组](import-data.md#reserve-source-groups-before-training)。下面的命令预留 272 组。请在看到模型分数前确定数量，并至少保留一个训练组。

```bash
codeforge split-tasks --tasks private/candidates/tasks.jsonl \
  --groups private/candidates/groups.json --references private/candidates/candidates.jsonl \
  --test-groups 272 --seed codeforge-p12 --min-percent 60 --out private/reserved
```

可选参数 `--references` 指向原始参考解文件。每道题必须有一条记录，且只包含 `id`、数值为零的 `trial`、`cases_sha256` 和 `first`。命令会逐题核对绑定关系。后续构建训练数据时使用 `train.jsonl` 和 `train-references.jsonl`，单独保管 `test.jsonl` 和 `test-references.jsonl`。验证参考解的通过率不能当作模型成绩。在项目额外筛选后的候选池上，此命令[复现了全部 1,711 道题的原有划分](../recipes/codeforge-coder-3b/results/coverage-replay/split-replay.json)。通用脚本不包含本项目的全部筛选条件。

## 2. 在隔离环境里验证参考解

只将 `tasks.jsonl` 和 `candidates.jsonl` 送到[专用判题环境](judge.md)。使用预先加载的镜像，避免挂载宿主目录、传入凭据或让提交程序访问网络。以下命令仅在该环境中执行。

```bash
codeforge judge --tasks tasks.jsonl --input candidates.jsonl \
  --out verdicts.jsonl --workers 3 --timeout 3
codeforge build-data --input verdicts.jsonl --sft-source first --out verified
```

检查 `verified/audit.json`。`verified/sft.jsonl` 中的程序通过了所选用例，仍可能在其他输入上出错。要构建偏好对，还需在相同训练题上采集模型回答，并[与参考解合并](import-data.md#use-solutions-already-in-the-dataset)。每题只有一个候选时，无法同时得到正例和负例。

## 3. 将训练与判题分开

只把训练所需的表传到训练环境，按[训练指南](training.md#train-on-your-data)核对数据划分、词元长度和模型模板。题库、隐藏测试和候选程序文件留在本地。通过判题的参考解数量反映数据产出，泛化能力需要在另外保留的题目上检验。

## 4. 检查留出题上的误通过

如果在训练前按来源分组预留了题目，可以从同一批数据里提取未使用的测试输入。仅使用预留组中标记为 `dev` 或 `test` 的题，保留原始题号、题面和测试顺序。已经参与训练的题不能改成留出题。每个需要保护的历史题库都单独传入 `--protect`。

```bash
python examples/taco_extra_tests.py --shards local/taco \
  --tasks private/holdout.jsonl --protect private/train.jsonl \
  --protect private/earlier.jsonl --out private/spare
```

脚本检查全部文件摘要及原题是否一致，每题最多留 12 个额外用例。去掉首尾或中间空白差异造成的重复、题面中出现的输入以及和其他题库重复的较长输入。生成的 `extra.jsonl` 仅供私下判题，此时尚未运行代码。先在隔离判题机用提前选定的参考解核验新用例，再对已通过的模型程序执行[额外测试](evaluation.md#audit-passes-with-additional-cases)。同时报告覆盖范围和失败数。具体规则见[补测方案](../recipes/codeforge-coder-3b/results/coverage-replay/extra-protocol.md)。
