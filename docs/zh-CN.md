# CodeForge-RL 中文指南

[English](../README.md) · [示例报告](../examples/report.md) · [原始研究项目](https://github.com/zhujianxunshan/CodeRepair-PostTraining)

CodeForge-RL 用程序运行结果构建代码模型的训练数据，支持单设备 LoRA 微调和训练前后对比。它分别回答三个问题。

1. 只给题目，模型第一次能否写对？
2. 公开测试失败后允许修改一次，最终能多解对多少题？
3. 给两个模型完全相同的错误代码和报错，哪个更会修？

原来的 3B 项目发现，模型学会修复后，在部分外部题集上独立解题的表现下降。这个工具把成功首答、修复轨迹和同题正误答案分别筛选出来，方便复查不同训练方法对两种能力的影响。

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

## 一次离线体验

安装基础版只需 Python 3.9 或更高版本。以下命令适用于 macOS 和 Linux。

如需离线安装，可以从 [Releases](https://github.com/zhujianxunshan/CodeForge-RL/releases) 下载 wheel，在文件所在目录执行 `python -m pip install --no-index codeforge_rl-0.2.1-py3-none-any.whl`，然后直接运行 `codeforge demo --out runs/demo`。从源码安装则按下面的步骤操作。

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
| `runs/demo/evaluation/` | 分训练、开发、测试集输出 Markdown 和 JSON 报告 |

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

推荐 Python 3.11 或 3.12。先准备 Docker 和上面的镜像，然后从仓库根目录运行。

```bash
python -m pip install -e '.[train]'
sh examples/check_cpu.sh
```

脚本在本地初始化微型 Qwen2 模型，让它记住一道题的两个候选程序，再执行采样、容器判题、数据筛选、SFT、DPO、GRPO 和固定首答复测。它会检查各阶段的适配器权重确实变化。无需下载预训练模型。若硬件或依赖版本导致采样全对或全错，GRPO 会跳过没有奖励差异的组。这个测试只检查软件流程。

如需核对迁移前后的训练计算，请使用[数值对照脚本](training.md#cross-check-the-research-implementation)。脚本在 CPU 上以 12 个随机种子生成小型网络和合成输入，比较两套代码的 SFT、DPO 损失及梯度，再比较 GRPO 连续两步更新后的参数。它会导入指定的原项目代码。此项检查无需模型权重或 Docker。

## 训练自己的模型

准备有聊天模板、EOS 和 safetensors 权重的本地模型。新建 LoRA 适配器要求注意力层包含 `q_proj` 和 `v_proj`。示例显式选用 CPU，3B 模型在 CPU 上做全流程训练会很慢，也需要较多内存。实际选择设备时请评估资源。

```bash
MODEL=models/Qwen2.5-Coder-3B-Instruct
codeforge run --tasks tasks.jsonl --split train --model "$MODEL" --device cpu \
    --samples 4 --out runs/collected.jsonl
codeforge build-data --input runs/collected.jsonl --out runs/selected
codeforge train --method sft --model "$MODEL" --tasks tasks.jsonl --device cpu \
    --data runs/selected/sft.jsonl --out adapters/sft
```

- SFT 同时保留正确首答和成功修复。默认给改动位置 4 倍权重，并在首个分歧位置惩罚照抄旧代码。
- DPO 对比同题的独立正确首答和错误首答。用训练前的模型预先计算参考分数，节省一份模型驻留内存。
- GRPO 对每个输入重新生成一组程序，在训练题上判题，以是否完全通过作为奖励。全组奖励相同则跳过。整次训练没有有效更新时不会保存适配器。

采集被中断时可以用同一命令追加 `--resume`。训练在最后一个 epoch 后保存，尚不支持恢复优化器状态。三种训练方式可以分开使用，先检查 `counts.json` 中对应样本是否充足。

每个适配器目录包含 `training.json`，记录超参数、依赖版本、训练数据指纹和适配器权重校验值。GRPO 还记录执行通过数和有效分组数。正式实验应另行记录基座模型的准确版本。分享适配器前请检查 PEFT 自动生成的模型卡和配置文件，其中可能含有本地路径。

## 怎么判断有没有进步

用独立开发集分别运行基座和训练后的模型，保持题目、采样数、温度和执行限制一致。然后执行下列命令。

```bash
codeforge evaluate --baseline runs/base.jsonl --input runs/tuned.jsonl \
    --strict --bootstrap 2000 --out runs/compare
```

请把每份生成结果与同名的 `.meta.json` 一起保存。严格模式会核对测试指纹、提示模板、温度、随机种子、生成长度上限、判题镜像、并发数、超时限制和重试机会。两版模型各自重试全部可见错误即可，错误总数可以不同。缺少记录的旧文件仍能去掉 `--strict` 做描述性比较，报告会提示哪些条件无法确认。

报告分别给出首答和最终通过率、首答和最终覆盖率、超时率和原样复制率。若要比较修复能力，可以先单独保存可信的首答判题结果，让两版模型对同一批可见失败作答。使用 [`judge --first-verdicts`](evaluation.md#freeze-the-original-verdicts-for-a-controlled-replay) 固定首答，仅对新提交的重试程序判题。只有两边的首答、判题反馈和重试位置完全相同时，才会计算题均修复率变化。

还可以追加 `--strategy resample`，让模型在相同失败位置只看题面再写一次，与读报错修复做对照。工具会单独标记重写结果，避免将其当成修复样本。`--bootstrap 2000` 会按整道题成对抽样 2,000 次，给出变化量的 95% 区间。同一道题的多次作答一起参与抽样。少于两道符合条件的题时省略区间。

更多示例见[数据采集](collection.md)、[样本筛选](data.md)、[训练参数](training.md)、[成对评测](evaluation.md)和[判题隔离](judge.md)。仓库包含 MIT 许可的工具代码及自编示例，外部题库、模型权重和历史提交需要自行取得相应使用授权。
