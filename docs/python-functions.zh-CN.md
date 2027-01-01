# 用私有测试评估 Python 函数

[English](python-functions.md) · [批量推理](batch-inference.md) · [隔离判题](judge.md)

有些题目要求补全函数，程序直接返回一个值。使用这条流程时，模型只能看见公开的函数声明、文档字符串和题目示例。判题机对每个回答运行完整的隐藏测试，不返回反馈，也不重试。

## 准备数据

输入文件支持 JSONL 和压缩的 JSONL.GZ。每条记录包含 `task_id`、函数名 `entry_point`、公开题面 `prompt` 和测试 `test`。下面这一行可以保存为 `my-functions.jsonl`。

```json
{"task_id":"toy-1","entry_point":"triple","prompt":"def triple(x: int) -> int:\n    \"\"\"Return three times the integer x.\"\"\"\n","test":"def check(candidate):\n    assert candidate(0) == 0\n    assert candidate(-8) == -24\n"}
```

题面应能通过 Python 语法解析并定义指定函数。测试中应定义接受一个位置参数的 `check(candidate)`，用断言验证结果。题面与测试各自限 64 KiB。导入只做结构检查，丢弃 `canonical_solution` 等多余字段。建议先在隔离环境中用参考实现检查测试质量。

```bash
codeforge import-functions --input my-functions.jsonl --split test \
  --out private/functions.jsonl
codeforge prepare-requests --tasks private/functions.jsonl --split test \
  --out exchange/requests.jsonl
```

只把 `requests.jsonl` 发往推理机。它包含题号、公开题面、函数名、数据划分和测试指纹。请自行确认公开题面中没有意外夹带答案。函数题和标准输入输出题分开运行。

## 生成并判题

在推理机上执行下列命令。测试基础模型时去掉 `--adapter`，保持其他生成参数相同，并更换输出文件名。函数标识会自动选择对应的指令。`fenced` 让模型从 Python 代码块开头继续生成，稠密版 Qwen3.5 可用 [`qwen35-direct`](qwen35.md)。

```bash
codeforge predict --input exchange/requests.jsonl --model "$MODEL" \
  --adapter "$ADAPTER" --profile fenced --device cuda --batch-size 32 \
  --max-input-tokens 32768 --max-new-tokens 768 --seed 71251 \
  --out exchange/predictions.jsonl
```

把预测和 `predictions.jsonl.meta.json` 一起送回[隔离判题环境](judge.md)。准备好本地 Docker 镜像后，在判题机中运行以下命令。请把题面、测试和回答都视为不可信代码。

```bash
codeforge judge --tasks private/functions.jsonl --input exchange/predictions.jsonl \
  --workers 3 --timeout 3 --out private/scored.jsonl
codeforge recheck --tasks private/functions.jsonl \
  --run candidate=private/scored.jsonl --out private/repeat
```

每个回答使用一个新容器，3 秒限制覆盖整套测试。模型可使用题面中的导入和辅助函数，须提交完整函数。测试端另行加载题面中的辅助函数，绑定被测函数，并在加载测试前把 Python 的随机种子设为 17。断言失败记为答案错误，未处理的异常记为运行错误。只有拿到完成标记才算通过。复判会对通过和超时的程序去重后重新执行，保留原始判定。

测试与候选程序在容器内共享解释器，独立命名空间只用于减少意外的名称冲突，无法防止恶意程序读取或篡改测试。请仅用于常规模型评测，勿公开原始判题文件。

[HumanEval](https://github.com/openai/human-eval) 采用相同的输入字段。本工具使用完整函数的对话指令，执行环境、答案提取和测试方式也与原始补全评测有差别。报告时应注明协议。公开题目可能出现在预训练数据中。
