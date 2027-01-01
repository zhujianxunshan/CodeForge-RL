# 用经过测试的局部改动生成偏好负例

[English](mutations.md) · [数据格式](data.md) · [对照实验设计](../recipes/codeforge-coder-3b/results/mutations/protocol.md)

如果正确程序多是短脚本，而错误程序多数定义了函数，模型可能把写法当成判断对错的线索。可以保留正确程序，只改一个词元，再运行原测试。例如把 `x < 3` 改成 `x <= 3`，只有边界值会触发差异。**只有实际判为答案错误的改动才有资格成为新负例。**

## 第一步，准备候选程序

使用标准输入输出题库和已有的首答判分文件。在要处理的题目中每题选一对训练样本，其他样本单独保留。每行只含 `id`、`split`、`problem`、`cases_sha256`、`kind`、`target`、`rejected` 七个字段，`split` 为 `train`，`kind` 为 `first`。

判分记录中必须能找到原文完全相同的正确程序和错误程序。重复传入 `--evidence` 可以补充判分记录。对同一道题，如果同一棵语法树的程序曾得到矛盾结果，工具会拒绝使用该标签。

```bash
stage_edits() {
  codeforge mutate-pairs --tasks train-tasks.jsonl \
    --pairs selected-pairs.jsonl --evidence judged-references.jsonl \
    --evidence judged-model.jsonl --limit 3 "$@"
}
stage_edits --out edits/candidates.jsonl
```

此步骤只解析 Python。工具从比较符、加减号、逻辑运算符、布尔值和小整数中选一个词元替换，保留注释、字符串和变量名。每题按稳定摘要排序，最多检查 64 个位置，跳过语法错误和同题已出现的语法树。默认每题最多生成 3 个候选程序。前后两步使用相同的 Python 版本、输入和数量上限。

## 第二步，隔离判题并重建偏好对

使用[单独的判题机或虚拟机](judge.md)和已固定的本地镜像。所有改动后的程序都按不可信代码处理。测试用例保留在判题环境中。

```bash
codeforge judge --tasks train-tasks.jsonl --input edits/candidates.jsonl \
  --out edits/verdicts.jsonl --image "$JUDGE_IMAGE" --workers 3 --timeout 3
stage_edits --judged edits/verdicts.jsonl --out edits/pairs.jsonl
```

工具重新生成全部候选，逐条核对题号、题面、划分、测试摘要、尝试序号和程序文本。缺失、重复或多余的记录会使合并失败。每题采用序号最小的 `wrong_answer`。超时、运行错误、输出超限和通过都不能替代原始负例。没有合格改动的题保留原样，若整批都无法生成候选则在判题前停止。导出的偏好对保持原数量和顺序，不含判题反馈。

核对摘要中的 `changed`、`unchanged`、`outcomes` 及数据摘要。`execution_verified: false` 表示工具依据用户提供的判分记录做合并，无法认证记录的来源。可以[重新执行标签验证](verify-data.md)，再用[同一个训练起点和配置](training.md)比较原始偏好对与 `edits/pairs.jsonl`。

局部改动也会影响负例长度、难度和真实程度。请分别比较首答、自身修复和固定错误修复，避免只报告其中表现最好的一项。
