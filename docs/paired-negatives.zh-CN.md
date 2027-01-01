# 同一道题用两类错误答案训练

[English](paired-negatives.md) · [中文指南](zh-CN.md)

模型可能很快输出了错误答案，也可能在测试中超时。可以给同一道题保留一份通过测试的代码、一个答案错误的程序和一个执行失败的程序。以下两种损失函数共享这三份代码，方便单独检验调整负例权重是否有帮助。

装好 `python -m pip install '.[train]'` 后，在仓库根目录运行 `sh examples/check_failure_pairs.sh runs/two-errors`。这个 CPU 示例使用本地小模型和人工标注的三段程序，检查两次训练的输入是否一致。示例不会执行候选程序，不能用来判断模型的解题能力。

## 准备训练文件

输入为已判题的训练集首答。每道题只提供一个参考答案，尝试记录可来自多个模型。所有记录都应包含测试用例指纹。还可多次使用 `--audit` 加入仅用于排除矛盾标签的复判记录。

```bash
codeforge pair-failures --tasks train-tasks.jsonl \
  --references judged-references.jsonl \
  --attempts judged-base.jsonl --attempts judged-student.jsonl \
  --max-ratio 4 --multiple-of 8 --out private/triples.jsonl
```

工具核对题号、题面、划分和用例指纹，去掉无法解析的代码、空程序和同题同语法树却判定不一致的候选。`target` 必须通过测试，`rejected` 必须答错，`rejected_alt` 优先选超时，其次选运行错误。两个负例和正确答案的有效 Python 词法单元数之比均不得超过指定倍数，计算时用较长的一方除以较短的一方。同类中先选长度最接近的，再按代码摘要打破平局。按题号和用例指纹的组合摘要排序，再截成完整批次。输出不含测试和反馈。

已有扁平表格也可以用 [`import-training --method dpo`](import-data.md) 映射 `rejected_alt`，每一行都要提供三份互不相同的程序。修复样本中三份程序共用同一段错误代码和公开反馈。现有 `score-pairs` 只支持单负例。

数据整理命令信任已有标签。新数据建议在[隔离判题机](judge.md)上执行下面的复判，再把 `private/check/verified/dpo.jsonl` 传到训练机。机器负载会影响超时，建议复判有疑问的样本，剔除不稳定标签，并重新检查过滤后的批次大小。

```bash
codeforge verify-data --tasks train-tasks.jsonl --paired-negatives \
  --dpo private/triples.jsonl --out private/check
```

## 只改变负例的权重

用相同模型、SFT 适配器、数据和训练顺序比较两种方法。也可以在实验配置的 `dpo` 阶段指定 `paired_negatives`，并提供准备好的数据。

```bash
for mode in mean joint; do
  codeforge train --method dpo --preference-loss rpo --rpo-alpha 0.2 \
    --model "$MODEL" --adapter "$SFT" --device cuda --beta 0.1 \
    --data private/check/verified/dpo.jsonl --paired-negatives "$mode" \
    --epochs 1 --batch 8 --micro-batch-tokens 2560 --seed 17 \
    --reference-batching optimizer --lr 4e-5 --out "runs/rpo-$mode"
done
```

从基础模型开始可以省略 `--adapter`。要跑 DPO，改为 `--preference-loss dpo` 并去掉 `--rpo-alpha`。`optimizer` 要求只训练一轮。两种方法共享正确答案的前向计算，批量按提示数计算，显存预算按三条回复估算。双负例暂不支持 DPOP、SimPO、词元保护和仅看题面的独立 RPO 锚点。

记正确答案和第 `i` 个负例的序列对数概率之差相比初始模型的变化为 `m_i`，令 `u_i = -β m_i`。

| 方式 | 每道题的偏好损失 |
| --- | --- |
| `mean` | `(softplus(u_1) + softplus(u_2)) / 2` |
| `joint` | `softplus(logsumexp(u_1, u_2) - log(2))` |

两个差值相同时，两种方法的损失和梯度一致。差值不同时，`joint` 对两个负例的梯度绝对值之比为 `exp(u_1 - u_2)`，更强调仍与正确答案竞争的负例。两种方法都不要求两个错误答案之间有优劣之分。RPO 对每道题再加一次正确答案的平均负对数似然，系数为 `rpo_alpha`。这一实验设计参考了 [DPO 的多回答推导](https://arxiv.org/abs/2305.18290)。

请同时报告首答通过、超时、一次重试后新增通过和固定失败样本的修复情况。超时减少可能只意味着更多程序转为答错。筛选出两类错误都有的题目也会改变题目分布，评估损失函数时应固定同一份训练文件。
