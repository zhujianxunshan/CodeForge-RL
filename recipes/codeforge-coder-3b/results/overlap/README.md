# Do the training questions recur in evaluation?

The [overlap audit](../../../../docs/import-data.md#check-overlap-before-training) flagged **zero** cross-split pairs under the four specified checks. This diagnostic covers the 1,778 eligible problems used for fresh training rollouts. It does not cover the base model's pretraining corpus, older training collections in full or a possible translation with different tests.

| Split pair | Pairs considered | Flagged |
| --- | ---: | ---: |
| Training × development | 312,928 | 0 |
| Training × independent | 739,648 | 0 |
| Development × independent | 73,216 | 0 |
| Training × transfer | 115,570 | 0 |
| Development × transfer | 11,440 | 0 |

We ran the same audit twice with the fixed training and development files, once with the [416 independent tasks](external.json) and once with the [65 transfer tasks](transfer.json). The training versus development counts repeat in both files. The two test sets were not compared with one another. No case changed split, no task was removed and no model outputs were inspected.

The checks cover equal IDs, equal normalized statements, identical complete input/output sets even after reordering or changing visibility, and a Jaccard score of at least 80% on distinct character 5-grams. A separate exhaustive pass using a different implementation of those sets confirmed all counts. Neither procedure can detect common algorithms expressed in unrelated wording.

## 中文摘要

固定 1,778 道训练题和 176 道开发题，分别与 416 道独立题、65 道迁移题比较。检查重复 ID、规范化后相同的题面、整套输入输出相同以及题面五字符集合相似度达到 80% 的题对。五组比较均未命中，另一份逐对检查程序也得到相同计数。检查没有改变任何题目或划分，无法排除翻译改写、部分用例重叠、历史训练集和基座预训练带来的影响。
