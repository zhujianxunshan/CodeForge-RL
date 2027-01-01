# Which repair model should follow the solver?

The best repairer on base failures did not have the highest recovery count on the selected solver's own failures. The difference is uncertain. The same development set was used for selection and for this diagnostic.

| Repairer | Fixed base errors | P3 solver errors | Final solves after P3 |
| --- | ---: | ---: | ---: |
| P3 solver | 33/447 | 21/413 | 114/528 |
| P1 SimPO | 40/447 | 16/413 | 109/528 |
| P4 copy | 36/447 | 16/413 | 109/528 |

All policies start from the same 93 first solves in 528 decisions on 176 problems, with three paired training seeds. The two pools of public failures are different. Each replacement recovers five fewer solver errors. Both paired contest intervals for that difference include zero. These are the original three-worker judgments. The [protocol](protocol.md) also specifies a one-worker stability check.

```bash
python3 -BS recipes/codeforge-coder-3b/verify_roles.py
```

在基座错误池中，SimPO 多修对 7 次。换到 P3 求解器的错误池，它少修对 5 次。两个差异的区间均包含零。这些结果来自开发集，暂时没有充分证据支持更换修复器。
