# P7 implementation details before fitting

The [plan](protocol.md) refers to the standard warmup and cosine scheduler. In the `coder-3b` profile, this is the **SFT** schedule. The second stage uses constant-rate RPO, exactly as in P3, P5 and P6. We specify both here to avoid implying a decay schedule during RPO. No P7 optimizer has run and no aggregate independent test comparison has been opened. A separate CPU fixture tested the scripts with small synthetic inputs.

| Stage | Learning rate | Weight decay | Schedule | Batch |
| --- | ---: | ---: | --- | ---: |
| SFT | 0.0001 peak | 0.01 | Warm up for max(2, round(0.07 × updates)), then cosine decay | 32 |
| RPO | 0.00004 | 0 | Constant | 16 |

The [trainer](https://github.com/zhujianxunshan/CodeForge-RL/blob/ae5ececcffef1def4cd7431bbc5417bdc54f36f4/src/codeforge/training/engine.py) is the same snapshot used for P6. The [coverage builder](https://github.com/zhujianxunshan/CodeForge-RL/blob/da100c3c5400fd126a02e5b191e19aee49a9e543/examples/balance_task_coverage.py) and [launcher](https://github.com/zhujianxunshan/CodeForge-RL/blob/da100c3c5400fd126a02e5b191e19aee49a9e543/examples/train_task_coverage.py) pin ordering, input matching and normalization before any measurement on the 3B adapters. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Use one training device per fit and BF16. Count workload in rows, tasks, tokens, optimizer updates and summed job time separately.

For the first comparison take broad minus narrow, paired by training seed. For the second take spread minus broad. The SFT-only reference reuses the three repair runs from P5. The same control remains three training runs even where it appears in two tables. Source refers to the data collection named by the first component of the task ID. It does not identify the author of a program.
