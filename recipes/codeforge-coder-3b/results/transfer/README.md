# First-answer transfer checks

[Results](results.md) · [中文结果](results.zh-CN.md)

[Selection file](selection.json) · [Rebuild script](../../transfer_catalog.py) · [Primary catalog](../external/README.md)

We revisit a small collection explored in earlier work. These are **secondary checks**. They do not represent complete benchmark results, a blind evaluation or a development set. The selection starts from 47 APPS and 49 TACO problems. A topic screen removed 10 tasks, and the known-contest screen removed another 21. We also checked exact identities, normalized problem text and longer case inputs against the other project splits.

| Source | Problems | Groups | Local hidden tests |
| --- | ---: | ---: | ---: |
| [APPS](https://huggingface.co/datasets/codeparrot/apps/tree/21e74ddf8de1a21436da12e3e653065c5213e9d1) | 22 | 20 | 500 |
| [TACO](https://huggingface.co/datasets/BAAI/TACO/tree/d593ed0a2becbbc952230bb89be09189bf1056dc) | 43 | 43 | 7,453 |

Review the dataset and source problem terms, then obtain the pinned test files separately. The repository contains only row and test indices. The numbered groups retain contest relationships where available. Otherwise a source problem defines one group.

```bash
python -m pip install '.[parquet]'
R=recipes/codeforge-coder-3b
python "$R/transfer_catalog.py" --apps private/apps/test.jsonl \
    --taco private/taco/ALL/test-00000-of-00001.parquet --out private/transfer.jsonl
codeforge validate --tasks private/transfer.jsonl
```

The selection stores dataset, source row, group, case-insensitive flag, output limit in KiB and test indices in source order of selection. Source rows and indices start at zero. The output JSONL SHA-256 is `1aa31cc1f3800fe475b0d11ee44799e4dbeec44405b286dec88cfb8b39e2d4df`.

Each problem gets one greedy answer capped at 768 generated tokens. The original statement is preserved, including any examples already printed in it. The judge treats every selected test as hidden. A wrong answer yields no feedback and cannot trigger a retry. Report APPS and TACO separately. Retain counts because a single problem can move these percentages appreciably.
