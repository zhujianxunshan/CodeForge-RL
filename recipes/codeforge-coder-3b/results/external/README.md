# Independent Codeforces evaluation catalog

[Results](results.md) · [中文结果](results.zh-CN.md) · [7B comparison](../reference7b/results.md)

[Selection file](selection.json) · [Rebuild script](../../external_catalog.py) · [Transfer check](../transfer/README.md)

This is a project-specific test split of **416 problems from 285 contests**, with 951 examples and 6,464 held-back cases. No generated programs or source data are included. This split is separate from the 176 development problems and the historical 109-problem analysis. It comes from the upstream `train` split, so it cannot establish that a pretrained model has never seen a problem.

## Rebuild locally

The upstream data is [Open-R1 Codeforces at revision fbe3f6e](https://huggingface.co/datasets/open-r1/codeforces/tree/fbe3f6e903ee854eec2e69e9d96d0306cde59baf), published by the Open-R1 team under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with problems sourced from [Codeforces](https://codeforces.com/). Review the source terms before use. Obtain the eleven `data/train-*-of-00011.parquet` shards separately. From the repository root run

```bash
python -m pip install '.[parquet]'
R=recipes/codeforge-coder-3b
python "$R/external_catalog.py" --data private/open-r1/data --out private/external.jsonl
codeforge validate --tasks private/external.jsonl
```

Each selection entry is an array of the shard number, source row, public example indices, hidden test indices and a case-insensitive flag. All indices start at zero. The script checks every source file hash and the resulting ordered task digest. The output JSONL SHA-256 is `4c5c05b1f6e089146d5ead0da73bc077da2ca8351a73aa342257ebdab05d193a`. The manifest records the final selection. Reproducing the overlap screen itself would require private historical catalogs.

## What changed

- We combined each title, statement, input/output sections and printed examples, retained the example tests and selected 4–32 upstream `official_tests` per problem. The importer does not read solutions, editorials or judge code. The output is a local transformation of the attributed source.
- We screened for known task IDs, aliases, shared contests, normalized titles, matching or similar problem bodies, and repeated longer inputs against earlier collections. The topic and format filters favor English, text-only standard I/O problems with exact answers. We removed ambiguous outputs and skipped duplicates and tests exceeding the local size limits.
- Among feasible cases we included a large test and then used a deterministic ordering by problem ID and test input digest subject to size limits. Only 82 of the 416 upstream records flag the original test collection as complete. Selection may also shorten those suites. A pass means all selected examples and checks passed locally. Two problems use case-insensitive output comparison.
- Years span 2010–2024. Coverage, difficulty, pretraining overlap and test strength differ from a live contest. Neither a pass nor the overlap screen is a proof of correctness or novelty.

## Extra official tests

The [additional-case protocol](extra-protocol.md) is a separate check of test coverage, designed after the primary runs started. The [extra indices](extra-selection.json) select 1,698 further official inputs across 96 of the original 416 tasks. The remaining 320 tasks have no new checks under these limits. The [coverage summary](extra-coverage.json) counts exclusions. Each row in the additional manifest gives the zero-based position in the original task list and the new indices within the same source row's official tests.

```bash
D=recipes/codeforge-coder-3b
python "$D/external_catalog.py" --data private/open-r1/data --additional-only \
    --out private/additional.jsonl
```

Use [`codeforge audit-passes`](../../../../docs/evaluation.md#audit-passes-with-additional-cases) with the original catalog and the second file. Keep all of these cases hidden. The additional JSONL SHA-256 is `794724baa8163e4699164262e3a089d41faf4ef0cae141d15f582cd1f32e789a`.

## Evaluation rule

[Development decisions](../../protocols/README.md#which-weights-went-forward) · [Locked policies](checkpoints.json)

Choose model families from development results alone. Use one greedy answer and at most one repair prompted by the first observable public failure. The cap is 768 generated tokens per call. Hold back hidden-only failures. Separately evaluate on the very same visible errors from the original base. Use paired resampling of contest blocks for uncertainty. All inputs to a model are limited to the problem statement and, for a retry, the public observation and its failed program. Keep the task catalog on the trusted judge machine.
