# Does a fixed training budget go further with more problems?

[中文](zh-CN.md) · [Plan](protocol.md) · [Curation](curation.md) · [Settings](settings.md) · [Run the comparison](../../../../docs/task-coverage.md)

**After the same RPO stage, broad solved 59/528 first attempts and narrow solved 65/528.** The difference was -1.14 [-4.17, +1.72] percentage points. This paired interval includes zero. They repaired 33 and 29 of 447 identical failures.

## What the budget holds fixed

Of 1,778 training problems, just 519 appeared in the 1,824 repair examples or 1,840 preference pairs. We evaluated one archived reference on each of 1,640 tasks after static screening. All 1,633 passing programs cleared the remaining checks. Tasks with available correct solutions may be easier. Prior coverage refers only to the 519 problems.

Both SFT arms kept every repair and added 1536 problem-only examples. They shared 513 prior references. Narrow cycled through those same references for the other 1023 positions, matching each source. Broad used a distinct additional problem for every such position. Source order and row counts match, but difficulty, code style and token budgets can differ.

The main RPO comparison uses the same 1,840 pairs. Spread starts from the exact broad SFT parent for each seed and replaces 820 redundant pairs with verified references paired with wrong first answers on new tasks. Every original task retains at least one pair. Spread finished with 63/528 final solves. The difference from broad was -5.11 [-9.21, -1.33] percentage points. This paired interval is below zero.

The program styles also changed. In 701 of the 820 added pairs only the negative defined a function. In just one pair only the positive did. Rejected token counts also rose. Coverage, source and difficulty varied together. A [follow-up](../mutations/protocol.md) keeps prompts and positives fixed while changing negatives.

| Input | Rows | Tasks | Unique rows | Max rows/task | Prompt tokens | Target tokens | Rejected tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| broad | 3360 | 1542 | 3360 | 8 | 1738804 | 386496 | — |
| narrow | 3360 | 519 | 2337 | 12 | 1621207 | 329400 | — |
| original | 1840 | 458 | 1840 | 6 | 698794 | 212014 | 213837 |
| spread | 1840 | 1278 | 1840 | 3 | 816564 | 212573 | 275480 |

Prompt tokens count once per row. Across both stages, narrow and broad covered 519 and 1542 distinct training problems. We reuse three P5 repair-only SFT runs as shorter references. The 15 new fits took 1665 updates and 7185 A100 seconds in total, excluding generation and judging.

## Development outcomes

Each setting has three training seeds and one greedy attempt per seed on each of 176 problems. One retry is allowed after public failure. The fixed test supplies the same 149 base errors to every checkpoint. These development comparisons cannot change the earlier selection or independent test.

### SFT

| Arm | First | Timeout | Own repairs | Final | Fixed | Copies | Fixed TO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Repair | 59 | 34 | 12/450 | 71 | 12 | 224 | 27 |
| Narrow | 9 | 6 | 40/489 | 49 | 18 | 200 | 28 |
| Broad | 9 | 7 | 43/475 | 52 | 20 | 207 | 27 |

| Difference (pp) | First | Final | Fixed | First timeout |
| --- | ---: | ---: | ---: | ---: |
| narrow − repair | -9.47 [-13.86, -5.49] | -4.17 [-8.43, +0.00] | +1.34 [-0.97, +3.70] | -5.30 [-8.66, -2.50] |
| broad − repair | -9.47 [-13.81, -5.49] | -3.60 [-7.85, +0.56] | +1.79 [-0.68, +4.49] | -5.11 [-8.47, -2.29] |
| broad − narrow | +0.00 [-0.57, +0.57] | +0.57 [-1.28, +2.65] | +0.45 [-0.44, +1.39] | +0.19 [+0.00, +0.58] |

Relative to narrow, broad gained 1 first passes and lost 1.

[Seeds](sft/runs.csv) · [Paired](sft/paired-seeds.json) · [Contest blocks](sft/matrix.json) · [Training](sft/training-counts.json) · [Updates](sft/history.json) · [Rechecks](sft/stability.json)

### RPO

| Arm | First | Timeout | Own repairs | Final | Fixed | Copies | Fixed TO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Narrow | 65 | 40 | 34/430 | 99 | 29 | 62 | 30 |
| Broad | 59 | 45 | 31/418 | 90 | 33 | 55 | 32 |
| Spread | 17 | 11 | 46/486 | 63 | 30 | 71 | 34 |

| Difference (pp) | First | Final | Fixed | First timeout |
| --- | ---: | ---: | ---: | ---: |
| broad − narrow | -1.14 [-4.17, +1.72] | -1.70 [-5.20, +1.69] | +0.89 [-0.71, +3.05] | +0.95 [-0.92, +2.86] |
| spread − narrow | -9.09 [-13.26, -5.27] | -6.82 [-10.93, -2.98] | +0.22 [-2.40, +2.67] | -5.49 [-8.58, -2.73] |
| spread − broad | -7.95 [-11.86, -4.24] | -5.11 [-9.21, -1.33] | -0.67 [-3.44, +1.92] | -6.44 [-9.84, -3.37] |

Relative to narrow, broad gained 14 first passes and lost 20.

[Seeds](rpo/runs.csv) · [Paired](rpo/paired-seeds.json) · [Contest blocks](rpo/matrix.json) · [Training](rpo/training-counts.json) · [Updates](rpo/history.json) · [Rechecks](rpo/stability.json)

Each task gets one greedy first answer per seed, then at most one retry on a public failure. Each call allows 768 new tokens. Changes are in percentage points with 95% percentile intervals. We drew 144 contests with replacement 10,000 times using seed 17. Each draw keeps all tasks, conditions and training seeds in each contest together and recomputes ratios of totals. Intervals omit training-seed uncertainty and have no multiple-comparison adjustment.

## Rechecks and verification

### SFT

One worker rechecked 195 distinct programs. Of those originally passing, 122/122 passed again. In the timeout group, 0/73 passed. 1 programs had both outcomes in the original runs and count only in the pass group.

| Training | Final | Confirmed | Replay | Unobserved | Fixed | Fixed replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repair | 71 | 71 | 72 | 0 | 12 | 12 |
| Narrow | 49 | 49 | 49 | 0 | 18 | 18 |
| Broad | 52 | 52 | 52 | 0 | 20 | 20 |

### RPO

One worker rechecked 356 distinct programs. Of those originally passing, 199/202 passed again. In the timeout group, 0/154 passed. 0 programs had both outcomes in the original runs and count only in the pass group.

| Training | Final | Confirmed | Replay | Unobserved | Fixed | Fixed replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Narrow | 99 | 98 | 98 | 0 | 29 | 29 |
| Broad | 90 | 90 | 90 | 0 | 33 | 32 |
| Spread | 63 | 62 | 62 | 0 | 30 | 30 |

The recheck runs only passing or timed-out programs, still with three seconds per case. Confirmed passes require the same program to pass twice. When a rerun changes public feedback, no response to that new message was observed. Ranges count all such repairs first as failures, then as successes. Fixed replay uses the original requests. All headline results retain the original judgments.

[Input counts](counts.json) · [Verifier](../../verify_breadth.py)

```bash
D=recipes/codeforge-coder-3b
python3 -BS "$D/verify_breadth.py"
python3 -BS "$D/reproduce.py" --dev-only --supplemental
```
