# What changes when only the rejected program changes?

[中文](zh-CN.md) · [Protocol](protocol.md) · [Build edited negatives](../../../../docs/mutations.md) · [Task coverage](../breadth/README.md)

**RPO first passes changed from 21/528 to 79/528.** The paired difference for Edited minus Observed was +10.98 [+6.31, +15.90] percentage points. This paired interval is above zero.

Original passed 93 first attempts. Our joint criterion required both first-pass intervals to be above zero and no observed drop in final or fixed passes against either control. The criterion was not met.

## How we changed the rejected programs

When we added 820 problems to preference training, 701 pairs had a function definition only in the rejected answer and one only in the chosen answer. This could offer a shortcut. We proposed one-token edits of accepted programs at those same positions. We obtained 2,357 candidates on 808 tasks and used the first edit in a frozen order to finish with a wrong answer. We replaced 772 negatives and retained the original model errors on 48 tasks.

| Training verdict | Candidates | Selected |
| --- | ---: | ---: |
| pass | 183 | 0 |
| runtime_error | 353 | 0 |
| timeout | 43 | 0 |
| wrong_answer | 1778 | 772 |

We ran the candidates in an isolated judge before passing the verdicts to the pairing tool. The field `execution_verified: false` means that the join reads those verdicts without rerunning the programs. We [froze the screening results and inputs](https://github.com/zhujianxunshan/CodeForge-RL/commit/b180c086464f9c94da10567a4fe2738a2e8374f3) before fitting. The public check validates digests and counts. The aggregate data alone cannot replay the private tests.

Among the 820 new problems, the number of pairs with a function definition only in the rejected answer fell from 701 to 42. The table covers all 1,840 pairs per arm, including 1,020 unchanged pairs.

| Arm | Tasks | Pairs | Chosen only | Rejected only | Chosen median chars | Rejected median chars |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 458 | 1840 | 218 | 198 | 379.5 | 389.0 |
| Observed | 1278 | 1840 | 126 | 814 | 319.0 | 483.0 |
| Edited | 1278 | 1840 | 125 | 155 | 319.0 | 336.0 |

Observed and Edited share row order, prompts and accepted programs, with 816,564 prompt and 212,573 target tokens. Rejected tokens changed from 275,480 to 218,155. Original reuses six [P6](../positive/README.md) fits with different problems, targets and repetition frequencies.

All runs start from the same repair SFT checkpoint of the 3B model. DPO and RPO each use three seeds and 115 steps per fit. The 12 new fits took 1380 updates and 7,819 A100 seconds, excluding generation and judging.

## Development results

Each arm covers 176 problems and three training seeds. Final counts include first passes and successful retries after observable failures. Fixed uses the same 149 public failures of the base model. Function counts include parseable first programs with any function definition. Empty outputs remain in the 528 attempts.

### RPO

| Arm | First | First TO | Function | Unparsed or empty | Own repair | Final | Fixed | Copies | Fixed TO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 93 | 46 | 511 | 10 | 14/410 | 107 | 32 | 52 | 32 |
| Observed | 21 | 28 | 185 | 29 | 19/464 | 40 | 25 | 206 | 29 |
| Edited | 79 | 35 | 500 | 4 | 21/431 | 100 | 27 | 102 | 33 |

| Difference (pp) | First | Final | Fixed | First timeout |
| --- | ---: | ---: | ---: | ---: |
| observed − original | -13.64 [-18.76, -8.62] | -12.69 [-17.78, -7.73] | -1.57 [-4.44, +1.13] | -3.41 [-6.74, -0.39] |
| edited − original | -2.65 [-6.67, +1.30] | -1.33 [-6.06, +3.45] | -1.12 [-4.00, +1.48] | -2.08 [-4.76, +0.39] |
| edited − observed | +10.98 [+6.31, +15.90] | +11.36 [+6.48, +16.30] | +0.45 [-2.14, +2.95] | +1.33 [-1.12, +4.10] |

The next table shows gains, losses and ties. Parentheses compare the total passes per problem across seeds. Other counts compare individual problem–seed pairs.

| Contrast | First | Final | Fixed |
| --- | ---: | ---: | ---: |
| edited − observed | 66/8/454 (27/5/144) | 71/11/446 (31/7/138) | 9/7/431 (6/3/140) |
| edited − original | 16/30/482 (9/14/153) | 30/37/461 (15/18/143) | 6/11/430 (3/4/142) |
| observed − original | 8/80/440 (5/34/137) | 11/78/439 (7/37/132) | 5/12/430 (2/7/140) |

| Arm | Seed | First | Final | Fixed | Fit seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 17 | 31 | 36 | 10 | 539 |
| Original | 29 | 33 | 37 | 11 | 539 |
| Original | 43 | 29 | 34 | 11 | 489 |
| Observed | 17 | 6 | 13 | 9 | 689 |
| Observed | 29 | 6 | 11 | 9 | 678 |
| Observed | 43 | 9 | 16 | 7 | 685 |
| Edited | 17 | 27 | 33 | 9 | 636 |
| Edited | 29 | 28 | 36 | 10 | 620 |
| Edited | 43 | 24 | 31 | 8 | 625 |

[Task transitions](rpo/transitions.json) · [Paired counts](rpo/paired-seeds.json) · [Contest blocks](rpo/matrix.json) · [Fits](rpo/training-counts.json) · [Updates](rpo/history.json) · [Recheck](rpo/stability.json)

### DPO

| Arm | First | First TO | Function | Unparsed or empty | Own repair | Final | Fixed | Copies | Fixed TO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 90 | 44 | 518 | 9 | 13/415 | 103 | 31 | 47 | 30 |
| Observed | 16 | 16 | 166 | 46 | 20/454 | 36 | 23 | 185 | 29 |
| Edited | 87 | 32 | 520 | 5 | 22/418 | 109 | 31 | 65 | 35 |

| Difference (pp) | First | Final | Fixed | First timeout |
| --- | ---: | ---: | ---: | ---: |
| observed − original | -14.02 [-19.22, -9.13] | -12.69 [-17.88, -7.85] | -1.79 [-4.82, +0.93] | -5.30 [-8.97, -1.97] |
| edited − original | -0.57 [-3.66, +2.43] | +1.14 [-2.13, +4.46] | +0.00 [-2.74, +2.55] | -2.27 [-4.82, +0.00] |
| edited − observed | +13.45 [+8.63, +18.65] | +13.83 [+8.97, +18.99] | +1.79 [-0.96, +4.64] | +3.03 [+0.18, +6.19] |

The next table shows gains, losses and ties. Parentheses compare the total passes per problem across seeds. Other counts compare individual problem–seed pairs.

| Contrast | First | Final | Fixed |
| --- | ---: | ---: | ---: |
| edited − observed | 76/5/447 (33/2/141) | 84/11/433 (40/4/132) | 14/6/427 (10/3/136) |
| edited − original | 16/19/493 (10/10/156) | 26/20/482 (18/12/146) | 9/9/429 (7/4/138) |
| observed − original | 5/79/444 (2/33/141) | 11/78/439 (5/35/136) | 4/12/431 (2/5/142) |

| Arm | Seed | First | Final | Fixed | Fit seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 17 | 33 | 37 | 11 | 537 |
| Original | 29 | 26 | 29 | 10 | 543 |
| Original | 43 | 31 | 37 | 10 | 550 |
| Observed | 17 | 4 | 10 | 8 | 689 |
| Observed | 29 | 6 | 11 | 7 | 693 |
| Observed | 43 | 6 | 15 | 8 | 656 |
| Edited | 17 | 29 | 37 | 8 | 608 |
| Edited | 29 | 30 | 38 | 12 | 614 |
| Edited | 43 | 28 | 34 | 11 | 626 |

[Task transitions](dpo/transitions.json) · [Paired counts](dpo/paired-seeds.json) · [Contest blocks](dpo/matrix.json) · [Fits](dpo/training-counts.json) · [Updates](dpo/history.json) · [Recheck](dpo/stability.json)

Each task gets one greedy first answer per seed, then at most one retry on a public failure. Each call allows 768 new tokens. Changes are in percentage points with 95% percentile intervals. We drew 144 contests with replacement 10,000 times using seed 17. Each draw keeps all tasks, conditions and training seeds in each contest together and recomputes ratios of totals. Intervals omit training-seed uncertainty and have no multiple-comparison adjustment.

## Rechecks and limits

### RPO

One worker rechecked 345 distinct programs. Of those originally passing, 203/203 passed again. In the timeout group, 1/142 passed. 1 programs had both outcomes in the original runs and count only in the pass group.

| Training | Final | Confirmed | Replay | Unobserved | Fixed | Fixed replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 107 | 107 | 107 | 0 | 32 | 32 |
| Observed | 40 | 40 | 41–42 | 1 | 25 | 25 |
| Edited | 100 | 100 | 101 | 0 | 27 | 27 |

### DPO

One worker rechecked 343 distinct programs. Of those originally passing, 210/210 passed again. In the timeout group, 0/133 passed. 1 programs had both outcomes in the original runs and count only in the pass group.

| Training | Final | Confirmed | Replay | Unobserved | Fixed | Fixed replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 103 | 103 | 103 | 0 | 31 | 31 |
| Observed | 36 | 36 | 36 | 0 | 23 | 23 |
| Edited | 109 | 109 | 110 | 0 | 31 | 31 |

Why did Edited move from 109 to 110 final passes when no program in the timeout group passed? The recheck counts distinct programs. The model score counts attempts. One program both passed and timed out on the original tests. It entered the pass group and passed again. Replaying that verdict on each attempt added a pass where the program had timed out.

The recheck runs only passing or timed-out programs, still with three seconds per case. Confirmed passes require the same program to pass twice. When a rerun changes public feedback, no response to that new message was observed. Ranges count all such repairs first as failures, then as successes. Fixed replay uses the original requests. All headline results retain the original judgments.

Source, program length, style, edit distance and error difficulty can all change together. This experiment cannot identify any one factor. Local edits may produce bugs outside the model's usual error distribution. We had already used this development set several times. These results do not select the released checkpoint.

[Proposals](candidates.json) · [Screening](verified.json) · [Inputs](inputs.json) · [Verifier](../../verify_mutations.py)

```bash
python3 -BS recipes/codeforge-coder-3b/reproduce.py --dev-only --supplemental
```
