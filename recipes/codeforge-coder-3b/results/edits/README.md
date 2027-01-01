# Does protecting edit positions help solve more tasks?

[中文](zh-CN.md) · [Protocol](protocol.md) · [RPO](../positive/) · [Matched batches](../matched/) · [Runs](runs.csv)

**With one retry allowed, Edits changed the final solve rate by -2.46 [-6.40, +1.28] percentage points against RPO and -2.46 [-5.30, +0.00] points against Shifted.**

The prespecified criterion required both intervals to lie above zero. The results do not establish a benefit from choosing edit positions.

## How the penalty works

We add a one-sided penalty to RPO. Align a failing and a passing answer token by token. Select the start of each changed block in the passing answer. Given the problem and the same answer prefix, measure how far this token’s log probability drops below the frozen SFT value. Average the excess beyond 0.1 nat over all selected positions in that example, then add half that mean to the loss.

Shifted rotates the positions by half the answer length, preserving their count. Of 24,067 positions per epoch, 2,675 overlap between masks. A difference can reflect a renamed variable or a different algorithm. It need not indicate a bug.

Each run starts from the same Qwen2.5-Coder-3B-Instruct repair SFT adapter, using 1,840 first-answer pairs on 458 tasks. Seeds 17, 29 and 43 each receive 115 updates with 16 pairs, learning rate 0.00004, β = 0.1 and RPO weight 0.2. Each fit uses one 40 GB A100. Times sum the three fits per arm.

We cached reference scores in length batches across the table. All penalizes declines at every chosen token. RPO, DPO and DPO-Positive (DPOP) reuse the original runs under this setup. We count those fits once in the original study.

## On 176 development problems

| Objective | First | First timeout | Own repairs | Final | Fixed repairs | Copies | Fixed timeout | A100 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RPO | 93 | 46 | 14/410 | 107 | 32 | 52 | 32 | 1567 |
| All | 83 | 45 | 21/421 | 104 | 34 | 63 | 33 | 1508 |
| Shifted | 86 | 43 | 21/416 | 107 | 35 | 69 | 33 | 1508 |
| Edits | 71 | 43 | 23/425 | 94 | 27 | 96 | 29 | 1492 |
| DPO | 90 | 44 | 13/415 | 103 | 31 | 47 | 30 | 1630 |
| DPOP | 67 | 39 | 12/440 | 79 | 17 | 241 | 29 | 1620 |

Each row has 528 first and final verdicts. Own repairs use the model’s public failures as denominator. Fixed repairs and copies use the same 149 base-model errors per seed, 447 in total.

| Change (pp) | First | Final | Fixed | First timeout |
| --- | ---: | ---: | ---: | ---: |
| Edits − RPO | -4.17 [-7.90, -0.76] | -2.46 [-6.40, +1.28] | -1.12 [-3.65, +1.16] | -0.57 [-3.47, +2.23] |
| Edits − Shifted | -2.84 [-5.72, -0.37] | -2.46 [-5.30, +0.00] | -1.79 [-4.00, +0.00] | +0.00 [-2.02, +2.08] |
| Edits − All | -2.27 [-5.20, +0.40] | -1.89 [-4.86, +0.77] | -1.57 [-3.75, +0.21] | -0.38 [-2.58, +1.93] |
| Shifted − RPO | -1.33 [-3.35, +0.40] | +0.00 [-2.31, +2.41] | +0.67 [-0.47, +2.37] | -0.57 [-2.41, +0.97] |
| Shifted − All | +0.57 [-0.77, +2.13] | +0.57 [-0.74, +1.96] | +0.22 [+0.00, +0.71] | -0.38 [-1.17, +0.37] |

Each task gets one greedy first answer per seed, then at most one retry on a public failure. Each call allows 768 new tokens. Changes are in percentage points with 95% percentile intervals. We drew 144 contests with replacement 10,000 times using seed 17. Each draw keeps all tasks, conditions and training seeds in each contest together and recomputes ratios of totals. Intervals omit training-seed uncertainty and have no multiple-comparison adjustment.

The Edits versus Shifted interval uses the original three arms. Comparisons with RPO use a joint table paired by the original problems. The shared contest counts and point estimates agree exactly. Changing the third arm changes the anonymous sort order, so the same random indices can select different contests. For comparison the joint table gives -2.46 [-5.28, +0.18] percentage points for the final Edits minus Shifted contrast.

## Can the penalty activate before training?

| Positions | Exposures | Frozen, global | Frozen, matched | Active during fits |
| --- | ---: | ---: | ---: | ---: |
| Edits | 72201 | 615 | 0 | 5911/72201 (8.19%) |
| Shifted | 72201 | 184 | 0 | 2712/72201 (3.76%) |
| All | 636042 | 1759 | 0 | 24482/636042 (3.85%) |

We replayed the full table with unchanged SFT weights. When shapes differ, the two BF16 forward passes can disagree. Matching batches eliminated threshold crossings in this calibration. The last column uses the actual model before each update. The three shuffles reuse the same examples. Subtracting frozen counts from training counts would be unjustified.

## One-worker recheck

One worker rechecked 261 distinct programs. Of those originally passing, 170/170 passed again. In the timeout group, 1/91 passed. 1 programs had both outcomes in the original runs and count only in the pass group.

| Training | Final | Confirmed | Replay | Unobserved | Fixed | Fixed replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 104 | 104 | 106 | 0 | 34 | 34 |
| Shifted | 107 | 107 | 108 | 0 | 35 | 35 |
| Edits | 94 | 94 | 97 | 0 | 27 | 27 |

The recheck runs only passing or timed-out programs, still with three seconds per case. Confirmed passes require the same program to pass twice. When a rerun changes public feedback, no response to that new message was observed. Ranges count all such repairs first as failures, then as successes. Fixed replay uses the original requests. All headline results retain the original judgments.

[Inputs](inputs.json) · [Training](training-counts.json) · [Steps](history.json) · [Contests](matrix.json) · [Seeds](paired-seeds.json) · [Recheck](stability.json) · [RPO comparison](with-rpo.json) · [RPO by seed](with-rpo-paired.json) · [Calibration](calibration.json)
