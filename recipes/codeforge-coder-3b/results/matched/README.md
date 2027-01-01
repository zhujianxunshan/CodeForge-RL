# What changes when reference and training batches match?

[中文](zh-CN.md) · [Protocol](protocol.md) · [Original](../edits/) · [Runs](runs.csv)

**With one retry allowed, Edits changed the final solve rate by -2.84 [-6.26, +0.19] percentage points against RPO and -1.33 [-3.51, +0.74] points against Shifted.**

The prespecified criterion required both intervals to lie above zero. The results do not establish a benefit from choosing edit positions.

## How the penalty works

We add a one-sided penalty to RPO. Align a failing and a passing answer token by token. Select the start of each changed block in the passing answer. Given the problem and the same answer prefix, measure how far this token’s log probability drops below the frozen SFT value. Average the excess beyond 0.1 nat over all selected positions in that example, then add half that mean to the loss.

Shifted rotates the positions by half the answer length, preserving their count. Of 24,067 positions per epoch, 2,675 overlap between masks. A difference can reflect a renamed variable or a different algorithm. It need not indicate a bug.

Each run starts from the same Qwen2.5-Coder-3B-Instruct repair SFT adapter, using 1,840 first-answer pairs on 458 tasks. Seeds 17, 29 and 43 each receive 115 updates with 16 pairs, learning rate 0.00004, β = 0.1 and RPO weight 0.2. Each fit uses one 40 GB A100. Times sum the three fits per arm.

The reference now uses exactly the training order, padding and microbatch shapes. We refit RPO and both position variants.

## On 176 development problems

| Objective | First | First timeout | Own repairs | Final | Fixed repairs | Copies | Fixed timeout | A100 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RPO | 92 | 46 | 18/409 | 110 | 33 | 54 | 31 | 1567 |
| Shifted | 83 | 48 | 19/418 | 102 | 37 | 67 | 31 | 1590 |
| Edits | 72 | 42 | 23/427 | 95 | 28 | 100 | 29 | 1591 |

Each row has 528 first and final verdicts. Own repairs use the model’s public failures as denominator. Fixed repairs and copies use the same 149 base-model errors per seed, 447 in total.

| Change (pp) | First | Final | Fixed | First timeout |
| --- | ---: | ---: | ---: | ---: |
| Edits − RPO | -3.79 [-7.28, -0.60] | -2.84 [-6.26, +0.19] | -1.12 [-3.60, +0.91] | -0.76 [-3.50, +1.88] |
| Edits − Shifted | -2.08 [-4.53, +0.00] | -1.33 [-3.51, +0.74] | -2.01 [-4.31, -0.22] | -1.14 [-3.37, +0.95] |
| Shifted − RPO | -1.70 [-4.05, +0.38] | -1.52 [-4.07, +0.79] | +0.89 [-0.23, +2.43] | +0.38 [-1.74, +2.48] |

Each task gets one greedy first answer per seed, then at most one retry on a public failure. Each call allows 768 new tokens. Changes are in percentage points with 95% percentile intervals. We drew 144 contests with replacement 10,000 times using seed 17. Each draw keeps all tasks, conditions and training seeds in each contest together and recomputes ratios of totals. Intervals omit training-seed uncertainty and have no multiple-comparison adjustment.

## Can the penalty activate before training?

| Positions | Exposures | Frozen, global | Frozen, matched | Active during fits |
| --- | ---: | ---: | ---: | ---: |
| Edits | 72201 | 615 | 0 | 5872/72201 (8.13%) |
| Shifted | 72201 | 184 | 0 | 2688/72201 (3.72%) |

We replayed the full table with unchanged SFT weights. When shapes differ, the two BF16 forward passes can disagree. Matching batches eliminated threshold crossings in this calibration. The last column uses the actual model before each update. The three shuffles reuse the same examples. Subtracting frozen counts from training counts would be unjustified.

| Reference | Edits − RPO | Edits − Shifted |
| --- | ---: | ---: |
| Global | -2.46 [-6.40, +1.28] | -2.46 [-5.30, +0.00] |
| Matched | -2.84 [-6.26, +0.19] | -1.33 [-3.51, +0.74] |

Both studies reuse the same development problems. The table places estimates side by side without testing their difference or assuming independent replication.

## One-worker recheck

One worker rechecked 294 distinct programs. Of those originally passing, 189/189 passed again. In the timeout group, 3/105 passed. 1 programs had both outcomes in the original runs and count only in the pass group.

| Training | Final | Confirmed | Replay | Unobserved | Fixed | Fixed replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RPO | 110 | 110 | 112 | 0 | 33 | 33 |
| Shifted | 102 | 102 | 107 | 0 | 37 | 37 |
| Edits | 95 | 95 | 98 | 0 | 28 | 28 |

The recheck runs only passing or timed-out programs, still with three seconds per case. Confirmed passes require the same program to pass twice. When a rerun changes public feedback, no response to that new message was observed. Ranges count all such repairs first as failures, then as successes. Fixed replay uses the original requests. All headline results retain the original judgments.

[Inputs](inputs.json) · [Training](training-counts.json) · [Steps](history.json) · [Contests](matrix.json) · [Seeds](paired-seeds.json) · [Recheck](stability.json)
