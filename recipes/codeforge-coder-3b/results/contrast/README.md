# Does training on two failure types solve more problems?

[中文](zh-CN.md) · [Protocol](protocol.md) · [Data](inputs.json) · [Training](../../../../docs/paired-negatives.md) · [RPO](rpo/runs.csv) · [DPO](dpo/runs.csv)

**Under RPO, Joint changed the final solve rate by +0.00 [-0.94, +0.94] percentage points relative to Mean.** The change against Single, which only sees a wrong answer, was +0.19 [-0.73, +1.28] points.

At least one lower bound did not clear zero. The experiment does not establish an improvement over both controls.

For Joint against Mean, first passes changed by -0.57 [-1.30, +0.00] points and fixed repairs by +0.22 [+0.00, +0.71] points. Fewer timeouts alone would not establish a quality gain.

## What changes between arms

Single compares a previously verified solution with a wrong answer. The other two arms also compare it with a timed-out program or a runtime error. Mean averages two preference losses. Joint combines both margins before applying the loss. It gives more gradient weight to the failure with the less favorable margin.

Joint and Mean agree in value and gradient at equal margins. All six matched pairs had identical first losses. They use the same inputs, answer tokens and microbatch shapes. Single uses fewer answer tokens. RPO adds 0.2 times the chosen answer’s mean negative log likelihood to DPO once per task.

Prompts contain only the statement. The SFT parent saw all 1,536 training references. The recorded verdicts left 263 tasks without a suitable wrong answer, then 667 without an eligible execution failure. Dropping six more for complete batches left 600 triples, with 102 timeouts and 498 runtime errors as the second failure. Load can influence a recorded timeout.

All six conditions start from the same broad SFT weight. Seeds 17, 29 and 43 change only the preference training order. Each run has 75 steps on batches of eight tasks at learning rate 0.00004 and β = 0.1. The 18 runs total 1,350 updates and 8,992 A100 seconds.

## Development outcomes

The single SFT parent run passed 3/176 on the first try and 18/176 with a retry, with 2 first timeouts and 32 runtime errors. It fixed 7/149 common failures.

Each row pools three training seeds, with 528 first and final attempts. Own repairs use that model’s visible failures. Fixed trials use the same 149 base errors per seed, 447 attempts. Copies ignore leading and trailing whitespace.

### RPO

| Arm | First | Timeout | Runtime | Invalid | Own repairs | Final | Fixed | Copies | Fixed timeout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 9 | 6 | 105 | 4 | 13/512 | 22 | 22 | 122 | 29 |
| Mean | 11 | 6 | 90 | 3 | 12/510 | 23 | 18 | 127 | 29 |
| Joint | 8 | 6 | 95 | 4 | 15/509 | 23 | 19 | 124 | 28 |

| Change (pp) | First | Final | Fixed | First timeout |
| --- | ---: | ---: | ---: | ---: |
| Joint − Mean | -0.57 [-1.30, +0.00] | +0.00 [-0.94, +0.94] | +0.22 [+0.00, +0.71] | +0.00 [+0.00, +0.00] |
| Joint − Single | -0.19 [-0.99, +0.59] | +0.19 [-0.73, +1.28] | -0.67 [-1.83, +0.00] | +0.00 [+0.00, +0.00] |
| Mean − Single | +0.38 [-0.36, +1.17] | +0.19 [-0.59, +1.09] | -0.89 [-2.55, +0.00] | +0.00 [+0.00, +0.00] |

### DPO

| Arm | First | Timeout | Runtime | Invalid | Own repairs | Final | Fixed | Copies | Fixed timeout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 4 | 6 | 315 | 34 | 15/487 | 19 | 17 | 56 | 24 |
| Mean | 5 | 4 | 341 | 41 | 12/479 | 17 | 14 | 56 | 22 |
| Joint | 4 | 4 | 353 | 36 | 11/485 | 15 | 15 | 57 | 23 |

| Change (pp) | First | Final | Fixed | First timeout |
| --- | ---: | ---: | ---: | ---: |
| Joint − Mean | -0.19 [-0.60, +0.00] | -0.38 [-0.97, +0.00] | +0.22 [+0.00, +0.70] | +0.00 [+0.00, +0.00] |
| Joint − Single | +0.00 [+0.00, +0.00] | -0.76 [-2.26, +0.20] | -0.45 [-1.69, +0.45] | -0.38 [-0.97, +0.00] |
| Mean − Single | +0.19 [+0.00, +0.60] | -0.38 [-1.52, +0.58] | -0.67 [-1.83, +0.00] | -0.38 [-0.97, +0.00] |

### Comparing RPO with DPO for each reduction

| RPO − DPO | First | Final | Fixed | First timeout |
| --- | ---: | ---: | ---: | ---: |
| Single | +0.95 [+0.00, +2.16] | +0.57 [-1.36, +2.46] | +1.12 [-1.10, +3.68] | +0.00 [-1.84, +1.84] |
| Mean | +1.14 [+0.00, +2.65] | +1.14 [-0.73, +2.95] | +0.89 [-0.44, +2.80] | +0.38 [-1.52, +2.37] |
| Joint | +0.76 [-0.20, +2.20] | +1.52 [-0.56, +3.62] | +0.89 [-0.81, +2.93] | +0.38 [-1.52, +2.37] |

Each task gets one greedy first answer per seed, then at most one retry on a public failure. Each call allows 768 new tokens. Changes are in percentage points with 95% percentile intervals. We drew 144 contests with replacement 10,000 times using seed 17. Each draw keeps all tasks, conditions and training seeds in each contest together and recomputes ratios of totals. Intervals omit training-seed uncertainty and have no multiple-comparison adjustment.

These are repeated development problems. We did not select a checkpoint or reopen the independent 416-task evaluation.

## How much of the first-pass deficit was already present?

We added this diagnostic after seeing the RPO first answers and before judging DPO. The common starting checkpoint from the broad P7 SFT run already solved only 3/176 on the first try. This experiment measures the change from that starting point. A stronger starting checkpoint could behave differently.

| Run | Nonempty | Parsed | Defines a function | Both pass | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT parent | 167 | 167 | 2 | 3 | 0 | 0 |
| RPO Single | 524 | 513 | 0 | 3 | 6 | 6 |
| RPO Mean | 525 | 514 | 0 | 4 | 7 | 5 |
| RPO Joint | 524 | 515 | 0 | 4 | 4 | 5 |
| DPO Single | 494 | 461 | 0 | 3 | 1 | 6 |
| DPO Mean | 487 | 463 | 0 | 3 | 2 | 6 |
| DPO Joint | 492 | 457 | 0 | 3 | 1 | 6 |

Pooling three reductions and three seeds gives 1,584 first attempts per objective. Runtime errors accounted for 1,009 DPO attempts and 290 RPO attempts. RPO still returned 1,237 wrong answers.

The parent ran once on 176 tasks. Each other row pairs three seeds with those same parent answers, giving 528 comparisons. We parsed the original programs with Python 3.12. None of the 1,542 parseable RPO answers or 1,381 parseable DPO answers contained a def or async def statement. Stdin/stdout solutions can work without functions. These counts describe program structure and do not establish why a test failed.

## One-worker recheck

### RPO

One worker rechecked 75 distinct programs. Of those originally passing, 45/45 passed again. In the timeout group, 0/30 passed. 0 programs had both outcomes in the original runs and count only in the pass group.

| Training | Final | Confirmed | Replay | Unobserved | Fixed | Fixed replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 22 | 22 | 22 | 0 | 22 | 22 |
| Mean | 23 | 23 | 23 | 0 | 18 | 18 |
| Joint | 23 | 23 | 23 | 0 | 19 | 19 |

### DPO

One worker rechecked 86 distinct programs. Of those originally passing, 44/44 passed again. In the timeout group, 0/42 passed. 0 programs had both outcomes in the original runs and count only in the pass group.

| Training | Final | Confirmed | Replay | Unobserved | Fixed | Fixed replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 19 | 19 | 19 | 0 | 17 | 17 |
| Mean | 17 | 17 | 17 | 0 | 14 | 14 |
| Joint | 15 | 15 | 15 | 0 | 15 | 15 |

The recheck runs only passing or timed-out programs, still with three seconds per case. Confirmed passes require the same program to pass twice. When a rerun changes public feedback, no response to that new message was observed. Ranges count all such repairs first as failures, then as successes. Fixed replay uses the original requests. All headline results retain the original judgments.

[All 19 runs](all.json) · [First statuses](first-statuses.json) · [First-answer structure](first-structure.json)

RPO · [Training](rpo/training-counts.json) · [Steps](rpo/history.json) · [Contests](rpo/matrix.json) · [Repair outcomes](rpo/paired-seeds.json) · [Recheck](rpo/stability.json)

DPO · [Training](dpo/training-counts.json) · [Steps](dpo/history.json) · [Contests](dpo/matrix.json) · [Repair outcomes](dpo/paired-seeds.json) · [Recheck](dpo/stability.json)
