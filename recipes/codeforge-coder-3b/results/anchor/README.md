# Can problem-only supervision preserve first answers?

[中文](zh-CN.md) · [Next study](../expansion/README.md) · [Previous study](../conditioning/README.md) · [How to rebuild the training pairs](../../../../docs/preference-experiments.md) · [Protocol](../../protocols/anchor.md)

**anchor and mixed finished with 109 and 105 solves in 528 development attempts. The paired difference was +0.76 [-1.27, +2.94] percentage points.** They solved 84 and 87 on the first attempt and repaired 35 and 34 of the same 447 errors. Under the fixed ranking rule, all three seeds of solver advance to the independent evaluation.

## Which historical labels held up?

We executed 7,623 distinct programs from 563 training problems again. The original test fingerprints were unavailable, so the recovered tests may differ. Of 2,048 original rejections, 26 passed. Of 2,048 original positives, 15 failed. We required a passing positive and a wrong answer for each pair. A repair row needs a public failure and a passing target.

| Stage | Original | Verified | Ineligible | Duplicate | Batch remainder | Trained | Tasks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT | 1,984 | 1,979 | 152 | 0 | 3 | 1,824 | 465 |
| Preferences | 2,048 | 2,003 | 157 | 0 | 6 | 1,840 | 458 |

## What changed in the training signal?

All arms start from the same repair SFT. The solver arm uses only the problem. For 848 pairs, mixed includes the failed program and public feedback. The negative copies the failed program and the positive is an independently obtained solution. Anchor keeps these exact preference inputs and answers. Only its auxiliary likelihood term sees the problem alone, costing 423,802 extra input and answer tokens per run.

The shared repair SFT trained for 57 steps on 1,824 rows. Within each seed all arms used the same order of 1,840 pairs and 115 RPO updates of 16 pairs each, learning rate 0.00004, β = 0.1 and chosen weight 0.2. We grouped sequences within each update using a 2,560-token budget. Cross-study differences can include data and update counts.

| Arm | First | Final | First timeouts | Own repairs | Fixed repairs | Fixed copies | Train seconds¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| solver | 93 (17.61%) | 114 (21.59%) | 48 | 21/413 | 33 (7.38%) | 52 | 457 |
| mixed | 87 (16.48%) | 105 (19.89%) | 41 | 18/422 | 34 (7.61%) | 0 | 541 |
| anchor | 84 (15.91%) | 109 (20.64%) | 43 | 25/421 | 35 (7.83%) | 0 | 660 |

Each of three training seeds (17, 29, 43) sees the same 176 development tasks, giving 528 first and final decisions per arm. A greedy first answer can receive one greedy retry after a public failure. Each call has 768 new tokens. Own repair denominators vary. In a separate evaluation each model receives the same 149 public failures of the base, giving 447 fixed retries per arm.

¹ Mean job time per preference run on a single A100 40 GB, rounded to seconds. Includes startup and saving. Host load can vary.

## How many more problems were solved?

| Candidate minus control | First | Final | Fixed repairs | First timeouts |
| --- | ---: | ---: | ---: | ---: |
| anchor-mixed | -0.57 [-1.81, +0.58] | +0.76 [-1.27, +2.94] | +0.22 [-2.03, +2.53] | +0.38 [-0.78, +1.52] |
| anchor-solver | -1.70 [-4.95, +1.38] | -0.95 [-5.08, +3.33] | +0.45 [-4.76, +5.56] | -0.95 [-3.73, +1.84] |
| mixed-solver | -1.14 [-4.01, +1.68] | -1.70 [-5.27, +1.78] | +0.22 [-4.34, +4.70] | -1.33 [-3.85, +1.30] |

Differences are percentage points. Each paired bootstrap draw resamples 144 contests with all methods and seeds together. The 95% percentile intervals use 10,000 draws with seed 17, conditional on these training runs and without multiple comparison correction.

## When did changing a failed copy work?

| First → second | Failed copies | Changed | Changed and passed | All gains | All losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| solver → mixed | 52 | 52 | 2 | 24 | 23 |
| solver → anchor | 52 | 52 | 2 | 27 | 25 |
| mixed → anchor | 0 | 0 | 0 | 13 | 12 |

Pairs share the training seed and original failure. The first three counts track cases where the first repairer returned the unchanged program and failed. Gains and losses cover all 447 attempts. Copy checks strip only surrounding whitespace.

## Single-worker recheck

P3 rechecked 512 distinct passing or timed-out programs. Of these, 1 had both pass and timeout observations on identical tests. The check used one worker instead of three, keeping the same three-second limit per test. Original scores determine selection.

We count programs with both observations in the passing group. Of 300 distinct programs that passed, 300 passed again. Among 212 programs with a timeout and no pass, 0 passed on replay. The rows below have 0 retries without a response matching the new feedback.

| Arm | Original final | Confirmed¹ | Replay final range | Replay first | Replay fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| solver | 114 | 114 | 114 | 93 | 33 |
| mixed | 105 | 105 | 106 | 87 | 35 |
| anchor | 109 | 109 | 109 | 84 | 36 |

¹ Confirmed means the same first or retry program passed both times. When a changed public observation would require an unobserved retry, the lower bound counts failure and the upper counts success. Fixed repairs retain their original inputs.

## Reproduce the tables

[Per seed](runs.csv) · [Training counts](training-counts.json) · [Data audit](data-audit.json) · [Recheck](stability.json) · [Protocol](../../protocols/anchor.md)

Run at the repository root. Add `--json` for valid draw counts by metric. The anonymous tables support arithmetic checks. Checking the underlying program and task joins requires the private records.

```bash
R=recipes/codeforge-coder-3b
python3 "$R/contexts.py" "$R/results/anchor/matrix.json" --arms solver mixed anchor \
  --transitions "$R/results/anchor/repair-transitions.json"
```
