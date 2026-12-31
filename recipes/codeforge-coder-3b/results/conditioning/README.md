# What happens when training shows the original failure?

[中文](zh-CN.md) · [Previous experiment](../preferences/README.md) · [Constructing preference pairs](../../../../docs/preference-experiments.md) · [Which token replaced the copied one?](../divergence/README.md)

**Both feedback variants eliminated exact copies on 447 fixed retries. Each recovered 32 cases, compared with 34 for DPO.** On the 33 specific cases where DPO repeated the failed program, the mixed variant changed all 33 and passed one. The public variant changed all 33 and passed none.

On their own attempts the two variants also produced zero copies. They each solved five fewer cases on the first attempt than DPO. After one allowed retry, the gaps were six and eleven cases. Both final-rate intervals include zero. Under our rule the original DPO checkpoints advance to the independent comparison.

## Constructing a repair preference

The three DPO controls come directly from [P1](../preferences/README.md). We reused their SFT parent and trained six additional adapters. We changed the inputs while preserving all 2,048 pairs, the answer token sequences, the shuffle order within each seed, and the 128 optimizer steps. Of the 2,048 historical rejected programs, 1,848 had a reproducible public wrong answer and nonempty feedback on the recovered catalog.

| Arm | Problem prompts | Repair prompts | Prompt tokens per training run |
| --- | ---: | ---: | ---: |
| DPO | 2,048 | 0 | 778,323 |
| mixed | 1,124 | 924 | 947,491 |
| public | 200 | 1,848 | 1,117,067 |

A repair prompt includes the failed program and public feedback. The rejected response repeats the failure. The preferred response is an independently sourced answer to the same problem. These are constructed comparisons. The preferred answer need not reflect any reasoning about the feedback. The instruction, visible code, feedback and prompt length change together.

The study preserves the historical labels, including disagreements on re-execution. The [next study](../../protocols/anchor.md) rejudges positives and negatives, then gives the auxiliary likelihood term only the problem while keeping feedback in the preference comparison.

| Arm | First | Final | First timeouts | Own repairs | Fixed repairs | Fixed copies | Train seconds¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DPO | 77 (14.58%) | 99 (18.75%) | 47 | 22/424 | 34 (7.61%) | 33 | 916 |
| mixed | 72 (13.64%) | 93 (17.61%) | 57 | 21/427 | 32 (7.16%) | 0 | 942 |
| public | 72 (13.64%) | 88 (16.67%) | 34 | 16/429 | 32 (7.16%) | 0 | 906 |

Each of three training seeds (17, 29, 43) sees the same 176 development tasks, giving 528 first and final decisions per arm. A greedy first answer can receive one greedy retry after a public failure. Each call has 768 new tokens. Own repair denominators vary. In a separate evaluation each model receives the same 149 public failures of the base, giving 447 fixed retries per arm.

¹ Mean job time per preference run on a single A100 40 GB, rounded to seconds. Includes startup and saving. Host load can vary.

## How many more problems were solved?

| Candidate minus control | First | Final | Fixed repairs | First timeouts |
| --- | ---: | ---: | ---: | ---: |
| mixed-dpo | -0.95 [-4.05, +2.06] | -1.14 [-4.71, +2.38] | -0.45 [-4.90, +3.81] | +1.89 [-0.20, +4.26] |
| public-dpo | -0.95 [-4.81, +3.01] | -2.08 [-6.43, +2.33] | -0.45 [-5.32, +4.32] | -2.46 [-5.39, +0.19] |
| public-mixed | +0.00 [-4.08, +4.17] | -0.95 [-5.03, +3.16] | +0.00 [-3.27, +3.29] | -4.36 [-7.68, -1.31] |

Differences are percentage points. Each paired bootstrap draw resamples 144 contests with all methods and seeds together. The 95% percentile intervals use 10,000 draws with seed 17, conditional on these training runs and without multiple comparison correction.

## When did changing a failed copy work?

| First → second | Failed copies | Changed | Changed and passed | All gains | All losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| dpo → mixed | 33 | 33 | 1 | 20 | 22 |
| dpo → public | 33 | 33 | 0 | 25 | 27 |
| mixed → public | 0 | 0 | 0 | 16 | 16 |

Pairs share the training seed and original failure. The first three counts track cases where the first repairer returned the unchanged program and failed. Gains and losses cover all 447 attempts. Copy checks strip only surrounding whitespace.

## Single-worker recheck

P1 and P2 rechecked 805 distinct passing or timed-out programs. Of these, 3 had both pass and timeout observations on identical tests. The check used one worker instead of three, keeping the same three-second limit per test. Original scores determine selection.

We count programs with both observations in the passing group. Of 413 distinct programs that passed, 413 passed again. Among 392 programs with a timeout and no pass, 3 passed on replay. The rows below have 0 retries without a response matching the new feedback.

| Arm | Original final | Confirmed¹ | Replay final range | Replay first | Replay fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| DPO | 99 | 99 | 102 | 80 | 34 |
| mixed | 93 | 93 | 96 | 75 | 32 |
| public | 88 | 88 | 89 | 73 | 32 |

¹ Confirmed means the same first or retry program passed both times. When a changed public observation would require an unobserved retry, the lower bound counts failure and the upper counts success. Fixed repairs retain their original inputs.

## Reproduce the tables

[Per seed](runs.csv) · [Training counts](training-counts.json) · [Recheck](../preferences/stability.json) · [Protocol](../../protocols/conditioning.md)

Run at the repository root. Add `--json` for valid draw counts by metric. The anonymous tables support arithmetic checks. Checking the underlying program and task joins requires the private records.

```bash
R=recipes/codeforge-coder-3b
python3 "$R/contexts.py" "$R/results/conditioning/matrix.json" --arms dpo mixed public \
  --transitions "$R/results/conditioning/repair-transitions.json"
```
