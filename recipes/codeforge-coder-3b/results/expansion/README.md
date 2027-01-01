# Do real unsuccessful retries make better negatives?

[中文](zh-CN.md) · [Previous study](../anchor/README.md) · [How to rebuild the training pairs](../../../../docs/preference-experiments.md) · [Protocol](../../protocols/expansion.md)

**observed and copy finished with 95 and 101 solves in 528 development attempts. The paired difference was -1.14 [-5.30, +2.95] percentage points.** They solved 83 and 73 on the first attempt and repaired 28 and 36 of the same 447 errors. Under the fixed ranking rule, all three seeds of replay advance to the independent evaluation.

## Where did the new solutions come from?

We kept 1,840 verified P3 pairs. Each of 1,778 training problems received three base answers and one answer from the self-repair DPO adapter. We also tested 1,209 answers from a 7B teacher on problems outside the old preference pool without passing 3B answers. We added at most one problem-only pair per task, using a wrong base answer as the negative. The base, tuned 3B and 7B contributed 186, 79 and 39 passing positives in that priority order, for 304 new pairs.

The greedy base solved 278 training problems. Two more samples per task raised coverage to 379. The prior 3B adapter added 87 and the 7B teacher another 44, giving 510 tasks with at least one passing program. A usable pair also needs a wrong answer, consistent labels, a length check, deduplication and a complete batch. The 3B adapter had seen some of these tasks and the 7B answers were judged on a filtered subset. These counts describe contributions to the pool.

## How we paired the two kinds of rejection

The earlier 3B self-repair DPO model retried 811 public errors from 442 training problems it had seen. A useful retry had to change the code, still get a wrong answer, have consistent test evidence and fit the token budget. This qualified 333 historical rows.

Replay uses the problem alone. On those rows, copy includes the public failure and the program, rejecting the unchanged program. Observed keeps the exact prompts and positives, replacing only those negatives with the actual failed retries. Negative tokens per epoch were 263,859 and 272,202, respectively. In all arms the auxiliary likelihood term uses only the problem.

The shared repair SFT trained for 57 steps on 1,824 rows. Within each seed all arms used the same order of 2,144 pairs and 134 RPO updates of 16 pairs each, learning rate 0.00004, β = 0.1 and chosen weight 0.2. We grouped sequences within each update using a 2,560-token budget. Cross-study differences can include data and update counts.

| Arm | First | Final | First timeouts | Own repairs | Fixed repairs | Fixed copies | Train seconds¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| replay | 93 (17.61%) | 108 (20.45%) | 57 | 15/403 | 35 (7.83%) | 31 | 541 |
| copy | 73 (13.83%) | 101 (19.13%) | 57 | 28/418 | 36 (8.05%) | 0 | 620 |
| observed | 83 (15.72%) | 95 (17.99%) | 55 | 12/422 | 28 (6.26%) | 0 | 623 |

Each of three training seeds (17, 29, 43) sees the same 176 development tasks, giving 528 first and final decisions per arm. A greedy first answer can receive one greedy retry after a public failure. Each call has 768 new tokens. Own repair denominators vary. In a separate evaluation each model receives the same 149 public failures of the base, giving 447 fixed retries per arm.

¹ Mean job time per preference run on a single A100 40 GB, rounded to seconds. Includes startup and saving. Host load can vary.

## How many more problems were solved?

| Candidate minus control | First | Final | Fixed repairs | First timeouts |
| --- | ---: | ---: | ---: | ---: |
| copy-replay | -3.79 [-7.79, +0.18] | -1.33 [-5.27, +2.73] | +0.22 [-3.99, +4.42] | +0.00 [-2.00, +1.82] |
| observed-copy | +1.89 [-1.95, +5.79] | -1.14 [-5.30, +2.95] | -1.79 [-6.26, +2.70] | -0.38 [-2.98, +2.35] |
| observed-replay | -1.89 [-4.87, +0.77] | -2.46 [-5.92, +0.76] | -1.57 [-6.24, +2.78] | -0.38 [-2.67, +1.86] |

Differences are percentage points. Each paired bootstrap draw resamples 144 contests with all methods and seeds together. The 95% percentile intervals use 10,000 draws with seed 17, conditional on these training runs and without multiple comparison correction.

## When did changing a failed copy work?

| First → second | Failed copies | Changed | Changed and passed | All gains | All losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| replay → copy | 31 | 31 | 3 | 20 | 19 |
| replay → observed | 31 | 31 | 5 | 16 | 23 |
| copy → observed | 0 | 0 | 0 | 18 | 26 |

Pairs share the training seed and original failure. The first three counts track cases where the first repairer returned the unchanged program and failed. Gains and losses cover all 447 attempts. Copy checks strip only surrounding whitespace.

## Single-worker recheck

P4 rechecked 535 distinct passing or timed-out programs. Of these, 0 had both pass and timeout observations on identical tests. The check used one worker instead of three, keeping the same three-second limit per test. Original scores determine selection.

We count programs with both observations in the passing group. Of 268 distinct programs that passed, 268 passed again. Among 267 programs with a timeout and no pass, 0 passed on replay. The rows below have 0 retries without a response matching the new feedback.

| Arm | Original final | Confirmed¹ | Replay final range | Replay first | Replay fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| replay | 108 | 108 | 108 | 93 | 35 |
| copy | 101 | 101 | 101 | 73 | 36 |
| observed | 95 | 95 | 95 | 83 | 28 |

¹ Confirmed means the same first or retry program passed both times. When a changed public observation would require an unobserved retry, the lower bound counts failure and the upper counts success. Fixed repairs retain their original inputs.

## Reproduce the tables

[Per seed](runs.csv) · [Training counts](training-counts.json) · [Data audit](data-audit.json) · [Recheck](stability.json) · [Protocol](../../protocols/expansion.md)

Run at the repository root. Add `--json` for valid draw counts by metric. The anonymous tables support arithmetic checks. Checking the underlying program and task joins requires the private records.

```bash
R=recipes/codeforge-coder-3b
python3 "$R/contexts.py" "$R/results/expansion/matrix.json" --arms replay copy observed \
  --transitions "$R/results/expansion/repair-transitions.json"
```
