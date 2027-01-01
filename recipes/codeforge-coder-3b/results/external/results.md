# Independent solving and repair on 416 additional problems

[中文](results.zh-CN.md) · [Problem source](README.md) · [Protocol](../../protocols/heldout.md) · [Checkpoints](checkpoints.json) · [Transfer](../transfer/results.md)

**P3 solver finished at 4.73% and P1 RPO at 4.41%, a difference of +0.32 percentage points.** The 95% paired interval over 285 contests was [−0.56, +1.32] points. Each group attempted the same 416 problems with three training seeds. They solved 59 and 55 of 1,248 attempts, respectively.

The interval includes zero. This comparison does not establish a higher final solve rate for the candidate.

## What each comparison measures

We selected a method from each of P1–P4 on 176 separate development tasks. Development outcomes also determined the primary candidate P3 solver from P3 and P4 and the demo checkpoint `p3solver43`. All family choices, three seeds and checkpoint digests were frozen before scoring predictions on these 416 problems. The single primary comparison is final solve rate against the selected P1 preference-loss baseline. The training data, filtering, number of updates and objectives can all differ across studies.

Each problem gets one greedy solution and up to one retry if a public example exposes an error. Each call allows 768 new tokens. Hidden-only failures produce no feedback. Separately, all repairers receive the same 367 public failures of the base. The denominator for own repairs varies by solver.

| System | First | Final | First timeouts | Own repairs | Fixed repairs | Fixed copies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3B | 3.12% | 3.37% | 1.92% | 1/367 | 0.27% | 94.55% |
| GRPO | 3.37% | 3.85% | 2.40% | 2/358 | 0.00% | 31.61% |
| DPO | 5.05% | 5.53% | 9.13% | 2/366 | 0.82% | 1.91% |
| GRPO → DPO | 3.37% | 4.33% | 2.40% | 4/358 | 0.82% | 1.91% |
| P1 RPO | 3.29% | 4.41% | 6.25% | 14/1,121 | 1.45% | 5.36% |
| P2 DPO | 3.45% | 4.73% | 7.21% | 16/1,125 | 1.54% | 4.09% |
| P3 solver | 3.85% | 4.73% | 5.53% | 11/1,112 | 1.36% | 9.26% |
| P4 replay | 4.01% | 5.13% | 7.69% | 14/1,111 | 1.73% | 3.00% |

Qwen 3B is Qwen2.5-Coder-3B-Instruct. GRPO is an earlier checkpoint and DPO is the [public adapter](https://huggingface.co/shiyunliu/CodeForge-Coder-3B). The arrow uses GRPO for solving and the public DPO adapter for repair. These four controls each run once. P1–P4 report the mean of all three training seeds, without selecting the best of three answers. P1 RPO and P2 DPO share historical preference pairs and follow a separate training path from the public adapter.

## Paired changes and uncertainty

| Candidate minus | First | Final | Fixed repairs | First timeouts |
| --- | ---: | ---: | ---: | ---: |
| Qwen 3B | +0.72 [−0.79, +2.18] | +1.36 [−0.32, +3.09] | +1.09 [+0.26, +2.19] | +3.61 [+1.68, +5.66] |
| GRPO | +0.48 [−1.27, +2.28] | +0.88 [−0.77, +2.62] | +1.36 [+0.36, +2.62] | +3.12 [+1.04, +5.37] |
| DPO | −1.20 [−2.92, +0.47] | −0.80 [−2.51, +0.82] | +0.54 [−0.47, +1.72] | −3.61 [−6.05, −1.27] |
| GRPO → DPO | +0.48 [−1.27, +2.28] | +0.40 [−1.33, +2.18] | +0.54 [−0.47, +1.72] | +3.12 [+1.04, +5.37] |
| P1 RPO | +0.56 [−0.40, +1.65] | +0.32 [−0.56, +1.32] | −0.09 [−0.64, +0.44] | −0.72 [−2.32, +0.86] |
| P2 DPO | +0.40 [−0.57, +1.46] | +0.00 [−0.91, +0.96] | −0.18 [−0.98, +0.47] | −1.68 [−3.58, +0.08] |
| P4 replay | −0.16 [−1.59, +1.27] | −0.40 [−1.91, +1.12] | −0.36 [−1.36, +0.43] | −2.16 [−3.97, −0.39] |

Differences are percentage points. Each bootstrap draw samples 285 contests with replacement. We keep all tasks, models and seeds together within a contest and compute task-weighted differences. Intervals use the 2.5th and 97.5th percentiles of 10,000 draws with seed 17. They exclude retraining variability and have no multiplicity adjustment.

The candidate misses at least one of the four directional checks against P1. These require higher final and fixed repair rates, no drop in first solves and no increase in first timeouts.

## How much did the solved sets change?

We paired the same problem and training seed, giving 1,248 comparisons each for first and final solves. Fixed repairs use the same 367 base failures per seed. A problem can count up to three times. Gains are passes unique to P3 solver, losses are passes unique to P1 RPO.

| Stage | Both passed | Gained | Lost | Neither passed | Pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 29 | 19 | 12 | 1188 | 1248 |
| Final | 42 | 17 | 13 | 1176 | 1248 |
| Fixed repairs | 13 | 2 | 3 | 1083 | 1101 |

This exploratory analysis was added before independent scoring. It does not affect selection or inference for the primary outcome. Check the [tables by seed](paired-solves.json) and [method](../../protocols/README.md).

## Counts by checkpoint

| Model | First | Hidden only | First timeouts | Own repairs | Final | Fixed repairs | Fixed copies | Fixed timeouts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 13 | 17 | 8 | 1/367 | 14 | 1 | 347 | 6 |
| grpo | 14 | 19 | 10 | 2/358 | 16 | 0 | 116 | 6 |
| released | 21 | 20 | 38 | 2/366 | 23 | 3 | 7 | 10 |
| grpo/released | 14 | 19 | 10 | 4/358 | 18 | 3 | 7 | 10 |
| rpo17 | 13 | 20 | 25 | 3/376 | 16 | 5 | 22 | 21 |
| rpo29 | 13 | 25 | 22 | 4/371 | 17 | 6 | 20 | 18 |
| rpo43 | 15 | 21 | 31 | 7/374 | 22 | 5 | 17 | 19 |
| dpo17 | 14 | 21 | 30 | 4/375 | 18 | 5 | 15 | 17 |
| dpo29 | 14 | 25 | 29 | 5/372 | 19 | 5 | 14 | 20 |
| dpo43 | 15 | 17 | 31 | 7/378 | 22 | 7 | 16 | 21 |
| p3solver17 | 15 | 20 | 23 | 2/369 | 17 | 5 | 33 | 13 |
| p3solver29 | 16 | 18 | 21 | 5/371 | 21 | 6 | 35 | 13 |
| p3solver43 | 17 | 18 | 25 | 4/372 | 21 | 4 | 34 | 13 |
| p4replay17 | 20 | 21 | 31 | 3/371 | 23 | 7 | 11 | 22 |
| p4replay29 | 15 | 22 | 31 | 6/368 | 21 | 6 | 11 | 21 |
| p4replay43 | 15 | 19 | 34 | 5/372 | 20 | 6 | 11 | 22 |

## Single-worker recheck

We reran 709 distinct passing or timed-out programs. Of those, 1 had both passing and timeout observations on the same tests. We counted those in the passing group and reran each once. We used one worker after the original three, retaining the three-second per-case limit.

| System | Original final | Confirmed | Replay final | Unseen retries | Replay first | Replay fixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3B | 14/416 | 14 | 14 | 0 | 13 | 1/367 |
| GRPO | 16/416 | 16 | 16 | 0 | 14 | 0/367 |
| DPO | 23/416 | 23 | 23–24 | 1 | 21 | 3/367 |
| GRPO → DPO | 18/416 | 18 | 18 | 0 | 14 | 3/367 |
| P1 RPO | 55/1,248 | 55 | 55 | 0 | 41 | 17/1,101 |
| P2 DPO | 59/1,248 | 59 | 59–60 | 1 | 43 | 17/1,101 |
| P3 solver | 59/1,248 | 59 | 59 | 0 | 48 | 15/1,101 |
| P4 replay | 64/1,248 | 64 | 64 | 0 | 50 | 19/1,101 |

Confirmed solves require the same first answer or repair to pass twice. A new or changed public failure would need a retry that was never generated. The bounds count each such retry as either failure or success. Fixed retries retain their original inputs. We preserve the original scores and selection. See [status transitions](stability.json) and [sensitivity counts](sensitivity.json).

## How many original passes survived additional official tests?

Of 416 tasks, 96 had further eligible tests, with 1,698 new cases in total. We found 199 distinct original passes by task, test fingerprint and exact source. Only 31 could be audited. Of those, 31 passed again and 0 failed. We had no further checks for 168 programs. Their correctness remains uncertain.

Subtracting only observed failures, the P3 minus P1 final-pass difference was +0.32 percentage points with a paired 95% interval of [−0.56, +1.32]. Retained counts include passes without additional coverage. We generated no new answers and kept the primary scores and denominators unchanged.

| System | Measure | Original | Passed both | Failures | Uncovered | Retained / N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3B | First | 13 | 2 | 0 | 11 | 13/416 |
| Qwen 3B | Final | 14 | 2 | 0 | 12 | 14/416 |
| Qwen 3B | Fixed | 1 | 0 | 0 | 1 | 1/367 |
| GRPO | First | 14 | 3 | 0 | 11 | 14/416 |
| GRPO | Final | 16 | 3 | 0 | 13 | 16/416 |
| GRPO | Fixed | 0 | 0 | 0 | 0 | 0/367 |
| DPO | First | 21 | 6 | 0 | 15 | 21/416 |
| DPO | Final | 23 | 6 | 0 | 17 | 23/416 |
| DPO | Fixed | 3 | 1 | 0 | 2 | 3/367 |
| GRPO → DPO | First | 14 | 3 | 0 | 11 | 14/416 |
| GRPO → DPO | Final | 18 | 4 | 0 | 14 | 18/416 |
| GRPO → DPO | Fixed | 3 | 1 | 0 | 2 | 3/367 |
| P1 RPO | First | 41 | 7 | 0 | 34 | 41/1,248 |
| P1 RPO | Final | 55 | 8 | 0 | 47 | 55/1,248 |
| P1 RPO | Fixed | 16 | 2 | 0 | 14 | 16/1,101 |
| P2 DPO | First | 43 | 6 | 0 | 37 | 43/1,248 |
| P2 DPO | Final | 59 | 9 | 0 | 50 | 59/1,248 |
| P2 DPO | Fixed | 17 | 3 | 0 | 14 | 17/1,101 |
| P3 solver | First | 48 | 7 | 0 | 41 | 48/1,248 |
| P3 solver | Final | 59 | 9 | 0 | 50 | 59/1,248 |
| P3 solver | Fixed | 15 | 0 | 0 | 15 | 15/1,101 |
| P4 replay | First | 50 | 9 | 0 | 41 | 50/1,248 |
| P4 replay | Final | 64 | 9 | 0 | 55 | 64/1,248 |
| P4 replay | Fixed | 19 | 3 | 0 | 16 | 19/1,101 |

The table counts attempts. Identical programs can occur across systems, seeds and phases. See the [audit plan](extra-protocol.md), [per-checkpoint records](additional.json) and [verification script](../../verify_additional.py).

## Reproduction and scope

The problems come from a public Open-R1 Codeforces training split. Pretraining overlap is unknown. Only subsets of official checks and examples were used. Passing them does not guarantee correctness for every input. Filtering favors English, text-only problems with standard input and output.

From the repository root, verify the plans and development selection and recompute the intervals from anonymous contest counts. The original programs, cases, statements and private joins are excluded.

```bash
R=recipes/codeforge-coder-3b
python3 "$R/heldout.py" --verify-dev "$R" \
  --selection "$R/results/external/checkpoints.json" \
  --counts "$R/results/external/matrix.json" \
  --transfer "$R/results/transfer/counts.json"
python3 "$R/paired_solves.py"
```
