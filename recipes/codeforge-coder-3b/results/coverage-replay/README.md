# Does covering more supervised tasks help when the preference pairs stay fixed?

[中文](zh-CN.md) · [Protocol](protocol.md) · [Screening](nominations.json) · [Inputs](inputs.json) · [Results](summary.json) · [Additional cases](extra-protocol.md)

**First-pass differences were -1.53 [-2.75, -0.56] percentage points against RPO and -1.25 [-2.80, +0.14] against Random.** Brackets show 95% intervals from resampling source groups.

The two intervals do not both lie above zero. The registered criterion for a first-pass gain from allocation was not met.

## Problems and training

Screening 25,443 problems from the training split of BAAI/TACO yielded 1,711 tasks in 1,315 source groups. Group assignment, a code-overlap screen and token limits left 1,294 training and 328 held-out candidates. Only problems where one preselected reference passed every selected test were retained. The training pool has 998 tasks in 724 groups. The project holdout has 240 in 179 groups. These scores cannot be compared to official TACO test results.

All 15 fits start from one Qwen2.5-Coder-3B-Instruct SFT adapter. Each uses the same 1,840 first-answer preference pairs on 1,278 earlier tasks for 115 updates with order seeds 17, 29 and 43. RPO uses the chosen answer in its preference pass. Same recomputes that answer in a separate pass. Random and Coverage insert the same 562 new answers in the same order with allocation seed 17. Random can remove a task's only supervised slot. Coverage replaces repeats only. Every preference loss still uses the original pairs.

| Arm | Supervised tasks/fit | Extra target tokens/fit | Extra passes, 3 fits | GPU seconds, 3 fits |
| --- | ---: | ---: | ---: | ---: |
| DPO | 0 | 0 | 0 | 2038 |
| RPO | 1278 | 0 | 0 | 2054 |
| Same | 1278 | 212573 | 3698 | 2787 |
| Random | 1559 | 260028 | 3771 | 2893 |
| Coverage | 1840 | 258812 | 3834 | 2908 |

Fitting took 1,725 updates and 12,680 A100 seconds. Independent packing checks recovered 18,490 main microbatches and 11,303 extra passes. Extra passes outnumbered main microbatches at 198 updates. Generation took another 16,338 GPU seconds. Matching updates does not match tokens or time.

## Original verdicts

Each policy gets one greedy first answer and at most one retry after a public failure, with 768 new tokens per call. Fixed repairs use the same 148 eligible failures from the bare 3B. Each of the first four rows is one checkpoint. Each later row pools three order seeds, so each task appears three times. Timeouts follow first, own repair and fixed repair order.

| Policy | First | Own repairs/calls | Final | Fixed repair | Fixed copies | Timeouts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B base | 52/240 (21.67%) | 1/148 | 53/240 (22.08%) | 1/148 (0.68%) | 137 | 9 / 7 / 7 |
| 7B base | 67/240 (27.92%) | 3/144 | 70/240 (29.17%) | 6/148 (4.05%) | 81 | 7 / 5 / 5 |
| Released 3B | 59/240 (24.58%) | 4/147 | 63/240 (26.25%) | 2/148 (1.35%) | 7 | 19 / 12 / 12 |
| Shared SFT | 33/240 (13.75%) | 17/160 | 50/240 (20.83%) | 4/148 (2.70%) | 60 | 4 / 7 / 7 |
| DPO | 52/720 (7.22%) | 85/561 | 137/720 (19.03%) | 13/444 (2.93%) | 86 | 13 / 31 / 18 |
| RPO | 86/720 (11.94%) | 55/513 | 141/720 (19.58%) | 10/444 (2.25%) | 92 | 14 / 18 / 19 |
| Same | 80/720 (11.11%) | 60/520 | 140/720 (19.44%) | 10/444 (2.25%) | 90 | 17 / 21 / 18 |
| Random | 84/720 (11.67%) | 63/513 | 147/720 (20.42%) | 9/444 (2.03%) | 94 | 12 / 15 / 18 |
| Coverage | 75/720 (10.42%) | 70/531 | 145/720 (20.14%) | 10/444 (2.25%) | 98 | 19 / 18 / 18 |

Each cell below reports first passes, final passes and fixed repairs with denominators 240, 240 and 148.

| Arm | 17 | 29 | 43 |
| --- | ---: | ---: | ---: |
| DPO | 18 / 51 / 4 | 21 / 43 / 5 | 13 / 43 / 4 |
| RPO | 32 / 49 / 3 | 26 / 46 / 3 | 28 / 46 / 4 |
| Same | 28 / 47 / 4 | 26 / 49 / 3 | 26 / 44 / 3 |
| Random | 28 / 49 / 3 | 27 / 50 / 3 | 29 / 48 / 3 |
| Coverage | 29 / 49 / 4 | 20 / 46 / 3 | 26 / 50 / 3 |

## Paired changes

Cells give differences in percentage points, 95% intervals and left-only/right-only passes. We resample 179 groups 10,000 times with replacement using seed 17. Tasks and training seeds stay together. Rates use ratios of totals. The intervals omit uncertainty from the shared initialization, training seeds, selection and multiple comparisons.

| Left minus right | First | Final | Fixed |
| --- | ---: | ---: | ---: |
| Coverage − RPO | -1.53 [-2.75, -0.56] · 2/13 | +0.56 [-1.20, +2.26] · 19/15 | +0.00 [-0.66, +0.67] · 1/1 |
| Coverage − Random | -1.25 [-2.80, +0.14] · 6/15 | -0.28 [-2.03, +1.41] · 17/19 | +0.23 [+0.00, +0.74] · 1/0 |
| Same − RPO | -0.83 [-1.84, +0.00] · 1/7 | -0.14 [-1.41, +1.09] · 9/10 | +0.00 [-0.66, +0.67] · 1/1 |
| Coverage − Same | -0.69 [-2.02, +0.56] · 8/13 | +0.69 [-1.20, +2.52] · 22/17 | +0.00 [+0.00, +0.00] · 0/0 |
| Random − Same | +0.56 [-0.41, +1.67] · 8/4 | +0.97 [-0.28, +2.38] · 15/8 | -0.23 [-0.74, +0.00] · 0/1 |
| RPO − DPO | +4.72 [+2.33, +7.36] · 41/7 | +0.56 [-1.82, +3.08] · 34/30 | -0.68 [-2.66, +0.75] · 2/5 |
| Coverage − DPO | +3.19 [+1.27, +5.24] · 30/7 | +1.11 [-1.05, +3.35] · 41/33 | -0.68 [-2.21, +0.47] · 1/4 |

## Single-worker rechecks and additional cases

The original judge used three workers and three seconds per case. One worker rechecked 656 distinct programs. Of the original passes, 464/464 passed again. Of those that only timed out, 0/192 passed. The pass group includes 0 programs with both outcomes. Neither check replaces the original verdicts.

Reference checks on 2,671 extra cases across 228 problems retained 2,563 cases on 219 problems. Of 428 distinct original passes with extra tests, 367 passed again. Another 36 original passes lacked extra cases. Cells in the first table give passes on both sets over those audited, then the number of uncovered original passes. An uncovered pass receives no confirmation. No additional repairs were allowed.

| Policy | First | Final | Fixed |
| --- | ---: | ---: | ---: |
| 3B base | 42/49 + 3 | 43/50 + 3 | 1/1 + 0 |
| 7B base | 55/63 + 4 | 58/66 + 4 | 6/6 + 0 |
| Released 3B | 44/52 + 7 | 46/55 + 8 | 0/1 + 1 |
| Shared SFT | 24/28 + 5 | 39/45 + 5 | 3/3 + 1 |
| DPO | 44/47 + 5 | 119/128 + 9 | 10/10 + 3 |
| RPO | 69/77 + 9 | 116/131 + 10 | 7/7 + 3 |
| Same | 64/71 + 9 | 116/130 + 10 | 7/7 + 3 |
| Random | 69/75 + 9 | 120/137 + 10 | 6/6 + 3 |
| Coverage | 60/67 + 8 | 118/134 + 11 | 7/7 + 3 |

This sensitivity check subtracts observed extra failures from original passes. Each cell gives original passes minus failures, then the remaining count over the original denominator. The remaining count includes unaudited programs.

| Policy | First | Final | Fixed |
| --- | ---: | ---: | ---: |
| 3B base | 52 − 7 = 45/240 | 53 − 7 = 46/240 | 1 − 0 = 1/148 |
| 7B base | 67 − 8 = 59/240 | 70 − 8 = 62/240 | 6 − 0 = 6/148 |
| Released 3B | 59 − 8 = 51/240 | 63 − 9 = 54/240 | 2 − 1 = 1/148 |
| Shared SFT | 33 − 4 = 29/240 | 50 − 6 = 44/240 | 4 − 0 = 4/148 |
| DPO | 52 − 3 = 49/720 | 137 − 9 = 128/720 | 13 − 0 = 13/444 |
| RPO | 86 − 8 = 78/720 | 141 − 15 = 126/720 | 10 − 0 = 10/444 |
| Same | 80 − 7 = 73/720 | 140 − 14 = 126/720 | 10 − 0 = 10/444 |
| Random | 84 − 6 = 78/720 | 147 − 17 = 130/720 | 9 − 0 = 9/444 |
| Coverage | 75 − 7 = 68/720 | 145 − 16 = 129/720 | 10 − 0 = 10/444 |

The screens favor short, verifiable Python answers. Grouping and text checks cannot exclude every related task, historical encounter or pretraining overlap. Both test suites are finite. This holdout was excluded from model selection.

[Steps](history.json) · [Batching](packing.json) · [Timing](generation.json) · [Counts](counts.json) · [Recheck](stability.json) · [Extra cases](extra-audit.json) · [Reproduction](../../reproduce.py)
