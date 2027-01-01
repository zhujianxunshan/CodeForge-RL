# Can SFT preserve first answers on Qwen3.5-4B?

[中文](zh-CN.md) · [Protocol](protocol.md) · [Inputs](inputs.json) · [Results](dev-summary.json) · [Original controls](../modern/README.md) · [Training options](../../../../docs/first-answer-kl.md)

**First-pass difference for Prefix minus Uniform was +1.14 [-3.98, +6.40] percentage points.** Prefix alone solved 12 tasks. Uniform alone solved 10.

The interval includes zero. It establishes neither a benefit for Prefix nor equivalence.

Prefix missed the criterion for a dual gain over Base. Both the first and fixed-repair intervals must lie above zero, with no decrease in final solves.

## Solving and repair

Base, Uniform and Prefix all solved 86 problems. Retries contributed 10, 9 and 7 solves respectively. Each model made different first-pass errors. On the same failed programs the fixed repair rate changed by -10.07 [-17.05, -3.25] percentage points for Prefix versus Base.

The 176 development tasks come from 144 contests. Each public failure gets one repair. Empty extractions get no retry. Fixed repairs use the same 149 public failures from the 3B base. A fixed copy reproduces the failing program after stripping surrounding whitespace.

| Method | First | Own repairs/calls | Final | Fixed repairs | Fixed copies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 76/176 (43.18%) | 10/48 | 86/176 (48.86%) | 50/149 (33.56%) | 11 |
| SFT | 8/176 (4.55%) | 29/162 | 37/176 (21.02%) | 23/149 (15.44%) | 19 |
| Gentle | 25/176 (14.20%) | 8/131 | 33/176 (18.75%) | 30/149 (20.13%) | 42 |
| DFT | 43/176 (24.43%) | 15/117 | 58/176 (32.95%) | 33/149 (22.15%) | 7 |
| Uniform | 77/176 (43.75%) | 9/55 | 86/176 (48.86%) | 38/149 (25.50%) | 11 |
| Prefix | 79/176 (44.89%) | 7/53 | 86/176 (48.86%) | 35/149 (23.49%) | 12 |

## Paired changes

Each cell shows the left-minus-right difference in percentage points, 95% interval and left-only/right-only wins. The bootstrap samples contests with replacement 10,000 times with seed 17 and computes ratios of totals. First pass in the first row is the primary comparison. There is no multiplicity adjustment.

| Contrast | First | Final | Fixed |
| --- | ---: | ---: | ---: |
| Prefix − Uniform | +1.14 [-3.98, +6.40] · 12/10 | +0.00 [-5.17, +5.29] · 11/11 | -2.01 [-6.45, +2.10] · 4/7 |
| Prefix − DFT | +20.45 [+13.81, +27.37] · 45/9 | +15.91 [+8.89, +22.94] · 39/11 | +1.34 [-3.50, +6.16] · 9/7 |
| Uniform − DFT | +19.32 [+12.57, +26.38] · 42/8 | +15.91 [+8.51, +23.26] · 40/12 | +3.36 [-1.46, +8.55] · 10/5 |
| DFT − Gentle | +10.23 [+5.11, +15.38] · 21/3 | +14.20 [+8.47, +20.12] · 29/4 | +2.01 [-4.27, +8.39] · 13/10 |
| Gentle − SFT | +9.66 [+5.65, +14.04] · 17/0 | -2.27 [-8.00, +3.37] · 12/16 | +4.70 [-2.08, +11.49] · 17/10 |
| SFT − Base | -38.64 [-45.45, -31.93] · 0/68 | -27.84 [-34.94, -21.05] · 5/54 | -18.12 [-25.95, -10.46] · 7/34 |
| Gentle − Base | -28.98 [-35.80, -22.29] · 3/54 | -30.11 [-37.64, -22.86] · 7/60 | -13.42 [-20.89, -6.04] · 8/28 |
| DFT − Base | -18.75 [-25.70, -12.12] · 12/45 | -15.91 [-23.73, -8.33] · 16/44 | -11.41 [-18.71, -4.00] · 9/26 |
| Uniform − Base | +0.57 [-6.25, +7.47] · 18/17 | +0.00 [-7.18, +7.30] · 20/20 | -8.05 [-15.03, -1.31] · 9/21 |
| Prefix − Base | +1.70 [-4.09, +7.78] · 15/12 | +0.00 [-5.92, +6.18] · 15/15 | -10.07 [-17.05, -3.25] · 8/23 |

## What changed

Original SFT reduced first passes from 76 to 8. In the 3,360 training examples, 152 of 1,536 first-answer targets define functions, compared with 1,463 of 1,824 repair targets. This difference motivated a check of coding style. It does not explain the regression on its own.

The four new fits use 0.00001 instead of the original 0.0001. Gentle retains cross-entropy. DFT scales the gradient by the student's probability of each target token. Both KL variants add full-vocabulary forward KL from the frozen base to DFT at up to 16 positions per first answer, with weight 1. The masks have 24,487 positions each, 6,961 in common. They differ on 1,504 first-answer rows. Every fit uses the same edit weights, copy penalty and data order.

Each fit uses 105 updates and 1,080 student passes. KL is the mean across first-answer rows under teacher forcing. The additional passes retain the original microbatches. Durations are job seconds on a single A100. Generation covers all three request types.

| New fit | Fit seconds | Extra passes | Mean KL | Generation seconds |
| --- | ---: | ---: | ---: | ---: |
| Gentle | 622 | 0 | — | 1129 |
| DFT | 642 | 0 | — | 1113 |
| Uniform | 760 | 775 | 0.004495 | 1054 |
| Prefix | 764 | 775 | 0.003518 | 1097 |

## Program extraction and timeouts

Length is the median number of characters among nonempty first programs. We count functions only in parseable programs. Timeouts are given for first, own repair and fixed repair, in that order. Generation is greedy with up to 768 new tokens per request.

| Method | Empty | Parse error | With functions | Median length | Timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 41 | 0 | 108 | 672 | 5 / 2 / 5 |
| SFT | 3 | 2 | 0 | 97 | 2 / 8 / 12 |
| Gentle | 12 | 0 | 18 | 148.5 | 5 / 3 / 12 |
| DFT | 5 | 1 | 25 | 211 | 5 / 2 / 7 |
| Uniform | 30 | 0 | 118 | 675.0 | 4 / 2 / 9 |
| Prefix | 27 | 0 | 122 | 701 | 6 / 2 / 10 |

## Recheck and limitations

The original judge used three workers and three seconds per case. One worker rechecked 395 distinct programs for the four new policies. Of the original passes, 337/337 passed again. In the timeout-only group, 5/58 passed. The pass group includes 0 programs with both verdicts. Original scores are retained. The official base and original SFT reuse the previous executions and rechecks.

| Arm | First / 176 | Final / 176 | Fixed / 149 | Unknown retries |
| --- | ---: | ---: | ---: | ---: |
| Base | 76 → 78 | 86 → 88 | 50 → 50 | 0 |
| SFT | 8 → 8 | 37 → 37 | 23 → 23 | 0 |
| Gentle | 25 → 26 | 33 → 34 | 30 → 30 | 0 |
| DFT | 43 → 44 | 58 → 59 | 33 → 34 | 0 |
| Uniform | 77 → 78 | 86 → 87 | 38 → 38 | 0 |
| Prefix | 79 → 79 | 86 → 86 | 35 → 36 | 0 |

Each cell shows original passes → replayed passes. If the public feedback changed, the model's new retry is unknown. Ranges count all such retries as failures at one end and passes at the other. Fixed repairs keep the original inputs. The two controls use the [earlier recheck](../modern/dev-stability.json).

Earlier development results influenced this design. Each arm uses one training seed. Reused controls can differ in runtime placement and numerics. Intervals measure only contest sampling. Neither the independent 416 tasks nor the TACO holdout was used to choose a checkpoint.

[Training](training-counts.json) · [Steps](history.json) · [Timing](dev-costs.json) · [Generation](dev-diagnostics.json) · [Contests](dev-counts.json) · [Recheck](dev-stability.json)
