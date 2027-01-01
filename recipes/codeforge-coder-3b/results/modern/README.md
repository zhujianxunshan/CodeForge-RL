# How does the same recipe perform on two Qwen3.5-4B checkpoints?

[中文](zh-CN.md) · [Protocol](protocol.md) · [Inputs](inputs.json) · [Results](dev-summary.json) · [Recheck](dev-stability.json) · [Runtime amendment](native.md)

On 176 development tasks the **base, SFT, DPO, RPO and edit-guard RPO** policies solved **86 → 37 → 27 → 43 → 50** tasks for the official model and **57 → 35 → 16 → 27 → 34** for the community model, including one possible repair. All three preference runs start independently from their family's SFT weights.

We used the text components of [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) and the community release [reaperdoesntknow/Qwen3.5-4B-Coder](https://huggingface.co/reaperdoesntknow/Qwen3.5-4B-Coder). Overlap between the community model's training data and these tasks is unknown. All fits use seed 17 and the direct-answer profile. This development analysis cannot change the selection on the 416 separate problems.

## Solving and repair

| Model | First | First timeouts | Public failures | Added | Final | Fixed repairs | Fixed copies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official Base | 76 | 5 | 48 | 10 | 86/176 (48.86%) | 50/149 (33.56%) | 11 |
| Official SFT | 8 | 2 | 162 | 29 | 37/176 (21.02%) | 23/149 (15.44%) | 19 |
| Official DPO | 11 | 4 | 129 | 16 | 27/176 (15.34%) | 40/149 (26.85%) | 1 |
| Official RPO | 19 | 8 | 136 | 24 | 43/176 (24.43%) | 38/149 (25.50%) | 1 |
| Official Edits | 24 | 7 | 133 | 26 | 50/176 (28.41%) | 38/149 (25.50%) | 1 |
| Community Base | 53 | 9 | 103 | 4 | 57/176 (32.39%) | 21/149 (14.09%) | 58 |
| Community SFT | 5 | 1 | 165 | 30 | 35/176 (19.89%) | 22/149 (14.77%) | 17 |
| Community DPO | 4 | 5 | 152 | 12 | 16/176 (9.09%) | 15/149 (10.07%) | 0 |
| Community RPO | 11 | 11 | 156 | 16 | 27/176 (15.34%) | 27/149 (18.12%) | 0 |
| Community Edits | 19 | 7 | 146 | 15 | 34/176 (19.32%) | 34/149 (22.82%) | 0 |

A public failure allows one repair. Final passes add successful repairs of the model's own answers to first passes. Fixed repair gives all models the same 149 failed 3B programs and feedback. These passes cannot be added to first passes.

## Prespecified paired comparisons

Changes are left minus right in percentage points with 95% intervals. The last column counts final passes unique to each side and tasks with equal verdicts.

| Contrast | Final | First | Fixed | Left/right/tied |
| --- | ---: | ---: | ---: | ---: |
| Community Base − Official Base | -16.48 [-23.26, -9.81] | -13.07 [-20.00, -6.18] | -19.46 [-27.14, -12.00] | 7/36/133 |
| Official SFT − Official Base | -27.84 [-34.94, -21.05] | -38.64 [-45.45, -31.93] | -18.12 [-25.95, -10.46] | 5/54/117 |
| Official DPO − Official SFT | -5.68 [-12.29, +1.12] | +1.70 [-2.67, +6.04] | +11.41 [+4.64, +18.54] | 13/23/140 |
| Official RPO − Official DPO | +9.09 [+2.94, +15.25] | +4.55 [+0.00, +9.04] | -1.34 [-6.90, +4.29] | 24/8/144 |
| Official Edits − Official DPO | +13.07 [+6.63, +19.65] | +7.39 [+2.84, +12.36] | -1.34 [-8.12, +5.23] | 30/7/139 |
| Official Edits − Official RPO | +3.98 [-2.38, +10.80] | +2.84 [-2.26, +8.14] | +0.00 [-5.56, +5.48] | 21/14/141 |
| Community SFT − Community Base | -12.50 [-19.21, -5.99] | -27.27 [-34.09, -20.96] | +0.67 [-5.48, +7.19] | 8/30/138 |
| Community DPO − Community SFT | -10.80 [-17.44, -4.60] | -0.57 [-3.53, +2.33] | -4.70 [-11.11, +1.41] | 7/26/143 |
| Community RPO − Community DPO | +6.25 [+1.73, +10.86] | +3.98 [+1.09, +7.43] | +8.05 [+4.00, +12.67] | 14/3/159 |
| Community Edits − Community DPO | +10.23 [+4.97, +15.73] | +8.52 [+4.44, +12.92] | +12.75 [+7.64, +18.24] | 22/4/150 |
| Community Edits − Community RPO | +3.98 [-1.15, +9.04] | +4.55 [+0.57, +8.60] | +4.70 [-1.30, +10.67] | 14/7/155 |

Each task gets one greedy first answer per seed, then at most one retry on a public failure. Each call allows 768 new tokens. Changes are in percentage points with 95% percentile intervals. We drew 144 contests with replacement 10,000 times using seed 17. Each draw keeps all tasks, conditions and training seeds in each contest together and recomputes ratios of totals. Intervals omit training-seed uncertainty and have no multiple-comparison adjustment.

## Optimization and elapsed time

Each SFT fit took 105 steps on 3,360 examples from 1,542 tasks. Each preference fit took 115 steps on 1,840 pairs from 1,278 tasks. Rank-16 q/v LoRA updates 1,835,008 parameters across eight full-attention layers. Of 24,026 observed edit positions per fit, the penalty was active on 5,040 for the official model and 5,096 for the community one.

Each cell shows job seconds on one A100. The eight complete study fits took 900 steps and 6,846 seconds in total. Generation took 10,642 seconds. Earlier interrupted work, diagnostics, queueing and judging are excluded. A and B identify runtime sites in the same order as the timing columns.

| Policy | Stage fit | First | Own | Fixed | Sites |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official Base | – | 412 | 240 | 372 | –ABA |
| Official SFT | 617 | 330 | 319 | 265 | AABA |
| Official DPO | 931 | 464 | 346 | 358 | BBBB |
| Official RPO | 925 | 409 | 344 | 324 | BBBB |
| Official Edits | 934 | 442 | 339 | 370 | BBBB |
| Community Base | – | 419 | 304 | 332 | –BBB |
| Community SFT | 628 | 312 | 290 | 273 | BBBB |
| Community DPO | 957 | 466 | 416 | 399 | BBBB |
| Community RPO | 915 | 394 | 319 | 349 | BBBB |
| Community Edits | 939 | 471 | 238 | 326 | BBBB |

## Did identical weights reproduce the same programs?

Three cold-cache runs on the second machine used two synthetic prompts. Each run was compared with the first machine. A numerical match requires absolute differences below 0.00001 for both losses and the initial gradient norm. Ranges cover the three new runs.

| Base | Outputs match | Scalars match | Initial loss | Updated loss | Gradient norm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official Base | 3/3 | 0/3 | 0.573270–0.576815 | 0.527704–0.535106 | 2.036281–2.049637 |
| Community Base | 2/3 | 2/3 | 0.660789–0.662688 | 0.636438–0.637487 | 1.226782–1.233765 |

In a seven-run crossover for the community model, exchanging the Triton tuning record for gated layer normalization changed the second answer. Fixing that entry while retuning the rest reproduced only two of three runs. None of the seven interventions met the numerical tolerance. A single fixed setting therefore offers no reproduction guarantee.

After the community continuations were interrupted, we restarted from the base on B and scored only that complete series. The table compares generated text across runs, including empty answers. Base weights are identical. The SFT comparison changes both retraining and inference. Text differences alone do not imply score differences. The official series keeps its original mixed placement.

| Model | Input | Same | Changed | Both empty | Earlier empty | Current empty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Community Base | First | 176 | 0 | 9 | 9 | 9 |
| Community Base | Fixed | 119 | 30 | 0 | 2 | 3 |
| Community SFT | First | 109 | 67 | 4 | 8 | 4 |
| Community SFT | Fixed | 97 | 52 | 0 | 0 | 0 |

## Single-worker recheck

We rechecked 839 distinct programs. Of the original passes, 662/662 passed again. Of the timeout-only programs, 4/177 passed. The pass group includes 2 programs that originally had both verdicts.

| Model | First twice | Final confirmed | Final replay | Unobserved | Fixed twice | Fixed replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Community Base | 53 | 57 | 58 | 0 | 21 | 21 |
| Community DPO | 4 | 16 | 16 | 0 | 15 | 15 |
| Community Edits | 19 | 34 | 34 | 0 | 34 | 34 |
| Community RPO | 11 | 27 | 29 | 0 | 27 | 27 |
| Community SFT | 5 | 35 | 35 | 0 | 22 | 22 |
| Official Base | 76 | 86 | 88 | 0 | 50 | 50 |
| Official DPO | 11 | 27 | 28 | 0 | 40 | 40 |
| Official Edits | 24 | 50 | 50 | 0 | 38 | 38 |
| Official RPO | 19 | 43 | 43 | 0 | 38 | 38 |
| Official SFT | 8 | 37 | 37 | 0 | 23 | 23 |

The recheck runs only passing or timed-out programs, still with three seconds per case. Confirmed passes require the same program to pass twice. When a rerun changes public feedback, no response to that new message was observed. Ranges count all such repairs first as failures, then as successes. Fixed replay uses the original requests. All headline results retain the original judgments.

## Length and stopping behavior

The original files retain only extracted programs. Median length counts characters among nonempty outputs. We count parse errors separately and check for function definitions only in successfully parsed programs.

| Model | Empty | Median chars | Parse error | Function | First passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official Base | 41 | 672 | 0 | 108 | 76 |
| Official SFT | 3 | 97 | 2 | 0 | 8 |
| Official DPO | 29 | 209 | 34 | 0 | 11 |
| Official RPO | 13 | 204 | 10 | 0 | 19 |
| Official Edits | 10 | 187.0 | 7 | 1 | 24 |
| Community Base | 9 | 528 | 1 | 116 | 53 |
| Community SFT | 4 | 98.0 | 5 | 1 | 5 |
| Community DPO | 19 | 188 | 33 | 0 | 4 |
| Community RPO | 6 | 187.0 | 16 | 1 | 11 |
| Community Edits | 7 | 147 | 7 | 4 | 19 |

We then regenerated every first answer on runtime B with the same requests and budgets. For each stop reason, entries show invalid outputs over all completions with that stop. The final column counts identical extracted strings across the 176 problems.

| Model | Limit | EOS | Fence | Other | Tokens | Both invalid | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official Base | 44/44 | — | 0/132 | — | 68750 | 36 | 113 |
| Official SFT | 4/4 | — | 0/172 | — | 11615 | 3 | 159 |
| Official DPO | 29/29 | — | 0/147 | — | 40723 | 29 | 176 |
| Official RPO | 12/12 | — | 0/164 | — | 26331 | 10 | 118 |
| Official Edits | 10/10 | — | 0/166 | — | 23400 | 10 | 176 |
| Community Base | 9/9 | — | 0/167 | — | 41522 | 9 | 176 |
| Community SFT | 4/4 | — | 0/172 | — | 11954 | 4 | 176 |
| Community DPO | 17/17 | — | 0/159 | — | 31958 | 14 | 110 |
| Community RPO | 6/6 | — | 0/170 | — | 21680 | 6 | 176 |
| Community Edits | 7/7 | — | 0/169 | — | 18438 | 7 | 176 |

Repeat generation used 4,194 A100 seconds. Two empty strings may hide different discarded text. No repeated program was scored and the original results stay fixed. These associations cannot isolate a single cause.

[Stop diagnostic protocol](stops.md) · [Counters](stop-counts.json) · [Verifier](../../verify_stops.py)

[Fit records](training-counts.json) · [Steps](history.json) · [Timing](dev-costs.json) · [Contest counts](dev-counts.json) · [Probes](probes.json) · [Placement](placement.json) · [Crossover design](crossover.md)
