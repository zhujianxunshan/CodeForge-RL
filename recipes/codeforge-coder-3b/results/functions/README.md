# Do contest results transfer to Python functions?

[中文](zh-CN.md) · [Protocol](protocol.md) · [Prior use](prior-exposure.md) · [Function workflow](../../../../docs/python-functions.md) · [Paired outcomes](transfer.json) · [Recount](../../verify_functions.py)

**Joint RPO passed 263/492 attempts and Mean RPO passed 261/492.** Matching tasks and training seeds yielded 6 gains, 4 losses and 482 ties for Joint. The difference was +0.41 [-0.81, +1.63] percentage points.

The primary interval includes zero. The direction of transfer remains uncertain.

All 164 HumanEval tasks require a complete Python function here. An earlier HumanEvalPack evaluation used 163 identical prompts. This custom protocol is a transfer diagnostic. It does not select weights or produce an official leaderboard score.

## How often did each model pass?

| Model | Passed | Passed twice | Invalid | Wrong | Runtime error | Timeout | Output limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-Coder 3B | 138/164 (84.15%) | 138 | 0 | 21 | 4 | 1 | 0 |
| Qwen2.5-Coder 7B | 143/164 (87.20%) | 143 | 0 | 19 | 1 | 1 | 0 |
| Released 3B | 144/164 (87.80%) | 144 | 0 | 16 | 3 | 1 | 0 |
| P10 parent (SFT 17) | 123/164 (75.00%) | 123 | 0 | 33 | 8 | 0 | 0 |
| RPO Single | 259/492 (52.64%) | 259 | 3 | 183 | 45 | 2 | 0 |
| RPO Mean | 261/492 (53.05%) | 261 | 2 | 180 | 47 | 2 | 0 |
| RPO Joint | 263/492 (53.46%) | 263 | 3 | 181 | 45 | 0 | 0 |
| DPO Single | 182/492 (36.99%) | 182 | 7 | 210 | 93 | 0 | 0 |
| DPO Mean | 142/492 (28.86%) | 142 | 10 | 219 | 121 | 0 | 0 |
| DPO Joint | 135/492 (27.44%) | 135 | 5 | 221 | 131 | 0 | 0 |
| Official 4B Base | 133/164 (81.10%) | 133 | 4 | 27 | 0 | 0 | 0 |
| Official 4B SFT | 108/164 (65.85%) | 108 | 2 | 46 | 8 | 0 | 0 |
| Official 4B DPO | 109/164 (66.46%) | 109 | 0 | 43 | 10 | 2 | 0 |
| Official 4B RPO | 120/164 (73.17%) | 120 | 0 | 36 | 7 | 1 | 0 |
| Official 4B Edits | 123/164 (75.00%) | 123 | 0 | 38 | 2 | 1 | 0 |
| Community 4B Base | 127/164 (77.44%) | 127 | 0 | 36 | 1 | 0 | 0 |
| Community 4B SFT | 95/164 (57.93%) | 95 | 2 | 59 | 8 | 0 | 0 |
| Community 4B DPO | 84/164 (51.22%) | 84 | 0 | 51 | 28 | 1 | 0 |
| Community 4B RPO | 96/164 (58.54%) | 96 | 2 | 45 | 20 | 1 | 0 |
| Community 4B Edits | 101/164 (61.59%) | 101 | 0 | 49 | 14 | 0 | 0 |

One greedy attempt per task and checkpoint allowed up to 768 new tokens with no retry. The first four rows each cover one run. Each P10 row pools three training seeds on the same 164 tasks. Single uses one negative. Mean and Joint use the same two incorrect programs with different loss reductions. The 4B continuations use one training seed. The two generations of models also differ in formatting and Transformers version.

## Matched differences

Positive differences favor the left model. Attempt counts match tasks and seeds. Task counts first pool seeds within each task. We resampled 164 paired tasks 10,000 times with seed 17 and report the 2.5th and 97.5th percentiles. Intervals omit training-seed uncertainty and have no adjustment for multiple comparisons.

| Contrast | Points [95% interval] | Attempts W/L/T | Tasks W/L/T |
| --- | ---: | ---: | ---: |
| RPO Joint − RPO Mean | +0.41 [-0.81, +1.63] | 6/4/482 | 6/4/154 |
| RPO Joint − RPO Single | +0.81 [-0.20, +2.03] | 6/2/484 | 6/2/156 |
| RPO Mean − RPO Single | +0.41 [-0.61, +1.42] | 6/4/482 | 4/2/158 |
| DPO Joint − DPO Mean | -1.42 [-3.25, +0.41] | 8/15/469 | 7/14/143 |
| DPO Joint − DPO Single | -9.55 [-13.62, -5.89] | 9/56/427 | 6/33/125 |
| DPO Mean − DPO Single | -8.13 [-11.59, -4.88] | 8/48/436 | 5/31/128 |
| RPO Single − DPO Single | +15.65 [+10.16, +21.34] | 88/11/393 | 44/6/114 |
| RPO Mean − DPO Mean | +24.19 [+18.09, +30.28] | 125/6/361 | 53/4/107 |
| RPO Joint − DPO Joint | +26.02 [+19.51, +32.72] | 136/8/348 | 57/4/103 |
| Official 4B DPO − Official 4B SFT | +0.61 [-6.71, +7.93] | 20/19/125 | 20/19/125 |
| Official 4B RPO − Official 4B SFT | +7.32 [+0.61, +14.02] | 22/10/132 | 22/10/132 |
| Official 4B Edits − Official 4B SFT | +9.15 [+3.05, +15.85] | 23/8/133 | 23/8/133 |
| Community 4B DPO − Community 4B SFT | -6.71 [-15.24, +1.83] | 19/30/115 | 19/30/115 |
| Community 4B RPO − Community 4B SFT | +0.61 [-7.32, +8.54] | 23/22/119 | 23/22/119 |
| Community 4B Edits − Community 4B SFT | +3.66 [-3.66, +10.98] | 23/17/124 | 23/17/124 |

## Checks on the judge

All 164 reference implementations passed. Eight deliberately incorrect answers and four invalid answers failed as expected. Each complete test suite had three seconds in an isolated Python 3.12 container. The first run used three workers and the recheck used one for passes and timeouts. The first verdicts remain primary.

The recheck covered 1330 distinct programs. Of the original passes, 1319/1319 passed again. Of the timeout-only programs, 1/11 passed. We assigned the 0 programs that both passed and timed out to the pass group.

## Per-run measurements

Each row shows recorded seconds and peak PyTorch allocations for generation on one A100. A run that reuses completed batches does not measure the cost of generating all answers from scratch.

| Model | Pass | Pass twice | Timeout to pass | Seconds | Peak GiB | Reused batches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-Coder 3B | 138 | 138 | 0 | 110.2 | 7.19 | 0 |
| Qwen2.5-Coder 7B | 143 | 143 | 1 | 143.7 | 16.57 | 0 |
| Released 3B | 144 | 144 | 0 | 155.1 | 7.20 | 0 |
| P10 parent (SFT 17) | 123 | 123 | 0 | 116.0 | 7.20 | 0 |
| RPO Single 17 | 87 | 87 | 0 | 136.5 | 7.20 | 0 |
| RPO Mean 17 | 87 | 87 | 0 | 105.7 | 7.20 | 0 |
| RPO Joint 17 | 88 | 88 | 0 | 128.3 | 7.20 | 0 |
| DPO Single 17 | 69 | 69 | 0 | 126.3 | 7.20 | 0 |
| DPO Mean 17 | 55 | 55 | 0 | 150.2 | 7.20 | 0 |
| DPO Joint 17 | 47 | 47 | 0 | 145.0 | 7.20 | 0 |
| RPO Single 29 | 86 | 86 | 0 | 136.6 | 7.20 | 0 |
| RPO Mean 29 | 87 | 87 | 0 | 136.0 | 7.20 | 0 |
| RPO Joint 29 | 87 | 87 | 0 | 126.3 | 7.20 | 0 |
| DPO Single 29 | 65 | 65 | 0 | 162.7 | 7.20 | 0 |
| DPO Mean 29 | 38 | 38 | 0 | 246.0 | 7.20 | 0 |
| DPO Joint 29 | 43 | 43 | 0 | 140.7 | 7.20 | 0 |
| RPO Single 43 | 86 | 86 | 0 | 135.3 | 7.20 | 0 |
| RPO Mean 43 | 87 | 87 | 0 | 129.9 | 7.20 | 0 |
| RPO Joint 43 | 88 | 88 | 0 | 128.2 | 7.20 | 0 |
| DPO Single 43 | 48 | 48 | 0 | 243.2 | 7.20 | 0 |
| DPO Mean 43 | 49 | 49 | 0 | 247.9 | 7.37 | 0 |
| DPO Joint 43 | 45 | 45 | 0 | 137.7 | 7.20 | 0 |
| Official 4B Base | 133 | 133 | 0 | 392.3 | 10.69 | 0 |
| Official 4B SFT | 108 | 108 | 0 | 322.8 | 10.70 | 0 |
| Official 4B DPO | 109 | 109 | 0 | 226.3 | 10.70 | 0 |
| Official 4B RPO | 120 | 120 | 0 | 245.4 | 10.70 | 0 |
| Official 4B Edits | 123 | 123 | 0 | 228.8 | 10.70 | 0 |
| Community 4B Base | 127 | 127 | 0 | 319.0 | 10.69 | 0 |
| Community 4B SFT | 95 | 95 | 0 | 315.6 | 10.70 | 0 |
| Community 4B DPO | 84 | 84 | 0 | 222.2 | 10.70 | 0 |
| Community 4B RPO | 96 | 96 | 0 | 252.6 | 10.70 | 0 |
| Community 4B Edits | 101 | 101 | 0 | 219.5 | 10.70 | 0 |
