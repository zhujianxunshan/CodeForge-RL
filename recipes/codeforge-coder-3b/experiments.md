# From fixing a submission to solving a new problem

[中文](experiments.zh-CN.md) · [Run the 3B adapter](README.md) · [Protocols](protocols/README.md) · [Toolkit](../../README.md)

**The new recipe finished four more attempts than RPO on 416 independently scored problems.** Including one possible repair, the total across three training seeds went from 55/1,248 to 59/1,248. The paired 95% interval includes zero. The new recipe fixed one fewer program in 1,101 attempts at identical mistakes. We kept the existing public adapter.

## Why measure three outcomes?

The [original project](https://github.com/zhujianxunshan/CodeRepair-PostTraining) taught a model to fix errors using 8,192 examples, then rewarded repairs that passed execution tests. First attempts regressed on some evaluation sets. A new DPO stage compared 2,048 pairs of first attempts. We turned sampling, isolated execution, dataset construction, training and evaluation into CodeForge-RL. The toolkit loads that [historical 3B adapter](https://huggingface.co/shiyunliu/CodeForge-Coder-3B). The later experiments track fresh training runs separately.

Measure the **first answer** on each problem. A public failure allows one retry. **Final passes** count first passes plus successful retries. Changing the solver changes which errors remain. For **fixed repairs**, each model also sees the same failed programs and public feedback.

## What did the independent test show?

| Recipe | First | Final | Fixed repairs |
| --- | ---: | ---: | ---: |
| P1 · RPO | 41/1,248 | 55/1,248 | 16/1,101 |
| P3 · RPO on rejudged data | 48/1,248 | 59/1,248 | 15/1,101 |

Configurations were selected on development problems before comparison on [416 Codeforces problems](results/external/results.md). Each seed produced one greedy first attempt per problem. P3 used problem-only preference prompts. It gained 17 final passes and lost 13, a difference of +0.32 [-0.56, +1.32] percentage points. P3 changed both the data and the associated training procedure, so this comparison cannot isolate label cleaning.

In separate single-model runs, bare 3B, released 3B and [bare 7B](results/reference7b/results.md) passed 13, 21 and 24 first attempts, finishing at 14, 23 and 24. The released adapter timed out more often. The 7B comparison was added after observing the 3B results. Similar counts do not establish equivalence.

## Which changes affected solving and repair?

Selected paired contrasts on the same 176 development problems. Cells show the left method minus the right in percentage points, with 95% intervals. Each arm has 528 first attempts and 447 fixed repairs. We resampled whole contests 10,000 times, keeping all three training seeds together. Intervals cover problem sampling, with no adjustment for training variability, multiple comparisons or reuse of development results.

| Question | Contrast | First | Final | Fixed repairs |
| --- | --- | ---: | ---: | ---: |
| [P1 · Extra supervision](results/preferences/README.md) | RPO − DPO | +0.57 [-1.30, +2.30] | +0.38 [-1.95, +2.61] | -0.22 [-1.51, +0.87] |
| [P1 · Reference-free training](results/preferences/README.md) | SimPO − DPO | +0.38 [-2.76, +3.50] | 0.00 [-3.20, +3.11] | +1.34 [-1.41, +4.22] |
| [P2 · Error context](results/conditioning/README.md) | Public − DPO | -0.95 [-4.81, +3.01] | -2.08 [-6.43, +2.33] | -0.45 [-5.32, +4.32] |
| [P3 · Positive prompt](results/anchor/README.md) | Anchor − Mixed | -0.57 [-1.81, +0.58] | +0.76 [-1.27, +2.94] | +0.22 [-2.03, +2.53] |
| [P4 · Failed repairs](results/expansion/README.md) | Observed − Copy | +1.89 [-1.95, +5.79] | -1.14 [-5.30, +2.95] | -1.79 [-6.26, +2.70] |
| [P5 · Target source after SFT](results/targets/README.md) | Fresh − Relabel | +1.14 [-0.79, +3.17] | +0.19 [-1.90, +2.21] | +0.22 [-0.88, +1.45] |
| [P6 · Positive likelihood](results/positive/README.md) | DPOP − DPO | -4.36 [-8.33, -0.38] | -4.55 [-8.62, -0.57] | -3.13 [-7.43, +0.46] |
| [P7 · SFT coverage after RPO](results/breadth/README.md) | Broad − Narrow | -1.14 [-4.17, +1.72] | -1.70 [-5.20, +1.69] | +0.89 [-0.71, +3.05] |
| [P7 · Preference coverage after RPO](results/breadth/README.md) | Spread − Broad | -7.95 [-11.86, -4.24] | -5.11 [-9.21, -1.33] | -0.67 [-3.44, +1.92] |
| [P8 · Edit positions](results/edits/README.md) | Edits − RPO | -4.17 [-7.90, -0.76] | -2.46 [-6.40, +1.28] | -1.12 [-3.65, +1.16] |
| [P9 · Reference batches](results/matched/README.md) | Edits − RPO | -3.79 [-7.28, -0.60] | -2.84 [-6.26, +0.19] | -1.12 [-3.60, +0.91] |
| [P10 · Two negatives with RPO](results/contrast/README.md) | Joint − Mean | -0.57 [-1.30, 0.00] | 0.00 [-0.94, +0.94] | +0.22 [0.00, +0.71] |
| [P13 · Local edits with RPO](results/mutations/README.md) | Edited − Observed | +10.98 [+6.31, +15.90] | +11.36 [+6.48, +16.30] | +0.45 [-2.14, +2.95] |

The P5 row shows scores immediately after SFT. After both groups continued with RPO on the same pairs, the final counts were 108 versus 107. This second prespecified comparison gave +0.19 [-2.03, +2.43] percentage points. The point estimates match across stages, but their intervals differ.

Follow each row for the exact recipe, seed results and timeouts. P1–P4 informed selection. The later studies investigate mechanisms and did not change the selection. Starting checkpoints and datasets vary across studies. P8 also varied how reference batches were formed. P9 aligned those batches.

**A useful failure.** In P2, showing the error reduced copies on fixed repairs from 33 to zero. Successful repairs fell from 34 to 32. All 33 copies changed, yet none of those changes passed. Optimizing copy counts alone would miss this failure.

## New problems and models

**[P12 · Supervision coverage](results/coverage-replay/README.md).** We held out 240 problems in 179 source groups from the TACO training split. Two arms added the same 562 problems at random positions or at duplicate positions. The coverage strategy changed the first-pass rate by -1.53 [-2.75, -0.56] points against ordinary RPO and -1.25 [-2.80, +0.14] points against random placement. The requirement for both lower bounds to exceed zero was unmet. This custom holdout is distinct from the official TACO test.

On these 240 tasks the original 3B, released 3B and original 7B solved 52, 59 and 67 problems on the first attempt. Across 720 attempts per method, Coverage, Random and RPO had 75, 84 and 86 first passes. Compared with RPO, Coverage gained two passes and lost 13. All three preference seeds shared one SFT starting point.

**Did the tests catch every error?** All 464 distinct passing programs on the TACO holdout passed the original tests again with one worker. A further 2,563 tests on 219 tasks covered 428 of those programs. Of these, 61 failed. The other 36 had no extra tests. The failure fraction describes the covered passes only.

**[P13 · Similar but incorrect programs](results/mutations/README.md).** Expanding the preference pool also changed the style of positive and negative programs. We kept the new prompts and positives, substituting single-token edits only after training tests confirmed wrong answers. The table compares these edits to observed errors. Against the original RPO before expansion, first passes changed by -2.65 [-6.67, +1.30] points. The joint requirement for two positive first-pass intervals and no observed final or fixed losses was unmet.

## How does the released 3B compare with the originals?

These post hoc comparisons use one checkpoint per model. Each difference is **released 3B minus the reference**, in percentage points with a paired 95% interval. A positive first-answer timeout difference means more programs exceeded the time limit. Each problem set has its own resampling population.

| Set | Reference | First | Final | Fixed repairs | First timeouts |
| --- | --- | ---: | ---: | ---: | ---: |
| Codeforces 416 | 3B | +1.92 [-0.24, +4.17] | +2.16 [0.00, +4.45] | +0.54 [-0.53, +1.67] | +7.21 [+4.50, +10.07] |
| Codeforces 416 | 7B | -0.72 [-2.92, +1.40] | -0.24 [-2.49, +1.97] | -0.27 [-1.69, +1.10] | +5.77 [+3.20, +8.52] |
| Custom 240 | 3B | +2.92 [-1.63, +7.45] | +4.17 [-0.41, +8.82] | +0.68 [-1.45, +3.03] | +4.17 [+1.75, +6.85] |
| Custom 240 | 7B | -3.33 [-8.40, +1.69] | -2.92 [-8.30, +2.46] | -2.70 [-6.67, +0.70] | +5.00 [+1.94, +8.33] |

On 416 problems the released model solved eight more problems on the first try than the original 3B and had 30 additional first-answer timeouts. The first-pass interval includes zero. The released model also had more first passes than the original 3B on the custom holdout. It trailed the original 7B in first passes on both sets. Fixed repairs compare 367 and 148 identical errors, respectively. We drew 10,000 samples of 285 contests or 179 source groups with no multiple-comparison adjustment.

## Moving to 4B

**[Transfer to Qwen3.5-4B](results/modern/README.md).** First passes fell from 76 to 8 for the official model on 176 development tasks. We report the community Coder separately. [P14](results/retention/README.md) kept 3,360 examples and 105 updates. We lowered the learning rate tenfold, then dynamically weighted target tokens (DFT) and compared a distribution penalty at opening or evenly spaced first-answer positions. Each new recipe uses one training seed.

| Official 4B | First / 176 | Final / 176 | Fixed repairs / 149 |
| --- | ---: | ---: | ---: |
| Base | 76 | 86 | 50 |
| SFT | 8 | 37 | 23 |
| Gentle | 25 | 33 | 30 |
| DFT | 43 | 58 | 33 |
| DFT + Uniform KL | 77 | 86 | 38 |
| DFT + Prefix KL | 79 | 86 | 35 |

**What does a tie at 86 solves hide?** Prefix gained 15 first solves and lost 12 against the original 4B. Each solved 86 after its own retries. On the same 149 mistakes from the 3B base, Prefix repaired 35 and the original 4B repaired 50, a difference of -10.07 [-17.05, -3.25] percentage points.

Opening versus evenly spaced positions changed first passes by +1.14 [-3.98, +6.40] points. Against the original base, the requirement for positive first and fixed lower bounds and no reduction in final solves was unmet. We designed this study after observing the original regression.

Two diagnostics complement these comparisons. [P11 · Complete functions](results/functions/README.md) uses 164 HumanEval tasks with prior exposure to 163 prompts. [Paired specifications](results/specifications/results.md) requires a model to solve both versions of a problem whose rule changes. Neither diagnostic selects a model.

## Recompute the numbers

Run from the repository root with Python 3.9 or newer. The second command adds the follow-up studies. Both commands read anonymous public records and work offline without a GPU. Training and judging individual submissions require separately licensed inputs, model weights and an isolated judge.

```bash
python3 -BS recipes/codeforge-coder-3b/reproduce.py
python3 -BS recipes/codeforge-coder-3b/reproduce.py --supplemental
```
