# Does changing the preference loss help?

[中文](zh-CN.md) · [3B training recipe](../../README.md) · [How the losses work](../../../../docs/baseline-notes.md) · [Next experiment](../conditioning/README.md)

**RPO solved two more cases than DPO across 528 development attempts.** The difference of +0.38 percentage points came with a 95% paired interval of −1.95 to +2.61 points. RPO advances as the comparison baseline under our selection rule. The evidence is too weak to rank these objectives in general.

SimPO finished training sooner and recovered 40 of 447 fixed errors, six more than DPO. It also timed out on 13 more first attempts. We traced the 33 fixed errors where DPO repeated the broken program and failed. SimPO changed 25 of those programs, yet none passed. Its net advantage on fixed repairs came from other errors. This motivated a closer look at [what happens when the training prompt itself shows the mistake](../conditioning/README.md).

## What each run learned from

All nine runs started from the same Qwen2.5-Coder-3B-Instruct LoRA trained on 1,984 repairs with extra weight on edits. We held the 2,048 first-answer pairs from 501 CodeContests problems fixed, including the token order within each shuffle seed. Each run saw 778,323 prompt tokens, 240,387 chosen tokens and 242,741 rejected tokens. Rank 16 adapters on query and value projections took 128 AdamW steps of 16 pairs at a learning rate of 0.00004.

DPO used β = 0.1. RPO added 0.2 times the mean chosen-token negative log likelihood. SimPO used β = 2 and γ = 1 without a reference pass. We fixed the learning rate across objectives and ran no hyperparameter sweep. These are local comparisons of published losses under one training budget.

We preserved historical labels to match the earlier self-repair run. The original training test fingerprints were unavailable. On a recovered test catalog 26 of the 2,048 historical rejections passed. The later clean-data studies recheck both sides. The new seed-43 DPO weights have the same SHA-256 as the earlier self-repair DPO checkpoint. That repeated run counts once. The released Hugging Face model followed a separate SFT, GRPO and DPO training path.

| Arm | First | Final | First timeouts | Own repairs | Fixed repairs | Fixed copies | Train seconds¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DPO | 77 (14.58%) | 99 (18.75%) | 47 | 22/424 | 34 (7.61%) | 33 | 916 |
| RPO | 80 (15.15%) | 101 (19.13%) | 51 | 21/425 | 33 (7.38%) | 38 | 916 |
| SimPO | 79 (14.96%) | 99 (18.75%) | 60 | 20/420 | 40 (8.95%) | 8 | 660 |

Each of three training seeds (17, 29, 43) sees the same 176 development tasks, giving 528 first and final decisions per arm. A greedy first answer can receive one greedy retry after a public failure. Each call has 768 new tokens. Own repair denominators vary. In a separate evaluation each model receives the same 149 public failures of the base, giving 447 fixed retries per arm.

¹ Mean job time per preference run on a single A100 40 GB, rounded to seconds. Includes startup and saving. Host load can vary.

## How many more problems were solved?

| Candidate minus control | First | Final | Fixed repairs | First timeouts |
| --- | ---: | ---: | ---: | ---: |
| rpo-dpo | +0.57 [-1.30, +2.30] | +0.38 [-1.95, +2.61] | -0.22 [-1.51, +0.87] | +0.76 [-0.81, +2.46] |
| simpo-dpo | +0.38 [-2.76, +3.50] | +0.00 [-3.20, +3.11] | +1.34 [-1.41, +4.22] | +2.46 [-0.36, +5.39] |
| simpo-rpo | -0.19 [-3.51, +3.01] | -0.38 [-3.70, +2.95] | +1.57 [-1.45, +4.67] | +1.70 [-1.08, +4.62] |

Differences are percentage points. Each paired bootstrap draw resamples 144 contests with all methods and seeds together. The 95% percentile intervals use 10,000 draws with seed 17, conditional on these training runs and without multiple comparison correction.

## When did changing a failed copy work?

| First → second | Failed copies | Changed | Changed and passed | All gains | All losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| dpo → rpo | 33 | 1 | 0 | 2 | 3 |
| dpo → simpo | 33 | 25 | 0 | 13 | 7 |
| rpo → simpo | 38 | 30 | 0 | 15 | 8 |

Pairs share the training seed and original failure. The first three counts track cases where the first repairer returned the unchanged program and failed. Gains and losses cover all 447 attempts. Copy checks strip only surrounding whitespace.

## Single-worker recheck

P1 and P2 rechecked 805 distinct passing or timed-out programs. Of these, 3 had both pass and timeout observations on identical tests. The check used one worker instead of three, keeping the same three-second limit per test. Original scores determine selection.

We count programs with both observations in the passing group. Of 413 distinct programs that passed, 413 passed again. Among 392 programs with a timeout and no pass, 3 passed on replay. The rows below have 2 retries without a response matching the new feedback.

| Arm | Original final | Confirmed¹ | Replay final range | Replay first | Replay fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| DPO | 99 | 99 | 102 | 80 | 34 |
| RPO | 101 | 101 | 103–105 | 82 | 33 |
| SimPO | 99 | 99 | 103 | 84 | 40 |

¹ Confirmed means the same first or retry program passed both times. When a changed public observation would require an unobserved retry, the lower bound counts failure and the upper counts success. Fixed repairs retain their original inputs.

## Reproduce the tables

[Per seed](runs.csv) · [Training counts](training-counts.json) · [Recheck](stability.json) · [Protocol](../../protocols/preferences.md)

Run at the repository root. Add `--json` for valid draw counts by metric. The anonymous tables support arithmetic checks. Checking the underlying program and task joins requires the private records.

```bash
R=recipes/codeforge-coder-3b
python3 "$R/contexts.py" "$R/results/preferences/matrix.json" --arms dpo rpo simpo \
  --transitions "$R/results/preferences/repair-transitions.json"
```
