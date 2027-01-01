# Does the source of a correct program change independent solving?

[中文](zh-CN.md) · [Protocol](protocol.md) · [Data audit](data-audit.json) · [Training instructions](../../../../docs/solution-sources.md)

**We changed 682 answers while holding their prompts fixed.** First passes after SFT went from 59 → 65 out of 528 attempts, a change of +1.14 [-0.79, +3.17] percentage points. After the same RPO stage, final passes with one retry went from 107 → 108 out of 528, a change of +0.19 [-2.03, +2.43] points. Each arm covers 176 development tasks and three training seeds.

Both prespecified intervals include zero. These data leave the direction of the effect uncertain.

This supplemental experiment reuses development tasks and was motivated by earlier development scores. It plays no part in choosing the models for independent evaluation.

## What changed in training?

The base and an earlier adapter generated 7,112 first answers on 1,778 training tasks. Of 1,107 passes, 1,073 distinct parsed programs remained. Filtering overlaps left 1,030 candidates. Requiring the same task, distinct syntax trees and a lexical token ratio of at most 1.4 yielded 682 matched targets across 339 tasks. Different trees can still implement the same algorithm.

| Arm | Repair prompts | Problem only | Problem-only target |
| --- | ---: | ---: | ---: |
| Repair | 1824 | 0 | — |
| Relabel | 1142 | 682 | Original correction |
| Fresh | 1142 | 682 | Independent first answer |

Relabel and Fresh have identical prompt token sequences. Target totals differ by 14 tokens, with a mean absolute difference of 26.96 tokens per matched row. Length can still change microbatch composition. Against the repair-only control, changing the prompt also turns off edit weighting and the copy penalty on those rows.

Each arm used Qwen2.5-Coder-3B-Instruct, rank-16 LoRA and seeds 17, 29 and 43. Each seed got an independent 57-step SFT fit followed by 115 RPO steps from that parent on the same 1,840 pairs. The 18 successful fits took 1,548 steps and 6,082 A100 device-seconds including loading and saving, excluding generation and judging.

Each task gets one greedy first answer per seed, then at most one retry on a public failure. Each call allows 768 new tokens. Changes are in percentage points with 95% percentile intervals. We drew 144 contests with replacement 10,000 times using seed 17. Each draw keeps all tasks, conditions and training seeds in each contest together and recomputes ratios of totals. Intervals omit training-seed uncertainty and have no multiple-comparison adjustment.

## First answers after SFT

| Arm | First | Final | First timeouts | Own repairs | Fixed repairs | Fixed copies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repair | 59/528 (11.17%) | 71/528 (13.45%) | 34 | 12/450 | 12/447 (2.68%) | 224 |
| Relabel | 59/528 (11.17%) | 72/528 (13.64%) | 30 | 13/451 | 13/447 (2.91%) | 230 |
| Fresh | 65/528 (12.31%) | 73/528 (13.83%) | 30 | 8/439 | 14/447 (3.13%) | 226 |

Each seed saw the same 149 public base failures in the fixed pool. Own-error denominators vary by model. A fixed copy matches the failed program after stripping surrounding whitespace.

| Change in points | First | Final | Fixed repairs | First timeouts |
| --- | ---: | ---: | ---: | ---: |
| Fresh − Relabel | +1.14 [-0.79, +3.17] | +0.19 [-1.90, +2.21] | +0.22 [-0.88, +1.45] | +0.00 [-0.96, +0.79] |
| Fresh − Repair | +1.14 [-0.75, +3.28] | +0.38 [-1.83, +2.56] | +0.45 [-0.68, +1.80] | -0.76 [-1.72, +0.00] |
| Relabel − Repair | +0.00 [-1.82, +1.84] | +0.19 [-2.25, +2.61] | +0.22 [-0.88, +1.48] | -0.76 [-1.71, +0.00] |

These transitions compare Fresh with Relabel on the same task and seed. Gains count new passes and losses count previous passes that disappeared.

| Seed | Relabel | Fresh | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| 17 | 18 | 22 | 5 | 1 |
| 29 | 21 | 22 | 3 | 2 |
| 43 | 20 | 21 | 3 | 2 |
| All | 59 | 65 | 11 | 5 |

One worker rechecked 152 distinct programs. Of those originally passing, 110/110 passed again. In the timeout group, 0/42 passed. 1 programs had both outcomes in the original runs and count only in the pass group.

| Training | Final | Confirmed | Replay | Unobserved | Fixed | Fixed replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repair | 71 | 71 | 72 | 0 | 12 | 12 |
| Relabel | 72 | 72 | 73 | 0 | 13 | 13 |
| Fresh | 73 | 73 | 74 | 0 | 14 | 14 |

[Counts per seed](sft/runs.csv) · [Contest totals](sft/matrix.json) · [Paired changes](sft/paired-seeds.json) · [Rechecks](sft/stability.json) · [Fit records](sft/training-counts.json) · [Loss histories](sft/history.json)

## Final passes after RPO

| Arm | First | Final | First timeouts | Own repairs | Fixed repairs | Fixed copies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repair | 86/528 (16.29%) | 107/528 (20.27%) | 45 | 21/418 | 35/447 (7.83%) | 54 |
| Relabel | 85/528 (16.10%) | 107/528 (20.27%) | 45 | 22/417 | 33/447 (7.38%) | 54 |
| Fresh | 83/528 (15.72%) | 108/528 (20.45%) | 44 | 25/416 | 33/447 (7.38%) | 51 |

Each seed saw the same 149 public base failures in the fixed pool. Own-error denominators vary by model. A fixed copy matches the failed program after stripping surrounding whitespace.

| Change in points | First | Final | Fixed repairs | First timeouts |
| --- | ---: | ---: | ---: | ---: |
| Fresh − Relabel | -0.38 [-2.65, +1.81] | +0.19 [-2.03, +2.43] | +0.00 [-0.89, +0.91] | -0.19 [-1.00, +0.58] |
| Fresh − Repair | -0.57 [-2.56, +1.22] | +0.19 [-1.90, +2.26] | -0.45 [-1.78, +0.69] | -0.19 [-1.19, +0.76] |
| Relabel − Repair | -0.19 [-1.94, +1.52] | +0.00 [-1.98, +1.98] | -0.45 [-1.13, +0.00] | +0.00 [-0.94, +0.94] |

These transitions compare Fresh with Relabel on the same task and seed. Gains count new passes and losses count previous passes that disappeared.

| Seed | Relabel | Fresh | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| 17 | 38 | 38 | 6 | 6 |
| 29 | 36 | 35 | 6 | 7 |
| 43 | 33 | 35 | 4 | 2 |
| All | 107 | 108 | 16 | 15 |

One worker rechecked 331 distinct programs. Of those originally passing, 188/188 passed again. In the timeout group, 1/143 passed. 0 programs had both outcomes in the original runs and count only in the pass group.

| Training | Final | Confirmed | Replay | Unobserved | Fixed | Fixed replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repair | 107 | 107 | 108 | 0 | 35 | 35 |
| Relabel | 107 | 107 | 107 | 0 | 33 | 33 |
| Fresh | 108 | 108 | 108 | 0 | 33 | 33 |

[Counts per seed](rpo/runs.csv) · [Contest totals](rpo/matrix.json) · [Paired changes](rpo/paired-seeds.json) · [Rechecks](rpo/stability.json) · [Fit records](rpo/training-counts.json) · [Loss histories](rpo/history.json)

The recheck runs only passing or timed-out programs, still with three seconds per case. Confirmed passes require the same program to pass twice. When a rerun changes public feedback, no response to that new message was observed. Ranges count all such repairs first as failures, then as successes. Fixed replay uses the original requests. All headline results retain the original judgments.

## Recompute from the published records

Run from the repository root. The first command verifies recorded fit digests, parent links and update histories. The second recomputes comparisons and intervals. Source tasks, programs and tests are private.

```bash
D=recipes/codeforge-coder-3b
python3 -BS "$D/verify_targets.py"
python3 -BS "$D/reproduce.py" --dev-only --supplemental
```
