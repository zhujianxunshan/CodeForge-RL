# Does keeping a passing program likely improve first answers?

[中文](zh-CN.md) · [Protocol](protocol.md) · [Objectives](../../../../docs/baseline-notes.md) · [Per seed](runs.csv)

**DPO passed 90 first answers and DPO-Positive (DPOP) passed 67 across 528 development attempts each.** First-pass accuracy fell, with a paired change of -4.36 [-8.33, -0.38] percentage points.

DPOP penalizes decreases in the log probability of the chosen program relative to the initial model. The share of supplied training positives with lower likelihood changed by -66.97 [-69.52, -64.36] percentage points relative to DPO. The development test requires the model to generate a solution from the problem statement.

## Matched training runs

We used the same Qwen2.5-Coder-3B-Instruct repair SFT parent and the same 1,840 rechecked first-answer pairs from 458 training problems. Each objective received 115 steps of 16 pairs at learning rate 0.00004 and β = 0.1. The three shuffles used seeds 17, 29 and 43. RPO adds mean chosen NLL with coefficient 0.2. DPOP sets λ = 5 in [equation 3](https://arxiv.org/abs/2402.13228v2). We enabled deterministic operations in each fit. Small numerical differences from precision or batching can affect whether the penalty activates.

## Generating new programs

| Objective | First | First timeout | Own repairs | Final | Fixed repairs | Copies | Fixed timeout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DPO | 90 | 44 | 13/415 | 103 | 31 | 47 | 30 |
| RPO | 93 | 46 | 14/410 | 107 | 32 | 52 | 32 |
| DPOP | 67 | 39 | 12/440 | 79 | 17 | 241 | 29 |

Each fit sees the same 176 development problems. First and final counts use 528 attempts per objective. Models make different numbers of public errors. In a separate test each model receives the same 149 public base failures, giving 447 fixed repairs per objective.

| Difference (pp) | First | Final | Fixed repairs | First timeout |
| --- | ---: | ---: | ---: | ---: |
| RPO − DPO | +0.57 [-1.00, +2.16] | +0.76 [-1.11, +2.84] | +0.22 [-1.06, +1.33] | +0.38 [-0.78, +1.52] |
| DPOP − DPO | -4.36 [-8.33, -0.38] | -4.55 [-8.62, -0.57] | -3.13 [-7.43, +0.46] | -0.95 [-3.95, +2.14] |
| DPOP − RPO | -4.92 [-9.22, -0.60] | -5.30 [-9.94, -0.77] | -3.36 [-7.62, +0.22] | -1.33 [-4.51, +1.81] |

With task and training seed held fixed, DPOP gained 12 first passes and lost 35 relative to DPO.

Each task gets one greedy first answer per seed, then at most one retry on a public failure. Each call allows 768 new tokens. Changes are in percentage points with 95% percentile intervals. We drew 144 contests with replacement 10,000 times using seed 17. Each draw keeps all tasks, conditions and training seeds in each contest together and recomputes ratios of totals. Intervals omit training-seed uncertainty and have no multiple-comparison adjustment.

## Scoring supplied answers

| Objective | Chosen down | Down with larger gap | Chosen change | Rejected change |
| --- | ---: | ---: | ---: | ---: |
| DPO | 78.25% | 55.85% | -0.0279 | -0.0716 |
| RPO | 73.01% | 51.06% | -0.0207 | -0.0611 |
| DPOP | 11.27% | 5.27% | +0.0044 | -0.0008 |

Both signs compare full-answer log probability sums with the SFT parent. The last two columns give mean changes in nats per answer token. Average within task, across seeds and then equally across the 458 training problems.

| Contrast | Share down (pp) | Down with larger gap (pp) |
| --- | ---: | ---: |
| RPO − DPO | -5.24 [-6.43, -4.04] | -4.79 [-6.13, -3.47] |
| DPOP − DPO | -66.97 [-69.52, -64.36] | -50.58 [-53.27, -47.92] |
| DPOP − RPO | -61.74 [-64.30, -59.16] | -45.79 [-48.54, -43.08] |

Training intervals use 10,000 paired resamples of problems. A decline in likelihood does not imply execution failure. This development diagnostic had no role in selecting the independent evaluation.

## Execution stability and audit

One worker rechecked 300 distinct programs. Of those originally passing, 193/193 passed again. In the timeout group, 0/107 passed. 0 programs had both outcomes in the original runs and count only in the pass group.

| Training | Final | Confirmed | Replay | Unobserved | Fixed | Fixed replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DPO | 103 | 103 | 103 | 0 | 31 | 31 |
| RPO | 107 | 107 | 107 | 0 | 32 | 32 |
| DPOP | 79 | 79 | 79 | 0 | 17 | 17 |

The recheck runs only passing or timed-out programs, still with three seconds per case. Confirmed passes require the same program to pass twice. When a rerun changes public feedback, no response to that new message was observed. Ranges count all such repairs first as failures, then as successes. Fixed replay uses the original requests. All headline results retain the original judgments.

[Protocol](protocol.md) · [Inputs](inputs.json) · [Training](training-counts.json) · [Updates](history.json) · [Training scores](pair-counts.json) · [Contests](matrix.json) · [Paired gains](paired-seeds.json) · [Recheck](stability.json)

```bash
D=recipes/codeforge-coder-3b
python3 -BS "$D/verify_positive.py"
python3 -BS "$D/reproduce.py" --dev-only --supplemental
```
