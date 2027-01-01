# First answers on APPS and TACO subsets

[中文](results.zh-CN.md) · [Rebuild the selection](README.md) · [Primary results](../external/results.md) · [Anonymous group counts](counts.json)

These two subsets come from earlier exploratory collections. They support descriptive checks only. Each problem gets one greedy answer of up to 768 new tokens, with all tests hidden. The two-stage control uses the same GRPO first answers and is counted once.

## APPS · 22 problems in 20 groups

| Model | Passes | First rate | 95% interval (%) | Timeouts | Confirmed | Rerun passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3B | 0/22 | 0.00% | [0.00, 0.00] | 0 | 0 | 0 |
| GRPO | 1/22 | 4.55% | [0.00, 15.00] | 0 | 1 | 1 |
| DPO | 1/22 | 4.55% | [0.00, 14.29] | 3 | 1 | 1 |
| P1 RPO | 0/66 | 0.00% | [0.00, 0.00] | 6 | 0 | 0 |
| P2 DPO | 0/66 | 0.00% | [0.00, 0.00] | 8 | 0 | 0 |
| P3 solver | 0/66 | 0.00% | [0.00, 0.00] | 4 | 0 | 0 |
| P4 replay | 0/66 | 0.00% | [0.00, 0.00] | 6 | 0 | 0 |

## TACO · 43 problems in 43 groups

| Model | Passes | First rate | 95% interval (%) | Timeouts | Confirmed | Rerun passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3B | 1/43 | 2.33% | [0.00, 6.98] | 1 | 1 | 1 |
| GRPO | 1/43 | 2.33% | [0.00, 6.98] | 2 | 1 | 1 |
| DPO | 0/43 | 0.00% | [0.00, 0.00] | 3 | 0 | 0 |
| P1 RPO | 2/129 | 1.55% | [0.00, 4.65] | 15 | 2 | 2 |
| P2 DPO | 2/129 | 1.55% | [0.00, 4.65] | 18 | 2 | 2 |
| P3 solver | 0/129 | 0.00% | [0.00, 0.00] | 8 | 0 | 0 |
| P4 replay | 1/129 | 0.78% | [0.00, 2.33] | 12 | 1 | 1 |

The first three systems each run once. The counts for P1–P4 add all three seeds. We bootstrap entire groups with replacement, keeping all problems, models and seeds together. The intervals are the 2.5th and 97.5th percentiles of 10,000 draws with seed 17, without multiple-testing correction.

## By checkpoint

| Model | APPS passes | Timeouts | Rerun passes | TACO passes | Timeouts | Rerun passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 0 | 0 | 0 | 1 | 1 | 1 |
| dpo17 | 0 | 3 | 0 | 1 | 5 | 1 |
| dpo29 | 0 | 2 | 0 | 1 | 6 | 1 |
| dpo43 | 0 | 3 | 0 | 0 | 7 | 0 |
| grpo | 1 | 0 | 1 | 1 | 2 | 1 |
| p3solver17 | 0 | 1 | 0 | 0 | 2 | 0 |
| p3solver29 | 0 | 1 | 0 | 0 | 3 | 0 |
| p3solver43 | 0 | 2 | 0 | 0 | 3 | 0 |
| p4replay17 | 0 | 1 | 0 | 1 | 5 | 1 |
| p4replay29 | 0 | 2 | 0 | 0 | 5 | 0 |
| p4replay43 | 0 | 3 | 0 | 0 | 2 | 0 |
| released | 1 | 3 | 1 | 0 | 3 | 0 |
| rpo17 | 0 | 2 | 0 | 1 | 3 | 1 |
| rpo29 | 0 | 1 | 0 | 1 | 7 | 1 |
| rpo43 | 0 | 3 | 0 | 0 | 5 | 0 |

We reran 64 distinct passing or timed-out programs, matching exact code, problem and test fingerprints. Of these, 0 had both pass and timeout observations originally. We used one worker after the original three, with the same three-second per-case timeout. Confirmed programs passed twice. Original outcomes and model choices remain unchanged. See [rechecks](stability.json) and [source breakdown](by-source.json).

See the [primary report](../external/results.md) for the reproduction command.
