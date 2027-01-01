# Does a larger preference gap mean the passing program became more likely?

[中文](zh-CN.md) · [Protocol](protocol.md) · [Score your own pairs](../../../../docs/evaluation.md) · [Adapter identities](fit-records.json)

**On problem-only prompts, DPO increased the gap by 0.06123 while the passing answers lost 0.04419.** The rejected answers lost even more. RPO reduced the decline on the passing side by 0.00969. All four methods gave the passing answers a lower average score than the SFT parent.

We used `score-pairs` to score the same passing and failing programs under two prompts. The first asks for a solution. The second asks for a repair and includes the failing program and its public error. Here the rejected response copies the supplied program. The 1,696 pairs from 440 training tasks were selected for verified public failures. The 12 child checkpoints share one parent, with three training seeds per method. The answers were available in training.

| Prompt | Method | Chosen Δ | Rejected Δ | Gap Δ | Gap up, chosen down |
| --- | ---: | ---: | ---: | ---: | ---: |
| Problem | dpo | -0.04419 | -0.10542 | +0.06123 | 61.86% |
| Problem | rpo | -0.03451 | -0.09031 | +0.05580 | 58.98% |
| Problem | simpo | -0.15333 | -0.28517 | +0.13185 | 70.45% |
| Problem | public | -0.06260 | -0.07802 | +0.01542 | 59.20% |
| Repair | dpo | -0.08389 | -0.09900 | +0.01510 | 47.82% |
| Repair | rpo | -0.07145 | -0.08612 | +0.01467 | 47.33% |
| Repair | simpo | -0.23244 | -0.24840 | +0.01596 | 46.75% |
| Repair | public | -0.07984 | -1.13950 | +1.05966 | 75.61% |

Scores are mean natural log probabilities per response token relative to the parent. The gap is chosen minus rejected. The last column counts both strict inequalities over all pairs, ties included in the denominator. We average within problem, across training seeds, then across problems. Tiny changes can flip signs. `public` is DPO trained with public failure feedback.

**Repair prompts expose a second effect.** With public-feedback DPO, the score of the exact copy dropped by 1.13950. Most of the gap increase came from that decline. On the [fixed development errors](../conditioning/README.md), public-feedback DPO repaired 32/447 against 34/447 for DPO. Changing the code and getting it right are separate outcomes.

## Paired score differences

| Against DPO | Difference | 95% interval |
| --- | ---: | ---: |
| RPO chosen on problem | +0.00969 | [+0.00903, +0.01037] |
| Public rejected on repair | -1.04050 | [-1.06186, -1.01935] |
| Public rejected, repair minus problem | -1.06790 | [-1.08942, -1.04627] |
| Public chosen, repair minus problem | +0.02247 | [+0.01465, +0.03038] |
| RPO chosen on other 31 | +0.00624 | [+0.00428, +0.00836] |

For the interactions we subtract the problem-only difference from the repair difference. Prompt length, instruction and supplied evidence change together. The 95% percentile intervals use 10,000 paired task resamples with all seeds kept together, without a multiple-testing adjustment. The additional 31 training tasks were outside P1 but selected because the base model gave both right and wrong answers. Their results are descriptive. None of these scores measures success on newly generated programs.

| Prompt | Method | Chosen Δ | Rejected Δ | Gap Δ | Gap up, chosen down |
| --- | ---: | ---: | ---: | ---: | ---: |
| Other 31 | dpo | -0.02501 | -0.03256 | +0.00755 | 32.26% |
| Other 31 | rpo | -0.01876 | -0.02611 | +0.00735 | 25.81% |
| Other 31 | simpo | -0.10213 | -0.11046 | +0.00833 | 54.84% |
| Other 31 | public | -0.05702 | -0.05174 | -0.00527 | 37.63% |

## Recompute and inspect each training seed

```bash
python -BS recipes/codeforge-coder-3b/likelihood_summary.py --json
```

The [script](../../likelihood_summary.py) checks the common parent and recomputes all figures from the [anonymous task means](task-means.json).

<details>
<summary>All 36 seed and prompt combinations</summary>

| Prompt | Method | Chosen Δ | Rejected Δ | Gap Δ | Gap up, chosen down |
| --- | ---: | ---: | ---: | ---: | ---: |
| Problem | dpo17 | -0.04282 | -0.10360 | +0.06077 | 61.17% |
| Problem | dpo29 | -0.04332 | -0.10565 | +0.06233 | 61.68% |
| Problem | dpo43 | -0.04643 | -0.10701 | +0.06058 | 62.73% |
| Problem | rpo17 | -0.03402 | -0.08995 | +0.05593 | 58.23% |
| Problem | rpo29 | -0.03378 | -0.09036 | +0.05658 | 58.23% |
| Problem | rpo43 | -0.03572 | -0.09062 | +0.05490 | 60.48% |
| Problem | simpo17 | -0.14841 | -0.28041 | +0.13200 | 70.99% |
| Problem | simpo29 | -0.15653 | -0.29155 | +0.13502 | 70.85% |
| Problem | simpo43 | -0.15504 | -0.28356 | +0.12852 | 69.52% |
| Problem | public17 | -0.07148 | -0.08745 | +0.01598 | 59.49% |
| Problem | public29 | -0.05446 | -0.06947 | +0.01501 | 59.12% |
| Problem | public43 | -0.06187 | -0.07714 | +0.01527 | 59.00% |
| Repair | dpo17 | -0.08429 | -0.09502 | +0.01073 | 45.90% |
| Repair | dpo29 | -0.08464 | -0.09913 | +0.01449 | 47.83% |
| Repair | dpo43 | -0.08275 | -0.10283 | +0.02008 | 49.73% |
| Repair | rpo17 | -0.07226 | -0.08335 | +0.01108 | 45.81% |
| Repair | rpo29 | -0.07266 | -0.08553 | +0.01287 | 46.41% |
| Repair | rpo43 | -0.06941 | -0.08948 | +0.02007 | 49.77% |
| Repair | simpo17 | -0.23210 | -0.23709 | +0.00499 | 44.51% |
| Repair | simpo29 | -0.23897 | -0.25642 | +0.01746 | 47.19% |
| Repair | simpo43 | -0.22626 | -0.25168 | +0.02542 | 48.55% |
| Repair | public17 | -0.08863 | -1.14859 | +1.05996 | 78.74% |
| Repair | public29 | -0.07227 | -1.13117 | +1.05890 | 72.45% |
| Repair | public43 | -0.07861 | -1.13874 | +1.06012 | 75.65% |
| Other 31 | dpo17 | -0.02324 | -0.03091 | +0.00767 | 32.26% |
| Other 31 | dpo29 | -0.02419 | -0.03335 | +0.00916 | 32.26% |
| Other 31 | dpo43 | -0.02759 | -0.03341 | +0.00582 | 32.26% |
| Other 31 | rpo17 | -0.01764 | -0.02523 | +0.00759 | 29.03% |
| Other 31 | rpo29 | -0.01779 | -0.02627 | +0.00849 | 22.58% |
| Other 31 | rpo43 | -0.02086 | -0.02683 | +0.00596 | 25.81% |
| Other 31 | simpo17 | -0.09596 | -0.10616 | +0.01021 | 58.06% |
| Other 31 | simpo29 | -0.10408 | -0.11445 | +0.01037 | 51.61% |
| Other 31 | simpo43 | -0.10635 | -0.11078 | +0.00443 | 54.84% |
| Other 31 | public17 | -0.06353 | -0.05518 | -0.00836 | 38.71% |
| Other 31 | public29 | -0.05207 | -0.04884 | -0.00322 | 35.48% |
| Other 31 | public43 | -0.05545 | -0.05121 | -0.00423 | 38.71% |

</details>
