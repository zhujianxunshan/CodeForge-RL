# Do repair gains carry over to a different solver?

[中文](zh-CN.md) · [Recorded plan](protocol.md) · [How to run](../../../../docs/evaluation.md#does-a-better-repairer-help-a-different-solver)

**SimPO repaired 7 more cases than P3 solver on 447 frozen base failures.** On the 413 public failures actually made by P3 solver, SimPO repaired 16 cases and P3 solver repaired 21. The only change inside each comparison was the retry adapter. First programs, public messages and eligibility stayed fixed.

We designed this check after seeing the P1–P4 development rankings and locking the independent selection. From 11 preference recipes we took the best repairer on frozen errors, P1 SimPO, and the best among those with no exact copies, P4 copy. Screening and evaluation use the same development tasks, so the apparent frozen-pool advantage can be optimistic. This diagnostic cannot change the primary selection.

## Holding the first answers fixed

We paired training seeds 17, 29 and 43. Each seed used 149 frozen public failures from the base. P3 solver made 139, 136 and 138 observable errors respectively. Failures confined to hidden tests get no retry. A copy matches the original after stripping surrounding whitespace.

| Repairer | Base errors fixed | Solver errors fixed | Final passes | Copies¹ | Retry timeouts¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| P3 solver | 33/447 (7.38%) | 21/413 (5.08%) | 114/528 (21.59%) | 52 / 91 | 32 / 31 |
| P1 SimPO | 40/447 (8.95%) | 16/413 (3.87%) | 109/528 (20.64%) | 8 / 12 | 34 / 44 |
| P4 copy | 36/447 (8.05%) | 16/413 (3.87%) | 109/528 (20.64%) | 0 / 0 | 50 / 37 |

¹ Each cell lists base then solver errors. Final passes combine the same 93 successful first attempts with recoveries on solver errors.

## How much does the gain change between pools?

All changes use P3 solver self-repair as reference. The gap subtracts the fixed-pool improvement from the improvement on solver errors. Each paired draw retains both pools, computes their changes as separate ratios, then takes the difference.

| Repairer | Final | Fixed repairs | Solver repairs | Gain gap |
| --- | ---: | ---: | ---: | ---: |
| P1 SimPO | -0.95 [-2.92, +0.96] | +1.57 [-2.04, +5.33] | -1.21 [-3.71, +1.24] | -2.78 [-7.07, +1.49] |
| P4 copy | -0.95 [-3.45, +1.41] | +0.67 [-3.83, +5.13] | -1.21 [-4.41, +1.84] | -1.88 [-6.19, +2.53] |

Each task gets one greedy first answer per seed, then at most one retry on a public failure. Each call allows 768 new tokens. Changes are in percentage points with 95% percentile intervals. We drew 144 contests with replacement 10,000 times using seed 17. Each draw keeps all tasks, conditions and training seeds in each contest together and recomputes ratios of totals. Intervals omit training-seed uncertainty and have no multiple-comparison adjustment.

Both gap intervals include zero. This comparison leaves the size and sign of the change in repair gain uncertain.

The two error pools can differ in code, feedback and difficulty. Even a clear gap would not isolate one type of bug as the cause.

## Passes gained and lost by seed

| Repairer | Seed | Solver errors | Self passes | Switched passes | Gained | Lost | Fixed gained | Fixed lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 SimPO | 17 | 139 | 7 | 5 | 1 | 3 | 5 | 3 |
| P1 SimPO | 29 | 136 | 6 | 6 | 3 | 3 | 7 | 4 |
| P1 SimPO | 43 | 138 | 8 | 5 | 3 | 6 | 6 | 4 |
| P1 SimPO | All | 413 | 21 | 16 | 7 | 12 | 18 | 11 |
| P4 copy | 17 | 139 | 7 | 4 | 4 | 7 | 6 | 7 |
| P4 copy | 29 | 136 | 6 | 6 | 4 | 4 | 7 | 6 |
| P4 copy | 43 | 138 | 8 | 6 | 3 | 5 | 9 | 6 |
| P4 copy | All | 413 | 21 | 16 | 11 | 16 | 22 | 19 |

## Recheck sensitivity

One worker rechecked 371 distinct programs. Of those originally passing, 186/186 passed again. In the timeout group, 0/185 passed. 0 programs had both outcomes in the original runs and count only in the pass group.

| Repairer | Final | Confirmed | Replay | Unobserved | Fixed | Fixed replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P3 solver | 114 | 114 | 114 | 0 | 33 | 33 |
| P1 SimPO | 109 | 109 | 109 | 0 | 40 | 40 |
| P4 copy | 109 | 109 | 109 | 0 | 36 | 36 |

The recheck runs only passing or timed-out programs, still with three seconds per case. Confirmed passes require the same program to pass twice. When a rerun changes public feedback, no response to that new message was observed. Ranges count all such repairs first as failures, then as successes. Fixed replay uses the original requests. All headline results retain the original judgments.

## Verify the paired comparisons

Run from the repository root. The script reconstructs the choices from all four development studies. Contest totals record each policy’s counts. Joint counts record shared passes, copies and timeouts per contest and seed. Together they reconstruct the paired changes and intervals.

```bash
python3 -BS recipes/codeforge-coder-3b/verify_roles.py
```

[Contest totals](matrix.json) · [Joint counts](overlap.json) · [Per-seed counts](runs.csv) · [SimPO changes](simpo.json) · [P4 copy changes](p4copy.json) · [Rechecks](stability.json)
