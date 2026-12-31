# Can one checkpoint solve and another repair?

[中文报告](zh-CN.md) · [3B setup](../../README.md) · [Retry protocol](../../retries.md) · [Earlier 109-task replay](../README.md)

A solver has only the problem statement. A repairer can also see a failed program and its first public error. On this **development set**, GRPO solved 24 of 176 problems on the first attempt. It fixed one more itself. When the published DPO adapter handled the same 146 observable failures, it fixed 11. The resulting **35/176 belongs to a two-stage system**. The DPO adapter used for both roles passed 31/176.

## 1. Which checkpoint met the original rule?

Before scoring, we fixed a comparison of three archived checkpoints against Qwen2.5-Coder-3B-Instruct. We required more final passes, no loss of first passes and no increase in first-answer timeouts. **GRPO** alone met all three conditions. Its gain in final pass rate was +1.70 percentage points, with a paired 95% interval of [−1.79, +5.65]. This rule uses point estimates. It does not establish a reliable gain on new problems.

| Checkpoint | First passes / 176 | First timeouts | Own repairs | Final / 176 | Repairs on 149 fixed base failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 22 | 12 | 0/149 | 22 | 0 |
| Repair SFT | 19 | 13 | 3/150 | 22 | 4 |
| SFT → GRPO | 24 | 10 | 1/146 | 25 | 6 |
| SFT → GRPO → DPO, released | 25 | 25 | 6/136 | 31 | 10 |

The original SFT stage trained only on repairs. It fixed more identical base errors, yet passed three fewer problems from scratch. With first-answer DPO the original model finished nine problems ahead of the base, but it had 13 more first-answer timeouts. The estimated changes were +5.11 points [−0.56, +11.05] for final passes and +7.39 [+2.91, +12.12] for first timeouts.

## 2. Train again with CodeForge

We also tested a shorter training recipe without online GRPO. These checkpoints were outside the original decision rule.

| Run | First passes / 176 | First timeouts | Own repairs | Final / 176 | Repairs on 149 fixed base failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small pipeline check, `pilot` | 20 | 13 | 1/148 | 21 | 0 |
| Self-repair SFT, `self-sft` | 20 | 13 | 8/149 | 28 | 6 |
| Same SFT → first-answer DPO, `self-dpo` | 24 | 17 | 7/141 | 31 | 11 |

- **Pilot.** Eight updates on 256 model self-repairs and eight on 128 first-answer pairs, spanning 270 distinct training tasks. The purpose was to check the training path with real 3B weights.
- **SFT.** Of 2,048 archived self-repairs, 2,008 had a positive recorded check count. In archive order the first 1,984 formed 62 batches of 32 covering 507 problems. Changed tokens received 4× weight and the first divergent position a copy penalty of 0.02. Seed 17, peak learning rate 1e-4.
- **DPO.** We trained for 128 batches of 16 on the [original 2,048 pairs](../../data.md) from 501 problems. Both answers came from the same task. In 196 pairs the rejected answer failed only on hidden **training** cases. The prompt contained only the problem. The frozen reference was `self-sft`. Seed 43, learning rate 4e-5, β = 0.1.
- **Audit.** Together these stages used 563 different problems. We checked task IDs and whitespace-normalized statements against both evaluation cohorts. Some historical training rows lack test fingerprints. We cannot verify every original case set or exclude semantic duplicates. See the [prepared training config](../../../../examples/experiments/prepared.json) and the numeric losses for [pilot SFT](pilot-sft.json), [pilot DPO](pilot-dpo.json), [self-SFT](self-sft.json) and [self-DPO](self-dpo.json).

Adding DPO to self-repair SFT raised first passes by four and final passes by three. It also added four first timeouts. The interval for the change in first-pass rate was [−2.25, +6.86] points. The two DPO recipes tied on final passes. They differ in data, number of updates and use of GRPO, so their comparison cannot identify the effect of omitting GRPO alone.

## 3. Keep the first answer and change the repairer

The table gives **final passes out of 176**, with rows for the solver and columns for the repairer. We froze the program, feedback and eligibility within each row. Only a public failure triggered a retry. The number of extra passes equals the cell minus its row's first passes.

| Solver | First | Eligible | Base repairs | GRPO repairs | DPO repairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 22 | 149 | 22 | 28 | 32 |
| GRPO | 24 | 146 | 24 | 25 | **35** |
| DPO | 25 | 136 | 26 | 32 | 31 |

With GRPO solving, changing the repairer to DPO reduced exact repeats from 50 to 5 and retry timeouts from 8 to 7. It gained 10 final passes, or +5.68 points [ +2.42, +9.24 ] on all problems and +6.85 [ +3.08, +11.04 ] on the eligible failures. The cross comparison was planned after the first checkpoint results. It is exploratory. A time-sensitive application also needs to measure adapter-switching latency.

## 4. What should the repairer see?

The released DPO adapter retried its 136 visible errors with three prompts at two temperatures. All six runs used the same batch membership and seed schedule. Values are extra passes, with exact repeats in parentheses.

| Retry input | Greedy | Temperature 0.75 |
| --- | ---: | ---: |
| Problem, failed source and feedback | 6 (15) | 7 (4) |
| Problem and feedback | 7 (6) | 8 (2) |
| Problem alone | 2 (94) | 4 (2) |

All seven planned differences in retry success had intervals containing zero. Removing the failed program changed the instructions too. Greedy generation on the problem alone may change when batch composition changes between first answers and retries. See the [six-run procedure](../../retries.md).

## 5. Recheck timeouts in isolation

We [reran all 103 first-answer timeout observations](timeout-check.json) one at a time with the same image, tests and three-second limit. They represent 73 distinct programs after grouping identical source on the same task and tests. The original diagnostic kept each occurrence. Of those 103 reruns, 92 timed out again, eight passed, two raised runtime errors and one gave a wrong answer. Four new passes belonged to the released DPO, two to the original SFT, one to the pilot and one to self-DPO. The base and GRPO had no new passes. All tables retain the original scores.

### Do the passes repeat?

Across the 17 solver/repairer combinations and six retry policies, we ran [all 195 distinct passing programs](stability.json) again with one worker. The key combined the problem, test fingerprint and exact source. **192 passed again and three timed out.** A program shared by several runs contributes one recheck and can affect multiple rows.

Requiring both executions to pass reduces GRPO → DPO from 35 to 34 final passes and GRPO alone from 25 to 24. Both used the same first answer that timed out on recheck. Their ten-problem difference remains. The released DPO alone stays at 31 and self-DPO goes from 31 to 30. This diagnostic keeps the original retry opportunities. No model receives new feedback or another generation.

## Recalculate locally

From a checkout, use only the Python 3.9+ standard library. The [17 combinations](dev-matrix.json) and [retry counts](retry-counts.json) contain anonymous numeric blocks by contest. The comparison is the first named cell minus the second. The repair delta is reported only for a common solver.

```bash
R=recipes/codeforge-coder-3b
M="$R/results/dev/dev-matrix.json"
python3 "$R/matrix.py" --counts "$M"
python3 "$R/matrix.py" --counts "$M" --compare grpo/dpo grpo/grpo
python3 "$R/matrix.py" --counts "$M" --compare self-dpo/self-dpo self-sft/self-sft
python3 "$R/retry_study.py" --counts "$R/results/dev/retry-counts.json"
```

To export a matching single-trial comparison from your own scored files, keep their metadata alongside them. The baseline file includes the solver's own retry. The second file starts from exactly the same first verdicts and uses a different repairer. Each row needs a `cf/contest/problem` ID. The tool checks the pairing and budgets. Labels are supplied by the operator. Verify the model files and prediction logs before assigning them.

```bash
python "$R/matrix.py" --split dev --run solver/solver=runs/own.jsonl \
    --run solver/other=runs/fixed.jsonl --out runs/matrix.json
```

### Protocol and limits

- The earlier development pool contained 177 Codeforces problems. Before generation we excluded one whose expected output was 588,894 bytes, above the judge's 512 KiB maximum. The remaining 176 problems span 144 contests, 796 public cases and 9,267 hidden cases. These problems had previously informed model development.
- One greedy first attempt and at most one greedy retry per task in sections 1–3. Truncated answers and hidden-only failures received no retry. Each completion had a 768-token limit, with batches of at most 48 requests and 60,000 padded input tokens. First seed 71251, retry seed 95171. We used a 40 GB A100 per process with the [pinned environment](../../requirements.txt).
- A separate ARM64 Linux VM ran Python 3.12 Alpine containers with three workers, three seconds per case and token-based output checks. Eight tasks allowed ASCII case folding. The single-worker timeout diagnostic retains the original scores.
- Paired percentile intervals resample 144 contests together with all models and tasks, 10,000 draws with seed 17. They omit retraining variance and have no multiple-comparison adjustment. The standard CodeForge HTML report instead resamples whole tasks. Use these contest counts for the intervals on this page.
