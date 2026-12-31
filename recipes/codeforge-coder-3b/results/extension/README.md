# When does a stronger repairer help?

[中文](zh-CN.md) · [Original base and published DPO](../README.md) · [Development results](../dev/README.md)

The published adapter and the new self-repair DPO adapter both passed **90 of 981 trajectories**. They solved different problems. On exactly the same 854 observable base-model failures, the new adapter fixed 23, while the published adapter fixed 12. A gain on frozen failures can coexist with flat end-to-end performance.

We reused 109 Codeforces problems from 85 contests. The historical base and published DPO scores were already known when we extended the comparison. We froze the extra checkpoints and decoding protocol before replay. This retrospective check cannot establish performance on unseen problems.

## One model for both steps

| Checkpoint | Greedy first /109 | All first /981 | First timeouts /981 | Fixed its own failures | Final /981 | Problems solved at least once /109 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-Coder-3B-Instruct | 6 | 45 | 36 | 0/854 | 45 | 13 |
| Published DPO | 9 | 79 | 109 | 11/822 | 90 | 21 |
| GRPO | 8 | 52 | 47 | 7/834 | 59 | 12 |
| Self-repair SFT → DPO | 8 | 76 | 97 | 14/820 | 90 | 20 |

Each task had one greedy first answer and eight samples at temperature 0.75. An observable public failure allowed one greedy repair, with no feedback from hidden tests. Every call had a 768-token limit. Final counts are over trajectories. Coverage counts distinct tasks with at least one success. The two DPO runs differed by −0.31 percentage points on all first attempts [−2.56, +1.80] and 0.00 points on final passes [−2.22, +2.18], new minus published. Both produced more first timeouts than the base.

## Freeze the solver before comparing repairers

| Solver | Public failures | Repairer | Repairs passed | Exact copies | Final /981 |
| --- | ---: | --- | ---: | ---: | ---: |
| Base | 854 | Base | 0 | 759 | 45 |
| Base | 854 | GRPO | 9 | 101 | 54 |
| Base | 854 | Published DPO | 12 | 7 | 57 |
| Base | 854 | Self-repair DPO | 23 | 8 | 68 |
| GRPO | 834 | GRPO | 7 | 162 | 59 |
| GRPO | 834 | Published DPO | 13 | 6 | 65 |

- **Same base failures.** Averaging the success fraction within each of the 107 tasks with observable failures gives 2.61% for published DPO and 4.91% for self-repair DPO. The change was +2.30 points [+0.36, +5.00]. This gives every task equal weight. The pooled rates 12/854 and 23/854 give each failure equal weight.
- **Same GRPO failures.** Replacing the repairer with published DPO raised the final count from 59 to 65. The +0.61 point interval [−0.31, +1.55] includes zero. The much larger [development difference](../dev/README.md) did not carry over clearly.
- **Stability.** An independent single-worker execution of the distinct programs that originally passed or timed out confirmed 328 of 329 passes. Of 606 timeouts, 574 timed out again, 28 ended in runtime errors, three gave wrong answers and one passed. Counting only repeated passes leaves 44 base and 90 final passes for each DPO model. See [repeat counts](stability.json).

## Recompute from the aggregate records

From the repository root, run the following commands with the package installed. The first label in each filename corresponds to the left column of the generated table. In `grpo-cross`, GRPO does the first step in both columns, while the right column gives retries to published DPO. In `fixed-published-self-dpo`, the base solves and the two DPO checkpoints retry the same inputs.

```bash
R=recipes/codeforge-coder-3b
for comparison in base-grpo base-self-dpo grpo-self-dpo published-self-dpo \
    fixed-published-self-dpo fixed-grpo-self-dpo grpo-cross grpo-published published-cross
do
    python "$R/summarize.py" "$R/results/extension/$comparison.json"
done
```

[All outcome counts](outcomes.json) include error categories. The intervals use 10,000 paired contest draws with seed 17. Each draw keeps tasks, repeated samples and policies together. These intervals exclude training variance and have no adjustment for multiple comparisons. See the [evaluation details](../README.md) for the historical catalog and judge.
