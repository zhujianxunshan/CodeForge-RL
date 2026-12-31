# When a model stops copying, what does it choose instead?

[中文](zh-CN.md) · [Prompt comparison](../conditioning/README.md) · [Run the diagnostic](../../../../docs/preference-experiments.md#inspect-the-first-token-where-the-answers-differ) · [Analysis plan](plan.md) · [Per-seed measurements](measures.json)

The [public-feedback variant](../conditioning/README.md) changed all 33 fixed development failures where DPO copied the wrong program, yet none of those changes passed. To understand this pattern we inspected the first token at which two candidate solutions diverged. We used **training data only**, after seeing the development results.

On 440 training pairs, the public-feedback variant put **49.63 percentage points less probability** on the original token than DPO under the repair prompt. The token from a passing reference gained 24.35 points. All other tokens combined gained 25.28 points. Some may start a different valid solution. This diagnostic cannot tell which completions would pass.

## What the model sees

Take a passing program and a program with a public wrong answer. Tokenize both using the training code. Provide the identical answer prefix up to their first disagreement. If the first tokens differ, provide no answer tokens. Inspect the next-token softmax over the full vocabulary under two prompts.

- **First** shows only the problem before the shared answer prefix.
- **Repair** also includes the whole failed program and its public feedback.

The three columns for each prompt show the mean probability of the passing reference token, the original failed program's token and everything else. Each task contributes one pair per checkpoint. The five preference variants average three seeds per task. Base and SFT each use one shared checkpoint. Values are rounded independently.

| Model | First · reference | Original | Other | Repair · reference | Original | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 33.69% | 32.89% | 33.42% | 3.65% | 92.34% | 4.02% |
| SFT | 36.53% | 35.51% | 27.96% | 12.67% | 76.10% | 11.22% |
| DPO | 39.24% | 36.02% | 24.74% | 13.43% | 76.34% | 10.24% |
| RPO | 38.86% | 35.84% | 25.31% | 13.21% | 76.69% | 10.09% |
| SimPO | 39.96% | 36.08% | 23.95% | 14.37% | 75.00% | 10.63% |
| mixed | 37.88% | 36.04% | 26.08% | 36.74% | 32.24% | 31.01% |
| public | 37.10% | 35.37% | 27.53% | 37.78% | 26.70% | 35.52% |

### Where did the top token switch?

Across 440 tasks and three seeds, DPO ranked the original token first on 1,060 of 1,320 repair prompts. For these 1,060 cases the public-feedback variant ranked the reference token first 413 times, another token first 309 times and the original token first 338 times. With the problem-only prompt the mean probability on the reference token slipped from 39.24% to 37.10%.

An additional [sensitivity check](strata.json) excluded the 59 matched rows with a top-logit tie in either repair policy. The drop in original-token probability was 49.68 points on the remaining 1,261 rows. We also split the pairs by whether their first answer tokens differed. The drop was 47.48 points on 247 tasks where they did, and 52.40 points on 193 tasks with a nonempty shared prefix. These extra checks were added after examining the counts.

## How representative are the pairs?

The main table is an **in-sample** diagnostic. Start with the 2,048 historical training pairs, remove 166 outside the eligible catalog, 11 with no new pass and 169 without a usable public wrong answer, in that order. Among the remaining 1,702 pairs take one per problem by the smallest digest of the task ID and both programs. Recheck the target and the original error against the recovered suite. Never give hidden feedback to the model.

For a small additional check, we used the first four completed base-model rollout shards from the training partition. From 1,186 problems, exclude 347 in the earlier SFT or DPO fit by ID or normalized text. Of the remaining 839, 812 lacked a verified pass and eight more lacked a public wrong answer in three attempts. Just **19 problems** provided both outcomes. No result in this highly selected group estimates benchmark accuracy.

| Model | First · reference | Original | Other | Repair · reference | Original | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 33.98% | 37.66% | 28.35% | 3.04% | 95.12% | 1.84% |
| SFT | 36.41% | 37.19% | 26.40% | 10.39% | 84.08% | 5.53% |
| DPO | 34.54% | 44.30% | 21.16% | 8.00% | 88.88% | 3.12% |
| RPO | 34.26% | 44.70% | 21.04% | 8.19% | 88.53% | 3.28% |
| SimPO | 33.81% | 45.55% | 20.64% | 8.16% | 88.91% | 2.93% |
| mixed | 34.31% | 39.67% | 26.03% | 33.04% | 31.54% | 35.42% |
| public | 35.29% | 35.80% | 28.91% | 37.03% | 23.53% | 39.45% |

The diagnostic used one request at a time with the `coder-3b` profile, BF16 on 40 GB A100 GPUs and FP32 softmax. We matched the local and GPU input token digests and re-aggregated the 15,606 distributions. A tied argmax chooses the smaller token ID. The [records](measures.json) include tie counts and every training seed. Reusing a problem across seeds does not give independent tasks. All checkpoints, including those with lower first-answer rates, remain in the comparison. No scores from this analysis affect model selection.
