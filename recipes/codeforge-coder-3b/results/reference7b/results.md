# A larger model as a reference on the same problems

[中文](results.zh-CN.md) · [Frozen comparison](protocol.md) · [Original 3B results](../external/results.md)

**The released 3B solved 23 of 416 problems, compared with 14 for the bare 3B and 24 for the bare 7B.** The released adapter closed nine of the ten problems in the count gap. Only 11 of its passes were shared with 7B. It solved 12 problems missed by 7B, and missed 13 that 7B solved. The paired difference of −0.24 percentage points has a 95% interval of [−2.49, +1.97]. The data do not support a claim of superiority or equivalence.

One difference is clearer. The released 3B timed out on 38 first submissions, compared with 14 for 7B (+5.77 percentage points, interval [+3.20, +8.52]). It almost stopped copying faulty code on fixed requests, yet fixed just 3 of 367, compared with 4 for 7B. A changed answer can still fail. The 7B model copied 332 of its own 367 visible failures and fixed none. The fixed and own failure sets happen to have the same size for 7B here. The inputs differ.

The two unadapted models are Qwen2.5-Coder-Instruct. Released 3B uses the [public adapter](https://huggingface.co/shiyunliu/CodeForge-Coder-3B). Solver is the three-seed first-answer arm selected in the original development study. This secondary comparison was planned after seeing those 3B counts. The two original checkpoints differ in more than parameter count. No new selection used this comparison.

Each problem gets one greedy submission and at most one public-feedback retry. Both calls have a 768-token cap. Fixed repairs use the same failed bare 3B submissions and feedback for every model. A copy means identical code after stripping outer whitespace. Final passes include successful retries on a model’s own failures.

## External · 416 problems, 285 contests

| Model | First | Final | First timeouts | Own repairs | Fixed / 367 | Fixed copies | Output tokens | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bare 3B | 13 | 14 | 8 | 1/367 | 1 | 347 | 209,727 | 833 |
| Released 3B | 21 | 23 | 38 | 2/366 | 3 | 7 | 239,920 | 922 |
| 7B | 24 | 24 | 14 | 0/367 | 4 | 234 | 195,029 | 1,204 |
| Solver 17 | 15 | 17 | 23 | 2/369 | 5 | 33 | 227,009 | 994 |
| Solver 29 | 16 | 21 | 21 | 5/371 | 6 | 35 | 229,810 | 990 |
| Solver 43 | 17 | 21 | 25 | 4/372 | 4 | 34 | 222,564 | 983 |

| 3B minus 7B, pp | First | Final | Fixed repairs | First timeouts |
| --- | ---: | ---: | ---: | ---: |
| Bare 3B | -2.64 [-4.60, -0.75] | -2.40 [-4.43, -0.48] | -0.82 [-1.87, +0.00] | -1.44 [-3.25, +0.24] |
| Released 3B | -0.72 [-2.92, +1.40] | -0.24 [-2.49, +1.97] | -0.27 [-1.69, +1.10] | +5.77 [+3.20, +8.52] |
| Solver × 3 | -1.92 [-3.82, -0.23] | -1.04 [-2.92, +0.74] | +0.27 [-1.02, +1.60] | +2.16 [-0.08, +4.51] |

The one-worker recheck confirmed all 41 distinct passes across the new runs, including the bare 3B first answers used for fixed repairs. One of 26 distinct timeouts passed. Substituting the repeat verdict would give 7B 25 final passes. We retain the first score.

[Paired contest totals](external-counts.json) · [Estimates](external-summary.json) · [Job accounting](external-generation.json) · [Rechecks](external-stability.json)

## Development · 176 problems, 144 contests

| Model | First | Final | First timeouts | Own repairs | Fixed / 149 | Fixed copies | Output tokens | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bare 3B | 22 | 22 | 12 | 0/149 | 0 | 141 | 54,824 | 344 |
| Released 3B | 25 | 31 | 25 | 6/136 | 10 | 5 | 64,074 | 336 |
| 7B | 33 | 37 | 15 | 4/133 | 8 | 79 | 38,830 | 435 |
| Solver 17 | 31 | 38 | 15 | 7/139 | 10 | 17 | 58,658 | 369 |
| Solver 29 | 31 | 37 | 16 | 6/136 | 12 | 18 | 59,542 | 341 |
| Solver 43 | 31 | 39 | 17 | 8/138 | 11 | 17 | 60,126 | 385 |

| 3B minus 7B, pp | First | Final | Fixed repairs | First timeouts |
| --- | ---: | ---: | ---: | ---: |
| Bare 3B | -6.25 [-12.14, -0.56] | -8.52 [-14.71, -2.34] | -5.37 [-9.21, -2.05] | -1.70 [-6.11, +2.72] |
| Released 3B | -4.55 [-11.18, +1.78] | -3.41 [-10.11, +3.41] | +1.34 [-2.10, +5.19] | +5.68 [+0.57, +10.78] |
| Solver × 3 | -1.14 [-7.49, +5.29] | +0.57 [-5.62, +6.94] | +2.01 [-1.60, +5.94] | +0.57 [-4.03, +5.17] |

The one-worker recheck confirmed all 67 distinct passes across the new runs, including the bare 3B first answers used for fixed repairs. One of 33 distinct timeouts passed. Substituting the repeat verdict would give 7B 38 final passes. We retain the first score.

[Paired contest totals](dev-counts.json) · [Estimates](dev-summary.json) · [Job accounting](dev-generation.json) · [Rechecks](dev-stability.json)

## Reading the tables

Timings sum first-answer and own-retry generation jobs, including model load and startup, on one A100 per job. They exclude judging and the separate fixed call. The bare 3B fixed and own rows reuse one job. The token counts are generated lengths including stop tokens. Jobs ran at different times and on shared systems. These are observed costs under the same cap.

For each paired difference we average the three solver seeds within a problem and resample complete source contests 10,000 times with seed 17. Intervals show the 2.5th and 97.5th percentiles. Fixed repair rates use eligible errors per draw. Positive differences favor the 3B except for timeouts. Intervals omit training-seed variation and multiple-comparison correction.

Recompute both sets offline from the recipe directory using `python3 -BS verify_scale.py reference7b`.
