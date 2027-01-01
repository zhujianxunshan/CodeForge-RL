# Can one checkpoint solve both versions after a one-rule change?

[中文](results.zh-CN.md) · [Generate tasks](README.md) · [Preregistered conditions](protocol.md) · [Pair records](paired.json) · [Verifier](../../verify_specifications.py)

**Broad solved both versions in 23/96 paired attempts, compared with 20/96 for narrow.** Each training seed attempted the same 32 pairs. The difference and 95% interval were +3.12 [-3.12, +10.42] percentage points, resampling whole pairs.

For example, one task asks for the first position of the maximum and its counterpart asks for the last. Both examples have identical answers under either rule. The 16 hidden inputs are identical within a pair, with eight distinguishing the rules and eight giving equal answers. Each checkpoint makes one first attempt per version, without feedback. A pair counts only if that same checkpoint passes both versions.

P1 RPO and P3 solver are the earlier three-seed controls. The P7 arms repeat prior problems, cover more distinct problems, or also diversify preference pairs at the same row budget. Base and released are single checkpoints, with smaller denominators.

| Checkpoint | Single passes | Both | Exactly one | Neither | Timeouts | Same code | Both on replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3B | 31/64 | 10/32 | 11 | 11 | 0 | 2 | 10 |
| Released | 37/64 | 14/32 | 9 | 9 | 1 | 1 | 14 |
| P1 RPO | 118/192 | 44/96 | 30 | 22 | 2 | 10 | 44 |
| P3 solver | 111/192 | 37/96 | 37 | 22 | 1 | 10 | 37 |
| Narrow | 69/192 | 20/96 | 29 | 47 | 1 | 15 | 20 |
| Broad | 68/192 | 23/96 | 22 | 51 | 0 | 9 | 23 |
| Spread | 28/192 | 5/96 | 18 | 73 | 0 | 15 | 5 |

| Contrast | Gained both | Lost both | Difference and 95% interval (pp) |
| --- | ---: | ---: | ---: |
| broad − narrow | 7 | 4 | +3.12 [-3.12, +10.42] |
| spread − broad | 1 | 19 | -18.75 [-31.25, -8.33] |

We paired by rule and training seed without cross-seed voting. Each of 10,000 draws with seed 17 keeps all methods and training seeds together. Percentile intervals describe variation across pairs only, with no multiplicity correction. Same code counts only nonempty, exact source matches after stripping surrounding whitespace. Different programs can still behave identically.

## Rechecks and limits

Original judging used three workers and rechecks used one. Each case had a three-second limit. Among 253 distinct programs checked again, 249/249 original passes held up and 0/4 timeout-only programs passed. We keep the original counts. These are short, author-written tasks with deliberately selected boundary cases. They have no role in training, selection or promotion and cannot establish general understanding.

## By family and checkpoint

| Checkpoint | Single passes | Both | Exactly one | Neither | Timeouts | Same code | Both on replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3B | 31/64 | 10/32 | 11 | 11 | 0 | 2 | 10 |
| Released | 37/64 | 14/32 | 9 | 9 | 1 | 1 | 14 |
| rpo17 | 40/64 | 14/32 | 12 | 6 | 0 | 4 | 14 |
| rpo29 | 39/64 | 15/32 | 9 | 8 | 1 | 4 | 15 |
| rpo43 | 39/64 | 15/32 | 9 | 8 | 1 | 2 | 15 |
| p3solver17 | 37/64 | 13/32 | 11 | 8 | 0 | 3 | 13 |
| p3solver29 | 36/64 | 11/32 | 14 | 7 | 1 | 4 | 11 |
| p3solver43 | 38/64 | 13/32 | 12 | 7 | 0 | 3 | 13 |
| p7rnarrow17 | 21/64 | 6/32 | 9 | 17 | 0 | 4 | 6 |
| p7rnarrow29 | 21/64 | 6/32 | 9 | 17 | 0 | 6 | 6 |
| p7rnarrow43 | 27/64 | 8/32 | 11 | 13 | 1 | 5 | 8 |
| p7rbroad17 | 20/64 | 7/32 | 6 | 19 | 0 | 2 | 7 |
| p7rbroad29 | 23/64 | 7/32 | 9 | 16 | 0 | 4 | 7 |
| p7rbroad43 | 25/64 | 9/32 | 7 | 16 | 0 | 3 | 9 |
| p7rspread17 | 8/64 | 1/32 | 6 | 25 | 0 | 6 | 1 |
| p7rspread29 | 9/64 | 1/32 | 7 | 24 | 0 | 5 | 1 |
| p7rspread43 | 11/64 | 3/32 | 5 | 24 | 0 | 4 | 3 |

<details>
<summary>Sequence</summary>

| Checkpoint | Single passes | Both | Exactly one | Neither | Timeouts | Same code | Both on replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3B | 12/16 | 4/8 | 4 | 0 | 0 | 0 | 4 |
| Released | 12/16 | 4/8 | 4 | 0 | 0 | 1 | 4 |
| P1 RPO | 37/48 | 15/24 | 7 | 2 | 0 | 2 | 15 |
| P3 solver | 35/48 | 13/24 | 9 | 2 | 0 | 4 | 13 |
| Narrow | 30/48 | 10/24 | 10 | 4 | 0 | 6 | 10 |
| Broad | 30/48 | 11/24 | 8 | 5 | 0 | 1 | 11 |
| Spread | 13/48 | 1/24 | 11 | 12 | 0 | 8 | 1 |
| rpo17 | 13/16 | 5/8 | 3 | 0 | 0 | 1 | 5 |
| rpo29 | 12/16 | 5/8 | 2 | 1 | 0 | 1 | 5 |
| rpo43 | 12/16 | 5/8 | 2 | 1 | 0 | 0 | 5 |
| p3solver17 | 12/16 | 5/8 | 2 | 1 | 0 | 2 | 5 |
| p3solver29 | 12/16 | 4/8 | 4 | 0 | 0 | 1 | 4 |
| p3solver43 | 11/16 | 4/8 | 3 | 1 | 0 | 1 | 4 |
| p7rnarrow17 | 10/16 | 3/8 | 4 | 1 | 0 | 3 | 3 |
| p7rnarrow29 | 10/16 | 4/8 | 2 | 2 | 0 | 1 | 4 |
| p7rnarrow43 | 10/16 | 3/8 | 4 | 1 | 0 | 2 | 3 |
| p7rbroad17 | 10/16 | 4/8 | 2 | 2 | 0 | 0 | 4 |
| p7rbroad29 | 10/16 | 4/8 | 2 | 2 | 0 | 1 | 4 |
| p7rbroad43 | 10/16 | 3/8 | 4 | 1 | 0 | 0 | 3 |
| p7rspread17 | 4/16 | 0/8 | 4 | 4 | 0 | 3 | 0 |
| p7rspread29 | 4/16 | 0/8 | 4 | 4 | 0 | 2 | 0 |
| p7rspread43 | 5/16 | 1/8 | 3 | 4 | 0 | 3 | 1 |

</details>

<details>
<summary>Parameterized</summary>

| Checkpoint | Single passes | Both | Exactly one | Neither | Timeouts | Same code | Both on replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3B | 6/16 | 2/8 | 2 | 4 | 0 | 0 | 2 |
| Released | 12/16 | 5/8 | 2 | 1 | 0 | 0 | 5 |
| P1 RPO | 36/48 | 15/24 | 6 | 3 | 0 | 2 | 15 |
| P3 solver | 34/48 | 13/24 | 8 | 3 | 0 | 1 | 13 |
| Narrow | 16/48 | 5/24 | 6 | 13 | 0 | 1 | 5 |
| Broad | 18/48 | 8/24 | 2 | 14 | 0 | 2 | 8 |
| Spread | 12/48 | 4/24 | 4 | 16 | 0 | 1 | 4 |
| rpo17 | 12/16 | 5/8 | 2 | 1 | 0 | 1 | 5 |
| rpo29 | 12/16 | 5/8 | 2 | 1 | 0 | 1 | 5 |
| rpo43 | 12/16 | 5/8 | 2 | 1 | 0 | 0 | 5 |
| p3solver17 | 11/16 | 4/8 | 3 | 1 | 0 | 0 | 4 |
| p3solver29 | 11/16 | 4/8 | 3 | 1 | 0 | 0 | 4 |
| p3solver43 | 12/16 | 5/8 | 2 | 1 | 0 | 1 | 5 |
| p7rnarrow17 | 5/16 | 2/8 | 1 | 5 | 0 | 0 | 2 |
| p7rnarrow29 | 5/16 | 1/8 | 3 | 4 | 0 | 1 | 1 |
| p7rnarrow43 | 6/16 | 2/8 | 2 | 4 | 0 | 0 | 2 |
| p7rbroad17 | 5/16 | 2/8 | 1 | 5 | 0 | 0 | 2 |
| p7rbroad29 | 7/16 | 3/8 | 1 | 4 | 0 | 1 | 3 |
| p7rbroad43 | 6/16 | 3/8 | 0 | 5 | 0 | 1 | 3 |
| p7rspread17 | 3/16 | 1/8 | 1 | 6 | 0 | 1 | 1 |
| p7rspread29 | 4/16 | 1/8 | 2 | 5 | 0 | 0 | 1 |
| p7rspread43 | 5/16 | 2/8 | 1 | 5 | 0 | 0 | 2 |

</details>

<details>
<summary>Strings</summary>

| Checkpoint | Single passes | Both | Exactly one | Neither | Timeouts | Same code | Both on replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3B | 8/16 | 3/8 | 2 | 3 | 0 | 1 | 3 |
| Released | 8/16 | 3/8 | 2 | 3 | 1 | 0 | 3 |
| P1 RPO | 24/48 | 6/24 | 12 | 6 | 2 | 6 | 6 |
| P3 solver | 22/48 | 6/24 | 10 | 8 | 1 | 4 | 6 |
| Narrow | 10/48 | 1/24 | 8 | 15 | 1 | 4 | 1 |
| Broad | 5/48 | 0/24 | 5 | 19 | 0 | 3 | 0 |
| Spread | 3/48 | 0/24 | 3 | 21 | 0 | 4 | 0 |
| rpo17 | 8/16 | 2/8 | 4 | 2 | 0 | 2 | 2 |
| rpo29 | 8/16 | 2/8 | 4 | 2 | 1 | 2 | 2 |
| rpo43 | 8/16 | 2/8 | 4 | 2 | 1 | 2 | 2 |
| p3solver17 | 7/16 | 2/8 | 3 | 3 | 0 | 1 | 2 |
| p3solver29 | 7/16 | 2/8 | 3 | 3 | 1 | 2 | 2 |
| p3solver43 | 8/16 | 2/8 | 4 | 2 | 0 | 1 | 2 |
| p7rnarrow17 | 2/16 | 0/8 | 2 | 6 | 0 | 1 | 0 |
| p7rnarrow29 | 2/16 | 0/8 | 2 | 6 | 0 | 1 | 0 |
| p7rnarrow43 | 6/16 | 1/8 | 4 | 3 | 1 | 2 | 1 |
| p7rbroad17 | 1/16 | 0/8 | 1 | 7 | 0 | 1 | 0 |
| p7rbroad29 | 2/16 | 0/8 | 2 | 6 | 0 | 1 | 0 |
| p7rbroad43 | 2/16 | 0/8 | 2 | 6 | 0 | 1 | 0 |
| p7rspread17 | 1/16 | 0/8 | 1 | 7 | 0 | 1 | 0 |
| p7rspread29 | 1/16 | 0/8 | 1 | 7 | 0 | 2 | 0 |
| p7rspread43 | 1/16 | 0/8 | 1 | 7 | 0 | 1 | 0 |

</details>

<details>
<summary>Grids</summary>

| Checkpoint | Single passes | Both | Exactly one | Neither | Timeouts | Same code | Both on replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3B | 5/16 | 1/8 | 3 | 4 | 0 | 1 | 1 |
| Released | 5/16 | 2/8 | 1 | 5 | 0 | 0 | 2 |
| P1 RPO | 21/48 | 8/24 | 5 | 11 | 0 | 0 | 8 |
| P3 solver | 20/48 | 5/24 | 10 | 9 | 0 | 1 | 5 |
| Narrow | 13/48 | 4/24 | 5 | 15 | 0 | 4 | 4 |
| Broad | 15/48 | 4/24 | 7 | 13 | 0 | 3 | 4 |
| Spread | 0/48 | 0/24 | 0 | 24 | 0 | 2 | 0 |
| rpo17 | 7/16 | 2/8 | 3 | 3 | 0 | 0 | 2 |
| rpo29 | 7/16 | 3/8 | 1 | 4 | 0 | 0 | 3 |
| rpo43 | 7/16 | 3/8 | 1 | 4 | 0 | 0 | 3 |
| p3solver17 | 7/16 | 2/8 | 3 | 3 | 0 | 0 | 2 |
| p3solver29 | 6/16 | 1/8 | 4 | 3 | 0 | 1 | 1 |
| p3solver43 | 7/16 | 2/8 | 3 | 3 | 0 | 0 | 2 |
| p7rnarrow17 | 4/16 | 1/8 | 2 | 5 | 0 | 0 | 1 |
| p7rnarrow29 | 4/16 | 1/8 | 2 | 5 | 0 | 3 | 1 |
| p7rnarrow43 | 5/16 | 2/8 | 1 | 5 | 0 | 1 | 2 |
| p7rbroad17 | 4/16 | 1/8 | 2 | 5 | 0 | 1 | 1 |
| p7rbroad29 | 4/16 | 0/8 | 4 | 4 | 0 | 1 | 0 |
| p7rbroad43 | 7/16 | 3/8 | 1 | 4 | 0 | 1 | 3 |
| p7rspread17 | 0/16 | 0/8 | 0 | 8 | 0 | 1 | 0 |
| p7rspread29 | 0/16 | 0/8 | 0 | 8 | 0 | 1 | 0 |
| p7rspread43 | 0/16 | 0/8 | 0 | 8 | 0 | 0 | 0 |

</details>

Within each family, pair records use the generator’s sorted rule names. Two initial status letters and two replay letters use P for pass, T for timeout and F for other failures. Other failures keep their original status. The final bit is 1 for identical nonempty programs. Generated code stays private.

```bash
python3 -BS recipes/codeforge-coder-3b/verify_specifications.py
```
