# Why can two Qwen3.5 synthetic generations differ?

This is a diagnostic on the community 4B checkpoint. It uses the same two harmless synthetic questions as the original preflight. It does not inspect the 176 development outcomes or change the training examples, generation budgets, seeds, selection rules or the released 3B model.

## Failure observed before this check

The [first portability rule](platform.md) is **not met**. The first two new cold-cache runs on the second runtime matched the output digest of the original two-prompt batch. The third repeated its own generation exactly but differed across runs. In the two-prompt batch the generated sequence lengths were 58 and 119 in the original run, then 58 and 119, 58 and 119, and 58 and 60. Both losses agreed with the original platform within 0.00001 in the first two reruns. The third run also differed on loss and gradient norm.

All four checks used the same model digest, prompt digest and library versions. The recorded Triton timing tables from the three cold-cache reruns have 16 common keys. Several kernel choices differ. For the forward gated layer normalization entry, the first two selected 8 warps and the third selected 16, with block size 16 and three stages in all three runs. This association prompted the experiment below. It does not establish the cause. The original platform chose four warps for its corresponding key.

## Counterfactual check fixed before running interventions

Use the secondary platform only. Verify the locally archived timing-table manifest by SHA-256 (`72cf54a9c45a7b312dc05abcac5df4d905dd81c49118db32d6cd026403e21803`). In a fresh directory for each job, preload only the specified JSON autotuning measurements. Recompile all code locally. Never transfer compiled kernels between experiments. Keep the original BF16 prompts, LoRA, generation and two update checks. The names A and B follow original trial order, independent of the optimizer and target benchmark.

| Run | Other 15 timing tables | Forward gated layer normalization timing table |
| --- | --- | --- |
| A | First repeat on secondary runtime | First (8 warps) |
| B | Third repeat | Third (16 warps) |
| AB | First repeat | Third (16 warps) |
| BA | Third repeat | First (8 warps) |
| C1, C2, C3 | None, each run tunes anew | First (8 warps) |

For each run, require a hit on the intended forward normalization entry, two nonempty repeatable generations, the same prefixes and trainable sizes, positive finite gradient norm, and a lower finite loss after the first optimizer update. Inspect both per-prompt digests. Report every run. The crossover supports a contribution of this timing choice only if A and B recover their two original output digests and both swaps take on the donor output digest. Other configurations can interact. No inference about a benchmark gain follows.

For a separate secondary runtime with only this single timing entry seeded, require all three C probes to agree with the original platform's output digest as well as both successful crossover directions. Report the absolute 0.00001 numerical checks separately even if they fail. Only this limited runtime qualifies for the interrupted community continuations on the second host. Record the table identity and runtime used, and retain the earlier SFT and predictions unchanged. If the original host becomes free, prefer it for the full set of continuations when none have started elsewhere. Treat the entire study as exploratory. No claim of bitwise reproducibility, exact inference portability on other input shapes or validation of a new code solution follows.
