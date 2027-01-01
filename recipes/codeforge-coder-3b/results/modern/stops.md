# How much of the 4B change comes with shorter or missing programs?

This diagnostic follows the [direct-generation comparison](protocol.md) and its [runtime amendment](native.md). We have seen all ten original first-answer output files, including counts of missing programs and function definitions. The two SFT models produced much shorter extracted programs than their bases. Several first-answer scores were already available when we designed this check. Original prediction files keep extracted programs but discard the raw generations that failed extraction. Their stop reasons can no longer be observed directly.

## Record the original programs

For each of the two families, use every checkpoint in the direct comparison. Keep the original 176 first attempts, including empty files. Report the count of empty responses after extraction, the median character count among nonempty responses, the number of parse errors and the number with a Python function definition anywhere in a successfully parsed tree. Count each program once. Treat these as descriptive features, independent of the test verdict. No candidate code needs to run.

## Repeat generation with counters

Reissue the same ordered requests for all ten policies on the second runtime using a clean cache per process, the same local weights, tokenizers, direct prompt, seed 71251 and 768-token greedy budget, with up to 32 sequences and 32,768 input tokens per batch. Use [prediction diagnostics](../../../../docs/batch-inference.md#diagnose-missing-programs). Count through an explicit stop including the stop token, excluding prompt and padding tokens. Separately report new tokens used by invalid responses. Cross-tabulate explicit EOS, fence, no stop at the token limit and other early terminations with extraction failure. A response with no extracted program has no retry, including one that used all 768 tokens. A short program can be correct.

Compare exact extracted strings and the sets of invalid attempts to the originals. Two empty strings matching does not imply identical discarded text. Report differences without overwriting outputs, rejudging new programs, dropping questions or changing any score. This procedure checks whether the same behavior is observable in a separate run. It cannot recover missing raw text or attribute the change to training data alone.
