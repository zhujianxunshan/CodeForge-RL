# Scale reference with Qwen2.5-Coder-7B-Instruct

This is a **secondary comparison** added after seeing the main 3B counts on development and independent tasks, before making any 7B predictions on these two catalogs. It does not change the [locked 3B selection](../external/checkpoints.json), the primary hypotheses or the release decision. The same 7B model previously generated candidates on **training problems**. Those calls used a separate training-only teacher mode.

## Question and systems

How much of the gap between the unadapted 3B and 7B instruction models does the [released 3B adapter](https://huggingface.co/shiyunliu/CodeForge-Coder-3B) close? Report the signed differences for the released 3B minus 7B and bare 3B minus 7B in percentage points. Also show the three prespecified P3 solver runs, averaged within problem, as context. Keep every checkpoint fixed. Use the existing 3B records. Never choose the best training seed on the comparison tasks.

The reference is [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct), without LoRA, quantization or further training. Its model file fingerprint is `5a31fecd378f813689cdee36fb5c9e67a51560416c4fe1fd4f5f78da601cf820`. The two sizes differ in more than parameter count. This comparison cannot isolate a causal effect of scale. The 3B recipe and [adapter license](../../README.md) still apply to the 3B runs.

## Matched requests

- Evaluate all [416 Codeforces problems](../external/README.md), spanning 285 contests. Separately report the 176 development problems from 144 contests. Both sets have been used in the 3B studies. There is no new blind test set.
- Use the original problem text, role prompts, chat formatting and program extraction. Decode one greedy program and allow one greedy retry on its own first public failure. There is no retry for a hidden-only failure. For the fixed repair endpoint, separately supply the exact same public errors, first programs and feedback from the unadapted 3B as before. These pools contain 367 external and 149 development failures.
- Each call allows at most 768 generated tokens. Use one A100 40 GB per job, BF16, 48 sequences per batch and 60,000 padded input tokens. Keep the prediction and retry seeds at 71251 and 95171. Equal token caps do not guarantee equal costs. Record wall times and output tokens separately. No access to private tests on the generation host.
- The original isolated Python judge keeps its image, three workers and three-second per-case timeout. Repeat all distinct 7B passes and timeouts with a single worker. Keep the initial scores and report rerun outcomes separately. Do not regenerate on a timeout.

## Analysis

The main descriptive endpoint is the difference in **final passes** on the 416 problems. Also report first passes, first timeouts and repairs on the fixed 3B failures. Count gains and losses for the paired, single-checkpoint comparisons. For each difference, resample whole source contests with replacement 10,000 times, retaining all systems and seeds together. Use seed 17 and the 2.5th and 97.5th percentiles. Ratios are computed over eligible decisions within each draw. These intervals describe problem sampling variation and do not correct for multiple comparisons. Do not combine the two splits or describe the result as a leaderboard score.
