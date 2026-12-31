# Can corrected programs teach a model to solve from scratch?

[中文](zh-CN.md) · [Run this comparison](../../contexts.md) · [Full training counts](training-counts.json)

We took 1,984 previously successful repairs of 507 different training problems. We trained nine Qwen2.5-Coder-3B-Instruct LoRAs. Within a seed, every run learned from the same 267,031 answer tokens in the same order. We changed what the model saw before the answer. The repair prompt included the failed program and public feedback. The problem prompt showed the task alone. The balanced run changed 992 examples to problem prompts, spreading them across tasks.

**Removing the failed program from half the prompts did not recover independent solving.** Compared with repair prompts, this balanced assignment lost 2.46 percentage points on the first answer and 2.65 points after a retry. Changing the input does not change how a target was obtained. A corrected program may be a poor example of what the model would write on a first attempt.

| Prompt during SFT | First pass | After a retry | Fixed repairs, by seed | Unchanged on fixed failures |
| --- | ---: | ---: | ---: | ---: |
| Repair | 11.93% | 12.69% | 0, 0, 0 | 82.55% |
| Problem | 10.42% | 10.61% | 0, 0, 0 | 94.63% |
| Balanced | 9.47% | 10.04% | 0, 1, 1 | 87.70% |

Each percentage is the mean across seeds 17, 29 and 43. Each model got one greedy first answer on 176 development tasks and up to one greedy repair after a public failure. For a separate repair-only comparison, each model saw the same 149 eligible failures of the original base. A changed answer earns no credit unless it passes the tests.

| Change from repair prompts | First pass, pp [95% interval] | After a retry, pp [95% interval] |
| --- | ---: | ---: |
| Problem | −1.52 [−3.98, +0.57] | −2.08 [−4.65, +0.00] |
| Balanced | −2.46 [−4.89, −0.40] | −2.65 [−5.04, −0.72] |

## Check the evidence

Run these commands from the repository root with CodeForge-RL installed. The matrix contains counts grouped by contest. The second command also reports copies, timeouts and the number of valid bootstrap draws.

```bash
R=recipes/codeforge-coder-3b
python "$R/contexts.py" "$R/results/contexts/matrix.json"
python "$R/contexts.py" "$R/results/contexts/matrix.json" --json
```

- All runs started from the base with rank 16 LoRA on the query and value projections. Training used plain cross-entropy on answer tokens, one epoch, 62 updates of 32 examples and a peak learning rate of 0.0001. The repair arm here has no edit weighting or copy penalty. It differs from the SFT parent of our preference experiments.
- Prompt totals were 1,110,544 tokens for repair, 738,782 for problem and 923,488 for balanced. Instructions and compute both change with the prompt. The comparison cannot attribute the result specifically to feedback. Historical training labels lacked original test fingerprints. The matched study preserves those labels.
- Decoding allowed 768 new tokens per call. The [development protocol](../dev/README.md) describes the judge and fixed failures. We [reran](stability.json) each distinct passing or timed-out submission across the 18 policies with a single worker. All 79 passes and 45 timeouts kept their original status.
- The paired intervals resample 144 contests 10,000 times with seed 17, keeping all three training seeds together. They are conditional on these runs, with no adjustment for multiple comparisons. This development catalog informed later choices.
