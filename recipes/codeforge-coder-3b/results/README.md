# CodeForge-Coder-3B on 109 programming problems

**Built with Qwen** · [中文报告](zh-CN.md) · [Released LoRA](https://huggingface.co/shiyunliu/CodeForge-Coder-3B) · [Run the experiment](../README.md#evaluate-three-settings) · [Training data](../data.md)

The [original project](https://github.com/zhujianxunshan/CodeRepair-PostTraining/blob/main/docs/extension.md) started with repair training. It then added preferences over first answers after independent solving slipped on some external subsets. Here we reran the base model and the existing final adapter, `dpo43`, using the CodeForge pipeline on a previously used set of Codeforces problems.

**Most of the gain came before feedback.** The adapter passed 79 first attempts and repaired 11 more of its own failures. The base passed 45 first attempts and repaired none. The adapter also produced 73 more first-answer timeouts. These results compare two checkpoints. Isolating the contribution of DPO would require an intermediate checkpoint under the same protocol.

## Independent solving and one retry

Each model received nine attempts per task. A public failure qualified for one greedy repair. Final success counts each attempt at most once. Coverage counts different problems with at least one passing program. Changes are in percentage points, computed before rounding.

| Metric | Qwen2.5-Coder-3B-Instruct | With the adapter | Change [95% interval] |
| --- | ---: | ---: | ---: |
| Greedy first answer | 6/109 (5.50%) | 9/109 (8.26%) | +2.75 [−1.68, +7.76] |
| All first attempts | 45/981 (4.59%) | 79/981 (8.05%) | +3.47 [+0.69, +7.23] |
| After one allowed repair | 45/981 (4.59%) | 90/981 (9.17%) | +4.59 [+1.57, +8.41] |
| First-answer coverage | 13/109 (11.93%) | 16/109 (14.68%) | +2.75 [−0.95, +6.84] |
| Coverage after repair | 13/109 (11.93%) | 21/109 (19.27%) | +7.34 [+1.98, +12.87] |
| First-answer timeouts | 36/981 (3.67%) | 109/981 (11.11%) | +7.44 [+4.52, +10.83] |

- The eight sampled trials per task yielded 39/872 and 70/872 passes. The overall first-attempt rate pools those draws with the greedy one. Use the first row for a single greedy request.
- Twelve tasks had a successful first answer from both models. Those tasks accounted for **30 of the 34 net additional first passes** (44 to 74). The adapter gained four tasks and lost one. The intervals for greedy first answers and first-answer coverage include zero.
- The base and adapter had 854 and 822 eligible failures respectively. Hidden-only failures (69 and 79) received no feedback. Truncated first answers (13 and 1) stayed in the denominator. The adapter's 11 successful repairs added five problems to its own coverage.

## Repairing identical programs

We froze the base model's first programs, verdicts, feedback and retry eligibility. Both models received the same 854 failures across 107 tasks from 83 contests. This comparison removes changes in which problems the model fails on at the first attempt.

| Metric | Base | With the adapter |
| --- | ---: | ---: |
| Mean repair rate across eligible tasks | 0.00% | 2.61% |
| Passed repairs across attempts | 0/854 (0.00%) | 12/854 (1.41%) |
| Resubmitted the original code unchanged | 759/854 (88.88%) | 7/854 (0.82%) |

We averaged each task's fraction repaired with equal task weights. The change was **+2.61 points** [ +0.31, +5.67 ]. Only seven tasks improved, 100 tied, and one task accounted for six of the twelve successes. Copying compares source text after stripping outer whitespace. A changed submission may still fail. The fixed arm starts with the base's first answers, so its 12 successes must never be added to the adapter's 79 independent passes.

## Recalculate without a GPU

From the repository root, use Python 3.9+ and its standard library. No model or package installation is needed.

```bash
R=recipes/codeforge-coder-3b
python3 "$R/summarize.py" "$R/results/contest-counts.json"
python3 "$R/summarize.py" "$R/results/contest-counts.json" --json
```

[Anonymous counts](contest-counts.json) contain one array per contest and one record per task. Within `base` and `adapter`, `eligible` counts visible failures and `fixed` counts successful **own** repairs. The two outer `adapter_fixed` fields count successes and copies on the base failures. [Paired changes](paired.json) are in points. [Full summaries](summary.json) store rates as fractions and include verdict breakdowns. In that file, `adapter_on_base` keeps the base's first answers. The exports omit task IDs, problem text, submissions, tests and training rows. They support recalculating the statistics. Executing the tasks again requires a lawfully sourced catalog.

## What was measured

- **Cohort.** 109 tasks from 85 contests, sourced through APPS (55), TACO (32), Open-R1 (13) and CodeContests test (9). The judge used 247 public and 2,600 hidden cases. These tasks were used previously. The [historical run](https://github.com/zhujianxunshan/CodeRepair-PostTraining/blob/main/docs/extension.md) recorded 43 and 77 first passes. The table above uses only this replay.
- **Generation.** One greedy response and eight draws at temperature 0.75 per task. Maximum 768 generated tokens for each answer and repair. Seed 71251 plus trial index for first generation, batches up to 48 with a 60,000 padded input-token budget. One 40 GB A100 per process, BF16 base and FP32 adapter. Use the [pinned revisions](../README.md#start-with-the-released-weights) and [environment](../requirements.txt).
- **Execution.** Three workers on an isolated ARM64 Linux VM, Python 3.12 Alpine and a three-second limit per case. The judge compares output tokens, ignores ASCII case on six tasks and permits 512 KiB on one task instead of 64 KiB. We reused frozen first verdicts when scoring retries. The judge, pipeline, CLI and input-validation files match the release. Batch inference ran during development of 0.2.0, before final checksum, resume and stop-table safeguards.
- **Sensitivity.** A [separate one-worker check](timeout-check.json) sampled six first-answer timeouts per model in each of two groups (public and hidden). Of 24 reruns, 21 timed out and three produced runtime errors. None passed. Primary verdicts were retained.
- **Stability of passes.** We [rejudged all 147 passing submissions](pass-check.json) with one worker, the same tests and the same time limit. Of these, 146 passed again. One sampled base answer timed out on a hidden case and passed three further diagnostic runs. Counting only submissions that passed both initial runs gives 44/981 vs 79/981 first passes and 44/981 vs 90/981 final passes. Coverage, greedy scores and fixed repairs stay unchanged. To recalculate this check, make a copy of the anonymous counts, change `first` from 2 to 1 and `timeouts` from 0 to 1 in `counts[63][1]["base"]` (zero-based), then run `summarize.py` on the copy.
- **Uncertainty.** We drew 85 contests with replacement 10,000 times using seed 17, keeping all tasks, trials and both models together within a sampled contest. Intervals use the 2.5th and 97.5th percentiles of the paired changes. They describe this cohort with fixed weights, excluding variation from retraining. Hardware, batch layout, test coverage and time limits can change the outcome.
