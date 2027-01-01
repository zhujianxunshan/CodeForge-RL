# P11. Transfer from contest solutions to Python functions

Register this diagnostic before any model answers the function tasks. We already know the earlier 3B and 7B comparisons, some P5 and P6 development counts, P7–P9 training diagnostics and early 4B traces. No input or result from this diagnostic may change training, select a checkpoint or alter the earlier independent comparison. This evaluates transfer to an existing public dataset. Pretraining or community fine-tuning exposure is possible.

## Data and controls

Take all 164 records from [OpenAI HumanEval](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf) (MIT), file `data/HumanEval.jsonl.gz` SHA-256 `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`. Use [the function workflow](../../../../docs/python-functions.md) at `0e818db1f6d813ae427060e03dc2b948b063b888`. Initial hashes are `9a37a76ca8f8c6e56266ab6611103da9ac992e0f44d63a4de216c95dee9aab99` for the private catalog and `f791a2dfd64c4ec2cf45f55f43021ca695fbd8b08f398c134888d0bbf1dcafe0` for the requests. Keep tests and solutions off the model host. Verify all official reference implementations in the isolated judge and check the verdicts on deliberately incorrect examples. Report any harness correction before interpreting predictions. Never remove a task based on results.

We checked prompt overlap against 1,778 training problems before this plan. No pairs met a 60% character five-gram Jaccard threshold or matched by ID, exact normalized text or case digest. No full reference program shared a parsed Python syntax tree with a program in the broad SFT, spread preference or dual-negative input tables. These tests cannot exclude semantic overlap or memorization.

## Frozen model list

- Four anchors. The bare Qwen2.5-Coder-3B-Instruct and 7B-Instruct, the previously released 3B adapter and the broad SFT parent with seed 17 used in [P10](../contrast/protocol.md).
- All 18 [P10](../contrast/protocol.md) adapters, covering DPO and RPO with single, mean or joint negatives at seeds 17, 29 and 43.
- All ten [4B configurations](../modern/protocol.md). For both the official Qwen3.5 and community Coder checkpoints use the initial model, SFT, DPO, RPO and edit-position variant. These runs have one training seed. Interpret them separately from the 3B comparison.

## Measurement

One greedy attempt per task for each of the 32 configurations. Use a complete-function instruction and the original public prompt including the docstring, example calls and any helper functions. No extra solutions, test-driven retries, sampling, voting or reranking. Use 768 new tokens, seed 71251, BF16, one A100 per model run, at most 32 requests and 32,768 padded input tokens per batch. Use `fenced` for both Qwen2.5 sizes and `qwen35-direct` for Qwen3.5, with an empty closed thinking block. Verify all requests and adapter hashes. Record model family, generation settings, latency and peak PyTorch allocations. Cross-family comparisons include formatting and library differences.

Use fresh Python 3.12 Alpine containers on the isolated evaluation machine with three workers and three seconds for the entire test suite of each completion. The harness supplies public helpers, seeds Python's `random` with 17 before the checks and requires a completion marker. Count invalid answers, timeouts and runtime failures in the denominator. Recheck distinct passes and timeouts with one worker and keep the first verdicts. Neither wall time nor a pass implies correctness outside the supplied tests. This protocol differs from the original HumanEval completion evaluator and does not yield an official leaderboard score.

The main transfer contrast is joint minus mean RPO in first-pass percentage points. Also show joint minus single, mean minus single, the matching DPO contrasts and RPO minus DPO per reduction. Show the singleton anchors individually. Compare each 4B continuation to its SFT parent within family. For every contrast resample **tasks**, keeping all responses to the same task together, using Python random seed 17, 10,000 draws and percentile limits 2.5% and 97.5%. Average the three P10 seeds inside the task. Do not treat 492 attempts as independent tasks. No multiplicity correction or estimate of training-seed uncertainty. Report all ties and regressions. A higher score here alone cannot justify replacing the released adapter.
