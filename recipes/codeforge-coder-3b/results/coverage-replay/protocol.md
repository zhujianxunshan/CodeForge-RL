# P12. Does allocating supervised examples by task help first answers?

Register this comparison before running any proposed TACO reference or model program. We know P1–P6 results or partial counts, P7–P10 training diagnostics, the source distribution, the screening and token counts. None of the outcomes below can alter the previous studies, the old 416-question comparison or the public adapter.

## Reserve related tasks together

Use [BAAI/TACO](https://huggingface.co/datasets/BAAI/TACO/tree/d593ed0a2becbbc952230bb89be09189bf1056dc/ALL), the nine training files in [the manifest](../../../../examples/taco-train.json), the [screening recipe](../../../../docs/taco-training.md) at `dc33a1cb619738a4461bf606b18a8409b485c803` and the [screening record](nominations.json). Evaluate on a project-specific holdout carved out of the training split. This is not the TACO benchmark test set.

- Protect 2,963 existing catalog entries. These include 1,969 archived training tasks, 701 earlier Codeforces evaluation entries, 65 transfer tasks, 164 function tasks and 64 specification tasks. Block their 1,079 distinct Codeforces contests. Check normalized prompts, complete selected test suites, 60% character five-gram overlap and shared stripped inputs of at least 24 characters. For the extra input check only, scan candidate inputs up to 8,192 characters before normalizing whitespace.
- Additional project filters narrow the domain to ordinary short, deterministic programming problems. They also remove topics with specialized requirements, floating-point comparisons, diagrams and ambiguous output formats. We inspected aggregate coverage on a single shard during pipeline development. The general script alone does not reproduce the project exclusions or the private catalog.
- From 25,443 rows we obtain 1,711 nominations in 1,315 source groups. Reserve the first 272 groups ordered by CodeForge `digest(["codeforge-p12", group])`. Use contest identifiers for Codeforces and for AtCoder where present. Else use the source and a normalized prompt digest as the group. This can miss related tasks. Keep the remaining groups for training.
- Compare complete parsed candidate trees against the 8,770 distinct trees in the P7 broad SFT, P7 spread preference and P10 dual-negative tables. Remove collisions. Reject examples failing the 3B training encoder, over 769 answer tokens including EOS, or longer than 1,280 prompt plus answer tokens. These decisions use reference solutions and candidate metadata only. Keep both sides fixed thereafter.
- Before execution, 1,294 training candidates and 328 evaluation candidates remain, with 9,521 constructed tests in total. Retain a task only if the single preselected reference passes every selected test. No alternate answers, case corrections or exclusions based on model behavior. Report failures by split and source totals. Require at least 562 eligible training and 128 eligible evaluation problems. Record their digests before optimization. Run references and predictions in the isolated three-worker Python judge with three seconds per case.

| Frozen private input | SHA-256 |
| --- | --- |
| Task catalog | `6c68e7fc078024aa998e4fb0ef382a9bb90fdbea557b36bd13faa1cc66031044` |
| Reference programs | `ea9d9830abceff98f5452b140dee08c045443711ed1316f881998cf2e164dea0` |
| Cohorts and splits | `90635ab41742cdd0b6ba9348ac4354703c3c69f339f17791b087814e3edd5581` |

This construction favors short, verifiable tasks with Python answers. The default check compares whitespace-separated output. Fewer than seven tests can miss incorrect programs. Neither screen detects every duplicate, historical use or pretraining exposure. Keep solutions and tests out of the model evaluation requests.

## Change only the supervised example allocation

Use the [replay trainer](../../../../docs/rpo-replay.md) and [allocation script](../../../../examples/replay_coverage.py) from `158f16cf7007f62d50d761c0098a9f63964aace0`. All fits start from the same P7 broad SFT checkpoint, seed 17, weights `f7f4e6e3d261ee68ca4aa483127f5febe2933779a1b8e735851abfd924296be2`. Keep the same P7 spread preferences, SHA-256 `04a26d1532930eb35bb82bb37b9acf68eb00dad30fd932e8417913e4aac264c8`. They contain 1,840 first-answer pairs on 1,278 old tasks.

Compare five policies with preference order seeds 17, 29 and 43. Keep all 15 fits. Use Qwen2.5-Coder-3B-Instruct with the existing rank-16 query and value LoRA, BF16, the `coder-3b` prompt, deterministic operations, one epoch, 115 updates of 16 pairs, a microbatch budget of 2,560 padded tokens, optimizer-shaped frozen reference batches, constant learning rate 0.00004, beta 0.1 and RPO alpha 0.2. Compute the imitation loss as the negative mean log probability of the supervised answer. Match rows and number of updates. Token counts and runtime can differ.

| Arm | Preference update | Supervised update |
| --- | --- | --- |
| DPO | Standard DPO | None |
| RPO | Same | Use the chosen answer in the same forward |
| Same | Same | Recompute the same chosen answer in a separate forward |
| Random | Same | In that separate forward, replace 562 positions across all pairs |
| Coverage | Same | Replace only repeats, keeping one original position per task |

The allocation seed is fixed at 17, independently of training order. Random and Coverage insert the same 562 new answers in the same relative order. Coverage supervises all 1,840 distinct tasks once each. Check digests, update counts, loss traces, token totals and task coverage. The original preference margin never uses the replay answer.

## Measure transfer once

Score all 15 models and four single-checkpoint anchors on the reserved tasks. The anchors are bare Qwen2.5-Coder-3B-Instruct, bare Qwen2.5-Coder-7B-Instruct, the existing released 3B adapter and the common SFT parent. Use one greedy first answer, at most one greedy repair on public failure, and repairs on identical eligible public failures of the bare 3B model. Use 768 new tokens each time, the same problem and retry templates, and no reranking. Reuse the 3B retry results for its own fixed pool. No retries on hidden-only failures. Recheck distinct passing and timed-out programs with one worker. Keep original verdicts for the main analysis.

The primary contrast is **Coverage minus ordinary RPO on first-answer pass rate**. To support an effect of allocation, also require an entirely positive interval versus Random on the same endpoint. Report Same versus RPO to quantify changes from recomputation, Coverage versus Same, Random versus Same, RPO versus DPO and Coverage versus DPO. Show first, final, fixed repair, copy and timeout counts. Report losses alongside gains. Do not call an increase in first passes a simultaneous improvement in repair capability without evidence on the fixed pool.

Use 10,000 paired bootstrap resamples of the remaining source groups with replacement and Python random seed 17. Keep all questions in a group and all methods and preference seeds together. Use task-weighted rate differences in percentage points and the 2.5th and 97.5th percentiles. Skip draws without any eligible fixed failures only for the fixed endpoint. Include per-seed counts. Intervals do not account for training variability, curation, multiple comparisons or the shared SFT initialization. Do not use these labels for model selection or another tuning pass.
