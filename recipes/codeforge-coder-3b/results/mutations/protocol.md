# P13. Does the source of an incorrect program change what the model learns?

This follow-up uses the same **development** set. We have seen earlier 3B and 7B results, the P7 SFT results and partial P7 RPO results including its first attempts. We also know the P12 training and test counts. We have not run any proposed edits on training tests or fitted models for this study. This plan cannot change the other studies, the independent evaluation, or the released weights.

## Motivation and alternatives

[CodeDPO](https://aclanthology.org/2025.acl-long.771/) uses generated and verified programs to form preferences. [BugLab](https://arxiv.org/abs/2105.12787) learns to generate synthetic errors for training. [Focused-DPO](https://aclanthology.org/2025.findings-acl.498/) targets error-prone locations in the optimization. Here we change the source of a wrong answer while keeping the question, accepted answer, loss and optimizer fixed within each comparison. This is a data experiment. We have not replicated the training corpora or scores of those papers.

In [P7](../breadth/protocol.md) the 820 added comparisons use a passing archived reference and a wrong first attempt from a model. A Python function definition occurs in only the rejected program on 701 pairs and only the chosen one on a single pair. Among the original 1,840 comparisons, those counts are 198 and 218. The structural signal is measured with `ast.FunctionDef` or `ast.AsyncFunctionDef` anywhere in the parsed file. It could provide a shortcut. Other explanations include negative length, difficulty, source, proof of failure, local edit distance, positive style and token budget. This design cannot isolate any one of these explanations.

## Data intervention

Use the P7 training catalog (`8dcc9831c06ef8d90603791f880fa9ccc045cf85fabb1d1504ffe67b9517712a`) and its verified reference judgments (`2b4210829b85832eaf97679e909f3ad1615abd1e2dfc588876cbe26082e63d80`). Preserve the ordered 1,840 rows of Spread (`04a26d1532930eb35bb82bb37b9acf68eb00dad30fd932e8417913e4aac264c8`). Exactly 820 positions differ from the P6 table (`ef1990c6db633484273f7e5c1c393f80f95098bfddf4d8e3ed98a9c6d61fff09`). Each added task has one such position. Both versions of Spread contain 1,278 distinct tasks.

1. Apply [mutate-pairs](../../../../docs/mutations.md) from the commit of this protocol only at those 820 positions, in file order. Require agreement with the P7 archive review, reference judgments, three bare model attempts and one earlier adapter attempt. Exclude syntax trees already seen on the task. Propose at most three single-token changes per reference in deterministic digest order with Python 3.12. Record the candidate manifest before judging.
2. Run the proposals only on the original training tests, using an isolated judge with three workers and a three-second limit per case. A changed program can still pass. Keep the first proposed program in trial order with a `wrong_answer` verdict. Reject timeouts, output limits, invalid programs and execution errors. If none qualifies keep the original rejected program. Require at least 200 replacements to proceed with training. Do not mine more attempts after observing outcomes.
3. Require the same task, prompt, chosen program and position in every pair across arms. Confirm the target tokens and accepted prompt tokens match. Report replacement coverage, all candidate verdicts, function definition asymmetry, program lengths, token counts and time. Lock the inputs before fitting. Tests, feedback and verdict labels stay off model hosts.

## Training arms

Use the [P6](../positive/protocol.md) Qwen2.5-Coder-3B-Instruct repair SFT parent at seed 17, weights `498af847b053a3c7481be17accedf3924e7e7f8c5828b36e0f433975b05f215f`. Avoid using the P7 SFT parent because it already saw the added answers. Apply the P6 trainer at `ae5ececcffef1def4cd7431bbc5417bdc54f36f4`. Fit DPO and RPO separately on each of these two versions, paired across seeds 17, 29 and 43. This gives 12 new fits.

- **Observed** uses the original model errors in Spread.
- **Edited** substitutes test-confirmed local errors wherever available.
- **Original** reuses the six P6 DPO and RPO runs on 458 tasks with the same parent, number of pairs, training setup and seeds. Comparing against Original also changes questions, positive programs and task repetition. This is a practical reference, separate from the controlled intervention.

Use one 40 GB A100 per fit, deterministic training operators, `coder-3b` format, rank-16 query/value LoRA, one epoch, batch 16, 115 optimizer updates, constant learning rate 0.00004, zero weight decay, β = 0.1 and a budget of 2,560 padded tokens per microbatch. RPO adds the accepted mean-token negative log likelihood with weight 0.2. Never truncate a program. Do not tune the method or select a checkpoint using scores.

## Evaluation and decision rule

Reuse 176 development problems in 144 contests. Use one greedy attempt, at most one greedy repair triggered by public feedback and a separate fixed panel of 149 identical base errors. Use 768 new tokens per call, at most 48 sequences and 60,000 padded input tokens, seeds 71251 and 95171, three judge workers and three seconds per case. Recheck distinct passes and timeouts with one worker. Keep the initial judgments. Reuse the P6 fixed, first and own records. Include all outcomes and regressions. Report first and final passes, fixed repairs and copies, first timeouts, changes in exact per-task passes and frequency of parseable first attempts with function definitions. An empty or invalid output stays in the denominator.

The primary endpoint is **Edited minus Observed in first-answer pass rate under RPO**. Report final and fixed contrasts, the DPO comparison and both methods against Original. For each objective resample 144 contests with replacement 10,000 times with seed 17, pairing all arms and averaging the three seeds within each task. Use ratios of totals and percentile 95% intervals. Intervals exclude training variability and do not adjust for multiple comparisons. A positive lower limit supports a gain on the named development contrast. A higher point estimate alone is inconclusive. To describe improvement over both RPO controls require both first-answer intervals strictly above zero and no observed loss in final or fixed success against either. Always report trade-offs. No result establishes a new state of the art.
