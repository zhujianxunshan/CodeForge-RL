# P14. Can first-answer supervision retain the behavior of the 4B base?

This development study follows the [direct Qwen3.5 comparison](../modern/protocol.md). Its design was informed by those models' programs and preliminary first-pass counts. The official 4B model passed 76 of 176 problems before supervised fine-tuning and 8 after. Median extracted program length among nonempty responses fell from 672 to 97 characters. Only 152 of 1,536 first-answer targets in the training set define functions, compared with 1,463 of 1,824 repair targets. These observations motivate the experiment. They do not establish a cause. The alternative explanations include an aggressive learning rate, target style, model capacity, task difficulty and reference errors.

We have verified the code on synthetic examples. No new fit or prediction for the four proposed arms has started. Report every arm. Do not tune using outcomes, replace any previous predictions, select a winner for release or revisit the 416 tasks or the separate TACO holdout.

## Changes to supervision

Use the same Qwen/Qwen3.5-4B text weights at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` with file-set digest `b17c908720882c86861482a3ba0f16dc2b573933015c9fc60571575d16d1429e`. Reuse the original broad SFT file in the same order, SHA-256 `37ee58c4217d7b261eca43edea449807daea783fd9dc04459b89fd329d8df924`, with 3,360 examples from 1,542 problems. Only training inputs and labels reach the trainer. All four fits start on the same clean base, with a new private kernel cache per process on the second runtime.

| Arm | Loss and rate | Control |
| --- | --- | --- |
| Base | Reuse official base | No adaptation |
| SFT | Reuse ordinary SFT at 0.0001 | Previously observed regression |
| Gentle | Ordinary SFT at 0.00001 | Lower rate |
| DFT | Probability-weighted SFT at 0.00001 | [Wu et al., equation 9](https://arxiv.org/html/2508.05629v1#S3.E9) with our normalization, edit weights and copy penalty |
| Uniform | DFT plus first-answer KL at 0.00001 | Uniformly spaced target positions |
| Prefix | DFT plus first-answer KL at 0.00001 | Opening target positions |

Use [the registered implementation](../../../../docs/first-answer-kl.md) at this protocol's commit. DFT uses detached student probabilities on all supervised tokens. Both KL arms add the per-answer mean forward KL from the frozen base to the student with coefficient 1. Only first-answer examples carry this penalty. Compare the same number of teacher-forced positions up to 16 per target under both layouts. Use the entire vocabulary at temperature 1. With fewer than 16 positions, the two masks coincide. Log how many positions differ, the reference compute and the observed divergence. We test the placement of the constraint. The underlying distillation principle is established.

Keep the existing `qwen35-direct` recipe. Training uses one 40 GB A100 per fit, BF16, rank-16 LoRA on query and value projections of full attention, scale parameter 32 and zero dropout. Use seed 17 and one epoch at constant rate with AdamW betas 0.9 and 0.999, no weight decay, batch size 32, 105 updates, maximum length 4,096, microbatch budget 2,560 padded tokens, edit weight 4 and copy penalty 0.02. No truncation. No deterministic operator guarantee. Log any incomplete or restarted jobs separately.

## Evaluation

Retain the same 176 development tasks in 144 contests. Give each checkpoint one greedy first attempt, at most one greedy repair following a public failure, and separate repairs on 149 identical public failures from the 3B base. Use 768 new tokens per request, seeds 71251 and 95171, 32 sequences and 32,768 padded input tokens per batch. Use the original three-worker isolated judge with three seconds per case. Recheck unique passing and timed-out programs from the four new policies with one worker. Reuse the original official controls and their rechecks. Keep primary judgments. Report invalid outputs, program lengths, function definitions, timeouts, fixed copies, first passes, final passes and fixed repairs. No extra retry for an invalid program.

The primary contrast is **Prefix minus Uniform on first passes**. Also report Prefix minus DFT, DFT minus Gentle, Gentle minus SFT and each trained arm minus Base. Use paired gains and losses by task. Sample 144 contests with replacement 10,000 times using Python random seed 17. Keep problems and models together. Use ratios of totals and percentile 95% intervals. An interval above zero supports a gain on this particular comparison. An interval including zero does not establish equivalence. To report that Prefix improved both skills over the original Base, require positive lower bounds against Base on first and fixed pass rates and no observed regression in final passes. Always include the other arms and trade-offs.

This single training seed is exploratory. The reused controls and new fits can differ in runtime placement and numerical behavior. Intervals capture problem sampling only, with no adjustment for multiple comparisons, reuse of development tasks or training randomness.
