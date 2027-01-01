# P10. Does adding an execution failure help when the wrong answer is already known?

We observed more first-answer timeouts for the released 3B than its base on the earlier 416-problem comparison. We have also seen earlier development comparisons and the new training-set counts. We fixed this plan before fitting or scoring any P10 adapter. This is a follow-up on the same **development** split. It cannot change the 416-problem results, choose a published adapter or establish out-of-sample superiority.

## Training inputs

Start from the [broad SFT](../breadth/protocol.md) adapter trained with seed 17, SHA-256 `f7f4e6e3d261ee68ca4aa483127f5febe2933779a1b8e735851abfd924296be2`. All 1,536 reference programs in this pool already appeared in the SFT training data. For each task consider three historical first attempts from the 3B base model and one from a self-trained model. Use their recorded training-case verdicts, the verified reference judgments and 7,024 additional training judgments for conflict detection. A timeout can reflect load as well as code. The join does not re-execute programs.

Apply [`pair-failures`](../../../../docs/paired-negatives.md) at revision `19ea463371de0af9bed8573f800cde3cd5125cfc`. Require a consistent passing reference, a distinct wrong answer and an execution failure. Reject conflicting statuses for any one parsed program, syntax failures and lengths over four times or below one quarter of the reference in significant Python tokens. Prefer timeout over runtime error. Use the closest length ratio and a code digest to break ties within each type. Of 1,536 tasks, 263 lack an eligible wrong answer and another 667 lack an eligible execution failure. Drop the last six after stable ordering for complete batches. Retain one triple for each of **600 training tasks**, with 102 timeouts and 498 runtime errors. The first-answer prompts never include the failed programs or feedback.

- Dual file SHA-256 `131330c2d9673627feba77eca5adeed69f0121d6c361614b1de8963c10695864`.
- Single file SHA-256 `8595e79c19d43c0f1685ce0f5d73044735b01c1a1a1840a67ce48254552ce1d9`. Only the `rejected_alt` field is removed.

## Two losses and three ways of using the same failures

Train DPO and RPO separately with each of three reductions. In both methods the margin is the change in the chosen minus rejected sequence log-probability gap from the starting policy. Write `u_i` for −0.1 times margin `i`. RPO adds 0.2 times the per-token chosen negative log likelihood once per problem.

| Arm | Per-prompt preference term |
| --- | --- |
| Single | `softplus(u_1)` for the wrong answer alone |
| Mean | `(softplus(u_1) + softplus(u_2)) / 2` |
| Joint | `softplus(logsumexp(u_1, u_2) - log(2))` |

The joint term gives the failure with the less favorable margin a larger share of the gradient. The mean and joint terms agree in value and gradient at equal margins. This uses relative policy scores as in [DPO](https://arxiv.org/abs/2305.18290). It does not fit a complete ranking between the two failures. Single versus mean adds response tokens and changes microbatch shapes. Joint versus mean holds the training examples, response tokens and batch shapes fixed.

Run seeds 17, 29 and 43 for each of the six cells. Use all 75 updates per run, a single epoch, batch 8, constant learning rate 0.00004, one 40 GB A100, BF16, deterministic PyTorch, optimizer-shaped reference batches and a microbatch budget of 2,560 padded tokens. Reuse the parent rank-16 query and value LoRA and `coder-3b` profile. Check the precise parent and row digests, encoded tokens, update counts and first loss. Keep all 18 fits. These seeds vary preference training order only.

## Outcomes

The primary contrast is **joint minus mean within RPO in final passes**. Separately report joint minus single against ordinary RPO. Only describe a final-pass improvement over both controls if both paired 95% intervals are above zero. Show the DPO replication and mean minus single as secondary contrasts. Compare RPO and DPO within each reduction for context. Show the frozen SFT parent's single run separately without treating it as three training seeds.

Report first passes and first timeouts, runtime errors, additional passes after a retry, final passes, and repair successes, copies and timeouts on identical base errors. A drop in timeouts alone cannot support a quality claim. Report any decline in first passes or fixed repairs alongside gains. Keep the 176 development problems from 144 source contests, one greedy solution and at most one greedy repair on a public failure, plus 149 fixed base failures. Use the same 768-token limit per generation, three judge workers, three seconds per test and a one-worker follow-up on distinct passes and timeouts. Preserve primary verdicts even when a repeat disagrees.

Use 10,000 contest bootstrap draws with replacement and Python seed 17. Carry all arms and seeds together. Report task-weighted differences in percentage points with 2.5th and 97.5th percentiles. These intervals do not account for model selection, multiple comparisons, variation in the SFT parent or reuse of the development set. Do not add another round of tuning or evaluation on the historical 416 tasks.
