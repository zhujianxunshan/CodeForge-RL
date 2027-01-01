# Repeating the token penalty study with matched reference batches

This is a numerical sensitivity study on the same **development** problems. We observed a first-update discrepancy in the [original token experiment](../edits/protocol.md). At the time of writing we have seen the P6 training diagnostics and P8 training traces, but no development judgments for P6 or P8. We have also seen earlier 3B and 7B studies. We leave those protocols, the 416-question evaluation and the adapter release decision unchanged.

## Observation before the follow-up

We compared two ways of scoring an unchanged SFT parent in BF16. One caches the reference by length over the full table. The other repeats the optimizer's row order, padding and microbatches before the first update. Both were compared with the same gradient-enabled forward pass, with no backward pass or optimizer update.

| Positions | Global cache above 0.1 nat | Matched cache above 0.1 nat |
| --- | ---: | ---: |
| Edit block starts | 615 / 72,201 | 0 / 72,201 |
| Half-length rotation | 184 / 72,201 | 0 / 72,201 |
| All chosen tokens | 1,759 / 636,042 | 0 / 636,042 |

The three shuffles reuse the same examples. The counts overlap across masks. These are numerical differences observed on this setup. They cannot be subtracted from post-update counts. The comparison tests whether the original conclusions depend on this implementation detail.

## Design fixed before training

Use `--reference-batching optimizer` for **every** arm. The SFT parent, inputs, loss definitions and settings match [P8](../edits/protocol.md). Parent SHA-256 is `498af847b053a3c7481be17accedf3924e7e7f8c5828b36e0f433975b05f215f`. The ordered file of 1,840 first-answer preferences over 458 training problems has SHA-256 `ef1990c6db633484273f7e5c1c393f80f95098bfddf4d8e3ed98a9c6d61fff09`. Use one 40 GB A100 per training job, BF16, deterministic PyTorch, 2,560 padded tokens per microbatch, β = 0.1, chosen coefficient 0.2, batch 16 and a constant learning rate of 0.00004. Use all 115 updates for each of seeds 17, 29 and 43.

- RPO has no extra cost.
- Edits adds half the within-pair mean of the excess decrease above 0.1 nat at the chosen answer's edit block starts.
- Shifted adds the same cost at positions rotated by half the chosen length.

Check the first-update loss and active counts before interpreting outcomes. Document any disagreement. Log wall times separately. Retain all nine runs. Equal training budgets do not guarantee identical wall time.

## Evaluation

As in P8, the main comparison is edits minus RPO in final passes. Compare edits minus shifted for the location question. Only interpret a positive location effect if both paired 95% intervals are entirely positive. Report the third contrast as context. A comparison with the original cache uses the original P6 RPO and P8 edits and shifted results. Never select a checkpoint from this table.

Use 176 development problems in 144 source contests, one greedy program and one retry on a public failure. Separately repair the 149 fixed failures of the original 3B. Keep the same 768-token cap and three-worker isolated judge with three seconds per case. Recheck each distinct pass and timeout with one worker. Retain the original verdicts and show any changes. Include first passes, first timeouts, fixed repairs and copies. Resample whole contests together across arms and seeds for 10,000 draws with seed 17. Report percentile intervals at 2.5% and 97.5% without multiplicity correction. This is a sensitivity analysis on a reused development set.
