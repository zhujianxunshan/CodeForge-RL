# Does the location of a likelihood penalty matter?

We add a penalty to [RPO](https://arxiv.org/abs/2405.16436v3) and compare its location on the accepted program. This is an experimental objective. Results from the main 3B evaluation and the P6 **training** likelihood study are known. We have seen no P6 development verdicts and have not fitted this objective. The 416-question comparison remains locked. These new runs use only training and development data.

## Motivation

A preference margin can improve while the chosen answer becomes less likely. [DPO-Positive](https://arxiv.org/abs/2402.13228v2) penalizes an aggregate decline inside the pair margin. A sum can hide changes at individual positions. [Focused-DPO](https://aclanthology.org/2025.findings-acl.498/) uses matching prefixes and suffixes to identify regions where code variants differ. We keep full-answer DPO and the usual RPO term. We add a one-sided cost **outside** the sigmoid, on multiple short locations in a passing solution. The position control below tests whether using the differences between programs helps beyond adding another penalty.

## Rule

For each verified solution pair, align rejected token IDs to chosen token IDs with Python `difflib.SequenceMatcher`, `autojunk=False`. Use the actual encoded answers including their terminal token. Take the first chosen position of each non-equal block. For a pure deletion use the next chosen token, capped at the last token. Deduplicate and sort the positions. The blocks need not correspond to bugs. In particular, alternative algorithms and harmless renamings also differ.

Let `g[i]` and `g0[i]` be the chosen-token log probabilities under the current model and the frozen SFT parent. Use teacher forcing with the same problem and chosen prefix in both. The loss per pair is

```text
RPO + 0.5 × mean over i in M of max(0, g0[i] − g[i] − 0.1)
```

The tolerance is 0.1 nat per token. It avoids treating tiny numerical differences as evidence of a decline. ReLU has derivative zero at the threshold. Each pair has equal weight irrespective of how many positions it contains. Compare the following masks.

- **edits** uses the positions above.
- **shifted** rotates those positions by half the chosen length, rounded down, with wraparound. It exactly matches the number of terms and can overlap the edit positions.
- **all** uses every chosen position, including the terminal token.
- **RPO** reuses the unmodified [P6 runs](../positive/protocol.md) with zero additional cost. DPO and DPO-Positive from P6 are secondary method references.

## Training and endpoints

Use the same P6 parent `498af847b053a3c7481be17accedf3924e7e7f8c5828b36e0f433975b05f215f` and 1,840 pairs over 458 training problems in file order `ef1990c6db633484273f7e5c1c393f80f95098bfddf4d8e3ed98a9c6d61fff09`. The file hashes are SHA-256. Keep β = 0.1, the RPO chosen weight 0.2 on the pair prompt, learning rate 0.00004, batch 16, 2,560 padded tokens per microbatch, deterministic operations and 115 optimizer steps on one 40 GB A100 per run. Train all three masks with seeds 17, 29 and 43. Log wall time. Same step counts and inputs need not imply identical cost. No tuning on evaluation outcomes.

1. **Primary comparison** is edits minus RPO for final passes after at most one public-feedback retry. **Location check** is edits minus shifted on the same endpoint. Compare edits minus all as a secondary check. Only interpret a location benefit if the first two paired 95% intervals both exclude zero on the positive side. Intervals are descriptive, without multiplicity correction.
2. Evaluate 176 development tasks and 149 fixed errors from the original 3B model. Report first passes, final passes, timeouts, fixed repairs and copies under the P6 budget of one greedy program per prompt, at most 768 generated tokens per call. Report every seed. Keep all policies in the comparison even if they regress. Check distinct passes and timeouts again with one worker, preserving the first verdict.
3. Use 10,000 paired contest bootstrap draws with seed 17, holding all systems and training seeds together. Report percentage-point differences with percentile intervals across the 144 development contests. These are development results only.
4. On the training pairs report mask sizes, overlap with the shifted mask and the fraction of protected tokens with a decline greater than 0.1 nat during the single training epoch. Each observation uses the model immediately before its minibatch update. The control masks cover different token distributions. The training measurement does not establish generalization.
