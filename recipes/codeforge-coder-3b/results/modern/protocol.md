# Does the same training recipe transfer to two Qwen3.5 checkpoints?

This is a separate exploratory study on the original 176 development problems. We have seen the earlier 3B and 7B comparisons. For the two models below we have checked tokenization and run two synthetic examples through generation and gradient updates. We have not yet trained on these data or generated any evaluation answers with either model. The 416-question evaluation, its selection rules and the released 3B adapter stay fixed.

## Models and inputs

Use the text component of each checkpoint, without remote model code or quantization.

| Source | Hugging Face revision | File-set digest |
| --- | --- | --- |
| [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | `b17c908720882c86861482a3ba0f16dc2b573933015c9fc60571575d16d1429e` |
| [reaperdoesntknow/Qwen3.5-4B-Coder](https://huggingface.co/reaperdoesntknow/Qwen3.5-4B-Coder) | `12fc5ac9e81e8c59ce1aa9091b4854affbcda7d4` | `a5e8b2808d324e0a8aadf00752d7a04f16bc0fac0af5f809ca7139f7f4236b6a` |

The Coder checkpoint is a community release. The provenance of its prior training data and possible overlap with the evaluation set are unknown. Neither a difference between checkpoints nor a comparison with 3B isolates the effect of model size or training data.

Use [CodeForge at 11e6a84](https://github.com/zhujianxunshan/CodeForge-RL/tree/11e6a84d60bc1a5cf61f33789bbd92ac03e07257) with `qwen35-direct`, a closed thinking block and a prefilled Python fence. Both tokenizers produced identical unpadded token IDs on the first prompts, fixed repairs and training examples. Use each checkpoint's padding token. Keep the same ordered files as the [coverage study](../breadth/protocol.md).

| Training input | Rows | Problems | SHA-256 of ordered file |
| --- | ---: | ---: | --- |
| Broad SFT | 3,360 | 1,542 | `37ee58c4217d7b261eca43edea449807daea783fd9dc04459b89fd329d8df924` |
| Spread preference pairs | 1,840 | 1,278 | `04a26d1532930eb35bb82bb37b9acf68eb00dad30fd932e8417913e4aac264c8` |

## Design

For each checkpoint keep five systems. Evaluate the original model, one SFT adapter and three separate continuations from that same SFT adapter. Use DPO, RPO and RPO with the [edit-position penalty](../edits/protocol.md). No checkpoint selection on development results. Use one seed (17) per fit, one epoch, constant learning rates, AdamW with betas 0.9 and 0.999 and no weight decay. Train q/v LoRA with rank 16, scale parameter 32 and no dropout on the eight full attention layers. This gives 1,835,008 trainable parameters. Run BF16 on one 40 GB A100 per job. Pin PyTorch 2.10.0, Transformers 5.5.4, PEFT 0.19.1 and Flash Linear Attention 0.4.2. Fixed seeds do not guarantee bitwise reproducibility with these kernels.

- SFT uses batches of 32 for 105 updates at 0.0001. Use edit weight 4 and first-divergence copy penalty 0.02 on repair examples.
- Preferences use batches of 16 for 115 updates at 0.00004 and β = 0.1. RPO uses chosen weight 0.2 on the pair prompt. The edit variant adds the same one-sided cost at block starts, with weight 0.5 and tolerance 0.1 nat.
- Set maximum length to 4,096 with a padded token budget of 2,560 per microbatch. A long pair can occupy a microbatch alone. Never truncate training rows. Record failures and any resource-driven batch adjustments.

## Evaluation

Use one greedy first answer, one greedy retry on the first public failure and a separate fixed comparison on the original 149 public errors of the bare 3B model. Hidden-only failures cannot trigger a retry. Use a cap of 768 new tokens per call, at most 32 sequences and 32,768 padded input tokens per batch. The original three-worker judge has a three-second timeout per case. Repeat distinct passes and timeouts with one worker and keep the first verdicts. Report wall time separately.

Report first passes, final passes, fixed repairs, copies of the fixed program and first timeouts. Within each checkpoint compare SFT against the original, DPO against SFT, RPO against DPO, and edits against both DPO and RPO. Also compare the two original checkpoints. Keep all systems and all contrasts. Report paired percentage-point differences for final passes as the main descriptive endpoint, alongside first passes and fixed repairs. Resample all 144 source contests together across systems for 10,000 draws with seed 17. Compute each ratio over eligible decisions per draw and show the 2.5th and 97.5th percentiles. These intervals exclude training-seed uncertainty and have no multiplicity correction. These development comparisons cannot establish a general improvement.
