# Preserving first-answer behavior during supervised training

A shorter program that closes its code block may still solve fewer tasks. Start by checking extraction errors, code length and pass counts separately. For a controlled comparison, keep a copy of the original requests and generate each checkpoint's first answers independently.

## Four settings to compare

Use the **same ordered SFT file** in each run. It can contain first answers and repairs. Begin every run on the original local base. A repair record includes the wrong program and feedback. A first-answer record has only the problem and target as model inputs.

```bash
# Use an existing model and an SFT file from import-training or build.
BASE=models/base
DATA=private/sft.jsonl
codeforge train --method sft --model "$BASE" --data "$DATA" --out runs/prefix \
  --sft-loss dft --first-kl 1 --first-kl-tokens 16 --first-kl-mode prefix \
  --lr 1e-5 --batch 8 --micro-batch-tokens 2048 --seed 17 --dry-run
```

Inspect `first_kl.rows_per_epoch`, `positions_per_epoch` and the prompt and response lengths. Remove `--dry-run` to fit the adapter. Set the same [profile](training.md#choose-a-model-profile) for training and generation. To repeat the other settings, use a fresh output directory each time.

| Recipe | SFT options |
| --- | --- |
| Cross-entropy | `--sft-loss ce` |
| Dynamic fine-tuning | `--sft-loss dft` |
| Evenly spaced teacher positions | `--sft-loss dft --first-kl 1 --first-kl-mode uniform` |
| Opening teacher positions | `--sft-loss dft --first-kl 1 --first-kl-mode prefix` |

The equivalent JSON fields on an SFT stage are `sft_loss`, `first_kl`, `first_kl_mode` and `first_kl_tokens`. Leave out `first_kl` and its options for no teacher pass. The defaults remain ordinary cross-entropy with the existing edit and copy settings. A lower learning rate without any new loss is an important control.

## How the loss works

Let `n` be the negative log probability of the target token. Dynamic fine-tuning (DFT) multiplies `n` by the current probability `exp(-n)`, with that multiplier detached from backpropagation. This implements the token weight in [Wu et al., equation 9](https://arxiv.org/html/2508.05629v1#S3.E9). CodeForge retains its existing normalization, optional edit weights and first-divergence copy penalty. Set `--edit-weight 1 --copy-penalty 0` for the plain token objective. We divide the weighted sum by the sum of static edit weights. The dynamic probabilities never enter the denominator.

The optional KL term is a separate experiment inspired by [knowledge distillation](https://arxiv.org/abs/1503.02531) and [Learning without Forgetting](https://arxiv.org/abs/1606.09282). We want the new model to remain close to the base on selected **first-answer** decisions. The base sees the same ground-truth prefix as the student, with LoRA disabled. For each selected position compute the full-vocabulary forward divergence `KL(base || student)` at temperature 1. Average these divergences within the answer, multiply by `first_kl` and add to the supervised term before the existing example scaling. Repair rows retain their ordinary or DFT objective, including any copy penalty. There is no teacher penalty on repairs.

- `prefix` takes up to 16 supervised positions from the start. `uniform` takes the same number evenly across that response, rounding down to integers and including both ends for two or more positions. With one position both take the first. A short answer uses all available positions. The position budget includes any code delimiters and end token scored by the training profile.
- Only a fresh LoRA is supported for this KL term. A resumed optimizer checkpoint restores that same run. The fixed-prompt ablation `--sft-context` uses a separate plain cross-entropy design.
- The frozen pass uses the student microbatch layout, including padding. It runs once for each local microbatch containing a first answer. This costs extra time and memory. An equal number of optimizer steps does not guarantee equal compute.
- The report gives the total reference passes and mean KL across first-answer rows in `training.json`. The history contains per-update `kl_rows`, `kl_positions`, `kl_sum` (sum of row means) and `reference_forwards`. A low value at these positions makes no guarantee about generated programs beyond the teacher-forced path.

For evaluation, use [the same token budget and judge](evaluation.md). Report first passes, final passes after public feedback and repairs on a common pool. Use [generation diagnostics](batch-inference.md#diagnose-missing-programs) to check whether a change in missing programs helps explain the results. A drop in invalid completions is insufficient evidence of a solving gain.
