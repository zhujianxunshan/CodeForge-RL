# Does the source of a correct answer matter?

[Build data](data.md) · [Study plan](../recipes/codeforge-coder-3b/results/targets/protocol.md) · [3B input counts](../recipes/codeforge-coder-3b/results/targets/data-audit.json) · [Compare trained models](evaluation.md#compare-multiple-training-seeds)

A correct program written after seeing a failure may differ from one written from the problem alone. If you simply mix two datasets, the tasks and number of updates can change too. The following example holds every training task and row position fixed. It uses two representations of the same repair examples as controls.

| SFT file | Input on each matched row | Target on that row |
| --- | --- | --- |
| `repair.jsonl` | Problem, previous code and public feedback | Successful repair |
| `relabel.jsonl` | Problem | Same successful repair |
| `fresh.jsonl` | Problem | Different, verified first answer |

Unmatched rows stay identical. To isolate the source of the program, compare `fresh` with `relabel`. A comparison with `repair` also changes the input and removes edit weighting and copy penalties from the matched positions.

## Build aligned files

Start in a checkout with CodeForge-RL installed. Use a train-only catalog. Prepare a repair-only SFT pool and problem-only preference pairs with the [data builder](data.md). Refresh their labels with [verify-data](verify-data.md). On the same tasks, independently collect at least one set of first answers with `generate` followed by `judge`. Keep each collection in its own file. Use the [isolated judge](judge.md) for any execution. The matching script reads existing verdicts and never executes submissions.

```bash
python examples/match_solution_sources.py \
    --tasks private/train.jsonl \
    --repairs runs/check/verified/sft.jsonl \
    --pairs runs/check/verified/dpo.jsonl \
    --review runs/check/verdicts.jsonl \
    --first runs/base-first.jsonl runs/adapter-first.jsonl \
    --max-ratio 1.4 --out runs/sources
```

The verifier output must include every original error, target and rejected answer. The script checks training split, statement, test fingerprint and public feedback. It rejects a changed historical label. The `--first` files contain judgments for independently generated programs without retry fields or with `repair` set to null. Their provenance is yours to verify. The script cannot establish which prompt originally produced an imported answer.

For each task, the script excludes programs with the same Python syntax tree as a supplied training program. It excludes candidates with conflicting pass and fail verdicts in the first-answer files. For each remaining tree it retains the passing variant with the smallest source digest. It greedily chooses the closest pairs by the ratio of significant Python token counts, breaking ties by position and source digest. A corrected tree and an independent tree can each enter a match at most once per task. The script stops if there are no matches. Syntax trees can differ even when the algorithms are the same.

## Train three independent adapters per seed

Install `.[train]`. The launcher verifies the newly built pools and the reserved preference file against `audit.json`. Use local paths on the training host. Only the three SFT files, their audit, the verified preference file and the base model are needed there. Omit `--tasks` to keep test cases on the judge.

```bash
train_sources() {
    python examples/train_solution_sources.py \
        --model models/Qwen2.5-Coder-3B-Instruct --profile coder-3b --device cuda \
        --data runs/sources --pairs runs/check/verified/dpo.jsonl \
        --seeds 17 29 43 --batch 32 --pair-batch 16 --micro-batch-tokens 2560 \
        --out runs/targets "$@"
}
train_sources --dry-run --check-tokens
train_sources
```

The example runs nine independent SFT → RPO pipelines in sequence. Each starts from the same base, saves the SFT adapter, then continues from that adapter with the same problem-only preference data. Each stage uses its pipeline's training seed. For example, `runs/targets/fresh17/train-sft/adapter` and `runs/targets/fresh17/train-dpo/adapter` are the two checkpoints for fresh targets and seed 17. The DPO trainer implements the RPO loss. It recomputes reference scores separately for each parent.

With the `coder-3b` profile both batch sizes must divide their dataset lengths. Choose suitable batches before starting. For another compatible model, select a [matching profile](training.md#choose-a-model-profile) and adjust the budgets together. Set `--checkpoint-every 20` in the original command to enable [mid-stage recovery](experiments.md#resume-inside-a-training-stage). Repeat the command with `--resume` after interruption. Each fit can also use `--devices` on a single node.

## What the 3B comparison controls

The [development study](../recipes/codeforge-coder-3b/results/targets/protocol.md) used the verified P3 data and 7,112 first attempts on 1,778 training tasks. The new solutions came from the 3B base or an earlier 3B adapter. There were 1,107 passes, 1,073 distinct parsed passing programs and 1,030 candidates after excluding overlaps. We replaced **682 of 1,824 rows on 339 training problems**. The other 1,142 rows kept their repair prompts and targets.

| Input file | Input tokens | Supervised tokens |
| --- | ---: | ---: |
| Repair | 1,008,117 | 240,929 |
| Relabel | 888,916 | 240,929 |
| Fresh | 888,916 | 240,943 |

The last two inputs have identical prompt token sequences. Their answer totals differ by 14 tokens, but individual differences range from −185 to +141 tokens. The mean absolute change was 26.96 tokens. Different lengths can change numerical rounding and micro-batch groups. All nine [SFT fits](../recipes/codeforge-coder-3b/results/targets/sft/training-counts.json) completed 57 updates each. The [recorded histories](../recipes/codeforge-coder-3b/results/targets/sft/history.json) include the loss, learning rate and microbatch count at each update. Together the successful jobs took 1,988 A100 device-seconds, including loading and saving. Each [RPO fit](../recipes/codeforge-coder-3b/results/targets/rpo/training-counts.json) then used the same 1,840 pairs. The nine [RPO histories](../recipes/codeforge-coder-3b/results/targets/rpo/history.json) record 115 updates each, totaling 4,094 A100 device-seconds.

The 18 fits comprise 1,548 optimizer updates and 6,082 A100 device-seconds. This total omits data generation, judging, failed attempts and evaluation. Run the following check from the repository root with standard Python. It verifies parent links, input and token digests, learning-rate schedules, step counts and training time totals against the published records. It cannot independently validate the private training examples or establish correctness on unseen tests.

```bash
python3 -BS recipes/codeforge-coder-3b/verify_targets.py
```

For the GPU study we scheduled each stage separately and reloaded its verified parent. The public launcher places both stages in one experiment directory. The public matching script adds the preference digest to the original audit. Rebuilding with the first-answer input files in reverse order reproduced all three staged training files byte for byte.

Use the [multi-seed comparison](evaluation.md#compare-multiple-training-seeds) twice, once for each stage. Preserve the same tasks, judge, decoding budget and frozen first errors. Report both gains and losses and keep the study separate from any previously locked test comparison.
