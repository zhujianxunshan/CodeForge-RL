# Rehearse solutions while learning from preferences

[中文](rpo-replay.zh-CN.md) · [Training options](training.md) · [TACO example](taco-training.md)

From a checkout with the training extra, run `sh examples/check_replay.sh` for an offline CPU check with synthetic data. The script fits three tiny adapters and checks the preference token digest and optimizer steps.

When a difficult problem generates many failures, it can appear in many preference pairs. Ordinary RPO gives the chosen solution another supervised update each time. CodeForge can keep every comparison and move some of that supervision to other problems.

## Two training tables

Supply a preference file and a separate [SFT file](training.md#train-on-your-data) with exactly the same number of records. A row in the SFT file is an independent example. **Its prompt belongs to its own answer.** The trainer joins rows by position before shuffling them together. Do not shuffle the two files separately.

```bash
codeforge train --method dpo --preference-loss rpo --rpo-alpha 0.2 \
  --data private/pairs.jsonl --rpo-replay private/replay.jsonl \
  --model models/base --adapter adapters/sft --device cuda \
  --batch 16 --micro-batch-tokens 2560 --out adapters/replayed --dry-run
```

Remove `--dry-run` to train. For a prepared experiment set `"rpo_replay": "private/replay.jsonl"` in the DPO stage and choose `"preference_loss": "rpo"`. Relative paths resolve beside the config. This mode needs prepared data because it aligns rows before training. Both tables must use `split=train`. If you pass `--tasks`, include the replay tasks in the training catalog. The same ID must always identify the same prompt and case fingerprint. Inspect data overlap separately to catch duplicated statements under different IDs.

- Both `kind=first` and `kind=repair` are supported. Repair rows need `code` and public `feedback`. The auxiliary term uses ordinary answer likelihood with no copy penalty or edit weights. Keep rejected programs out of the replay table.
- `--rpo-replay` replaces the supervised term, so omit `--rpo-anchor` and `--rpo-token-guard`. Use a positive `--rpo-alpha`. Paired negatives also work. There is one supervised example per preference row, including rows with two negatives.
- Token previews include `extra_prefix` and `extra_target`. An extra forward pass costs time and memory. `--micro-batch-tokens` controls grouping, and one long example can still exceed this budget. Both tables affect the experiment fingerprint. `training.json` records the paired token digest, replay counts and digests, plus separate replay token totals.

## An equal-count comparison

Use the [allocation example](../examples/replay_coverage.py) for **problem-only** pairs and verified solutions from new training tasks. Give each external task one answer. Check the two pools for near duplicates and hold out evaluation data first. This example does no judging.

```bash
python examples/replay_coverage.py \
  --pairs private/pairs.jsonl --solutions private/verified/sft.jsonl \
  --seed 17 --out private/allocations
```

With `N` preference pairs from `U` different problems, the example selects up to `N − U` new answers. It writes three aligned SFT tables and an `allocation.json` report. Keep the same pair file, optimizer configuration, parent and seed when switching replay tables.

| Replay file | Supervised update at each slot | Purpose |
| --- | --- | --- |
| `same.jsonl` | Original chosen answer with its original prompt | Measure the effect of a separate forward pass |
| `random.jsonl` | Replace a fixed number of positions sampled across all rows | Control for the number and identity of new solutions |
| `coverage.jsonl` | Reserve one original solution per problem before replacing repeats | Retain every original task while increasing coverage |

The two replacement arms insert the very same solutions in the same relative order. The old examples they displace can differ in content, difficulty and length. Equal counts do not guarantee equal token totals. Use ordinary RPO without `--rpo-replay` as another control. Its chosen forward is shared, so even `same.jsonl` can produce numerical differences.

## Objective

For each preference row `i`, let `m_i` be the chosen-minus-rejected answer log probability **sum**, minus the corresponding sum difference under the frozen parent. Let `h_i` be the **mean** answer token log probability for the aligned supervised record, including the end token. Compute `softplus(−β m_i) − α h_i` and average over the optimizer batch. With two rejected programs, the [selected reduction](paired-negatives.md) replaces only the first term. The replay prompt and target never enter the preference margin or frozen reference.

[Liu et al., equation 4.5](https://arxiv.org/abs/2405.16436v3) separate imitation and preference terms. Here we explicitly control which verified code examples contribute to imitation. The allocation is an experimental data choice. Evaluate first answers, final passes and repairs of identical failures before deciding whether it helps.
