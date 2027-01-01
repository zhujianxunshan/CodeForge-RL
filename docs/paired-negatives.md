# Train on two kinds of failure per problem

[中文](paired-negatives.zh-CN.md) · [Training](training.md) · [Verify labels](verify-data.md)

A fast wrong answer and a program that times out can both fail the same task. Keep one of each alongside a passing program. Compare the usual mean of two preference losses against a joint loss that puts more weight on the failure still competing with the solution.

Try the entire training path on CPU after `python -m pip install '.[train]'` from the repository root.

```bash
sh examples/check_failure_pairs.sh runs/two-errors
```

This builds a tiny local model and uses three hand-labeled programs. It checks that both runs see identical tokens. It never executes the programs or measures coding ability.

## Build the training file

Start with [judged first answers](data.md) on a training split. Supply one reference per problem and one or more files of attempts. Each row must carry the fingerprint of the exact tests used. You can repeat `--audit` to veto inconsistent labels using other judgments without drawing examples from them.

```bash
codeforge pair-failures --tasks train-tasks.jsonl \
  --references judged-references.jsonl \
  --attempts judged-base.jsonl --attempts judged-student.jsonl \
  --max-ratio 4 --multiple-of 8 --out private/triples.jsonl
```

The command matches task IDs, statements, splits and case fingerprints. It discards unparseable or empty Python programs and conflicting verdicts for the same syntax tree on a task. Each row contains a passing `target`, a `wrong_answer` in `rejected` and a `timeout` in `rejected_alt`, falling back to `runtime_error` when no eligible timeout exists. Each failure must be within the chosen length ratio of the target in significant Python tokens. Within a type, the closest ratio wins, then the code digest breaks ties. Sorting by task and case digest before trimming to complete batches makes the join independent of file order. The training file excludes test cases and feedback.

For an existing flat table use [`import-training --method dpo`](import-data.md) and map `rejected_alt`. Include it on every row. Both negatives must differ from the chosen answer and each other. With repair rows all three answers share the same failure prompt. The standard pair scorer expects a single rejected answer.

The join and import commands trust the recorded labels. For new data rejudge on a [dedicated isolated machine](judge.md) before fitting. Timeouts depend on machine load. Repeat suspicious failures and drop unstable labels. Check remaining batch sizes after filtering.

```bash
codeforge verify-data --tasks train-tasks.jsonl --paired-negatives \
  --dpo private/triples.jsonl --out private/check
```

## Compare reductions

On the training machine use the same model, adapter if applicable, data, order and optimizer settings for each run. Copy only the verified training file. In a JSON experiment set `paired_negatives` on a `dpo` stage with prepared data.

```bash
for mode in mean joint; do
  codeforge train --method dpo --preference-loss rpo --rpo-alpha 0.2 \
    --model "$MODEL" --adapter "$SFT" --device cuda --beta 0.1 \
    --data private/check/verified/dpo.jsonl --paired-negatives "$mode" \
    --epochs 1 --batch 8 --micro-batch-tokens 2560 --seed 17 \
    --reference-batching optimizer --lr 4e-5 --out "runs/rpo-$mode"
done
```

Omit `--adapter` to start from the base model. For ordinary DPO use `--preference-loss dpo` and omit `--rpo-alpha`. Optimizer-shaped reference batches require one epoch. Both objectives share the chosen forward pass. Batch size counts prompts. The microbatch planner accounts for three responses per prompt. A single oversized row runs alone. Token guards, problem-only RPO anchors, DPOP and SimPO do not support this option.

Let `m_i` be the chosen minus rejected sequence log-probability gap under the current policy, minus the same gap under the frozen starting policy. Define `u_i = -β m_i`.

| Mode | Loss per prompt before the optional RPO term |
| --- | --- |
| `mean` | `(softplus(u_1) + softplus(u_2)) / 2` |
| `joint` | `softplus(logsumexp(u_1, u_2) - log(2))` |

When both margins are equal, the values and gradients match. Otherwise the ratio of the two joint gradient magnitudes is `exp(u_1 - u_2)`. The normalization keeps the initial loss at `log(2)` when the two margins start at zero. RPO adds the chosen per-token negative log likelihood once per prompt, multiplied by `rpo_alpha`. Neither reduction ranks the two failures against each other. This is an experimental variation related to [DPO's multi-response derivation](https://arxiv.org/abs/2305.18290), with no assumption of better execution results.

Evaluate first passes, timeouts, additional passes after one retry and repairs on a fixed pool of failures. A timeout decrease can coincide with more wrong answers. Requiring both types of failure also changes which problems qualify. Compare the reductions on identical triples before drawing conclusions about the objective.
