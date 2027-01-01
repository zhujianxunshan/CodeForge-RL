# Replace negative examples with small, tested edits

[中文](mutations.zh-CN.md) · [Training data](data.md) · [Comparison design](../recipes/codeforge-coder-3b/results/mutations/protocol.md)

If the reference is a short script and every failed solution defines a function, a preference model might learn a shortcut. Try keeping the accepted program and editing one token. For example, changing `x < 3` to `x <= 3` only matters at the boundary. The edited version may still pass every available test. **Only an observed wrong answer can replace a negative.**

## Stage candidates on the judge machine

Start with a private catalog of stdin/stdout tasks, one ordinary preference row per selected training problem and one or more [judged first-answer files](data.md). Each pair has exactly `id`, `split`, `problem`, `cases_sha256`, `kind`, `target` and `rejected`. Use `train` and `first`. Select one row per task before running this step. Keep any other pairs separately.

The evidence must contain an exact pass for the target and an exact wrong answer for the rejected program. Include additional judgment files with repeated `--evidence` flags to detect conflicting results. An alternate whitespace layout with a conflicting outcome on the same parsed program is enough to reject a label.

```bash
stage_edits() {
  codeforge mutate-pairs --tasks train-tasks.jsonl \
    --pairs selected-pairs.jsonl --evidence judged-references.jsonl \
    --evidence judged-model.jsonl --limit 3 "$@"
}
stage_edits --out edits/candidates.jsonl
```

The command parses Python and never executes it. It considers individual comparison operators, addition and subtraction signs, Boolean operators and literals, and small integer literals. It leaves comments, strings and names alone. For each task a stable digest ranks the token positions. The command considers at most 64 positions, removes unparseable edits and skips syntax trees already present in the supplied evidence or this batch for that task. The default is up to three candidates per task. Use the same Python version, inputs and limit in both stages.

## Judge and rebuild

Treat all edited programs as untrusted. Use a [separate disposable judge machine](judge.md) with the tests and a pinned, locally available image. Keep test data off the training host.

```bash
codeforge judge --tasks train-tasks.jsonl --input edits/candidates.jsonl \
  --out edits/verdicts.jsonl --image "$JUDGE_IMAGE" --workers 3 --timeout 3
stage_edits --judged edits/verdicts.jsonl --out edits/pairs.jsonl
```

The join regenerates every proposed edit and matches exact code, trial, task, problem, split and test fingerprint. Missing, extra or repeated judgments stop the join. Among qualified wrong answers the lowest trial number wins. Timeouts, runtime failures, output limits and passing candidates never displace an existing rejection. A task without a qualifying edit keeps its original negative. The output preserves the original number and order of pairs and contains no judge feedback. A batch with no possible edits fails before judging.

Review `changed`, `unchanged`, the distribution of `outcomes` and both file digests. The summary's `execution_verified: false` means the join trusts the supplied verdicts. It does not authenticate their origin. For independent confirmation, [rejudge the rebuilt table](verify-data.md). Use `edits/pairs.jsonl` in a [DPO or RPO stage](training.md) and compare against the original, keeping the parent, seeds and optimizer fixed.

Replacing a negative changes more than program structure. The new error may be easier to distinguish, closer in length or less representative of real model mistakes. Keep first-pass, own-repair and fixed-repair results separate.
