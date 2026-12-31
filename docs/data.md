# Building training data from judged attempts

A trajectory links one independent answer to an optional repair. A task can have many trajectories. The builder reads their verdicts and selects different records for each training objective. It never runs submitted programs.

The default builder uses Python lexical tokens for length matching. The [3B research recipe](../recipes/codeforge-coder-3b/data.md) offers a separate selector for previously verified pools with generation token counts, repeated checks and source quotas.

## A worked example

Suppose the task is to double an integer. The model writes `print(int(input()) * 3)` on trial 0. A public check reveals the mistake, and a repair passes. On trial 1 the model solves the task without feedback. The two successful programs can be identical. Their prompts teach different skills.

```python
from codeforge.build import build

task = {"id": "double", "split": "train", "problem": "Read an integer and print twice its value."}
bad = {
    "code": "print(int(input()) * 3)",
    "status": "wrong_answer", "public_ok": False,
    "feedback": "Input 2. Expected 4. Got 6."
}
good = {
    "code": "print(int(input()) * 2)",
    "status": "pass", "public_ok": True, "feedback": ""
}
rows = [
    dict(task, trial=0, first=bad, repair=good),
    dict(task, trial=1, first=good, repair=None),
]
pools = build(rows, max_ratio=1.4, per_task=6)
assert {name: len(pool) for name, pool in pools.items()} == {
    "sft": 2, "dpo": 1, "grpo": 1, "review": 0
}
```

| Pool | Result for this example | Use |
| --- | --- | --- |
| `sft` | Trial 1 supplies a passing first answer. Trial 0 supplies a passing repair conditioned on the faulty program and public feedback. | Learn both prompt types. |
| `dpo` | Trial 1 supplies `target` and trial 0 supplies `rejected`. Both came from the same problem without feedback. | Learn to prefer a passing initial program. |
| `grpo` | Trial 0 supplies a failed program and its public feedback. | Sample fresh repairs during training and score them against training cases. |
| `review` | Empty because the task has a usable solution. | Inspect unresolved tasks before collecting more samples or teacher solutions. |

## How selection works

- **Split separation.** Only training tasks contribute records. Conflicting IDs, problem text shared across splits after whitespace normalization, and duplicate training trial numbers raise errors. Check for translated or near-duplicate problems before collection.
- **Identity.** Within each task, the builder compares Python syntax trees, ignoring comments and formatting. Programs with both passing and failing verdicts are set aside. Invalid or unparseable submissions, programs over 128 KiB and programs over 4,096 significant Python tokens are skipped. The parser bounds limit work on generated sources. Use a Python interpreter that supports the syntax of the generated programs.
- **SFT.** Passing first answers are deduplicated by answer. Successful repairs are deduplicated by the initial failed program. The builder alternates between these pools starting with a first answer, taking remaining examples from either pool when the other runs out.
- **Independent retries.** A second answer marked `retry_strategy=resample` only contributes to evaluation. Its original first answer remains eligible for data selection. This prevents a problem-only answer from being labeled as a feedback-conditioned repair.
- **DPO.** Process passing first answers in trial order. For each, select the closest unused `wrong_answer` first answer on the same task by the ratio of longer to shorter token count. The ratio must be at most `max_ratio` (default 1.4). Ties favor negatives that passed public cases, then earlier trials. Counts use Python's lexical tokens, excluding comments and layout. Model tokenizers can give different lengths. A passing repair alone cannot create a preference pair.
- **GRPO.** Keep distinct public failures with feedback, including cases where the model's original retry failed. A hidden-only failure cannot provide a repair prompt. A public pass followed by a wrong result on a hidden **training** case can still supply a DPO negative. The pair contains only the programs, task and provenance.
- **Review.** Each training task with no eligible passing first answer or repair gets one row with `reason` and a histogram of `first_statuses`. This is a collection queue. It does not trigger an external model call.

Each training record includes `id`, `split`, `problem`, `kind` and the source `trial`. DPO adds `rejected_trial`, `target_tokens` and `rejected_tokens`. The `per_task` cap (default 6) applies separately to SFT, DPO and GRPO. Both SFT kinds share this cap. Keep the original trajectories to audit the selected examples.

## Before using or publishing the data

Use reliable verdicts and only public failure details in the `feedback` field. The builder trusts the judge's labels. It cannot detect a mislabeled result or private data embedded in arbitrary text. Check the [judge settings](judge.md), input provenance, redistribution terms and generated programs before sharing a dataset. A pass means the program satisfied the available tests. Extra test cases can reveal mistakes that the original checks missed.
