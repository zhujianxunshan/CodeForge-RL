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

## Use public errors in preference pairs

By default, `build-data` compares a correct and an incorrect first answer for one problem. To study whether feedback prevents copying, keep the programs and change only the prompt. Start from the same judged training trajectories.

```bash
for context in first mixed public; do
    codeforge build-data --input runs/collection.jsonl --dpo-context "$context" \
        --out "runs/pairs-$context"
done
```

The `public` setting shows the rejected program and its observed public feedback when the original first attempt got a public wrong answer. The rejected completion is a copy of that program. The preferred code is a passing first answer. This creates a preference against copying, without claiming the preferred program was generated as a repair. `mixed` changes half of the eligible pairs, rounded down overall and balanced within each problem to one example. Hidden-only errors and conflicting observations stay in the first-answer format.

Use [verify-data](verify-data.md) to check imported labels against your own task catalog. If the same problems dominate the dataset, [compare repeats with new problems at a fixed row budget](task-coverage.md). The [preference example](../examples/paired_preferences.py) can compare three prompt assignments or three losses from the same starting LoRA.

## Learn from actual failed edits

Two additional modes keep the same initial positive and original training pairs. They differ only in the rejected completion of an eligible retry. Run both on the same file.

```bash
for neg in copy observed; do
    codeforge build-data --input runs/collection.jsonl --dpo-context "$neg" \
        --out "runs/pairs-$neg"
done
```

A pair qualifies when the original wrong answer failed publicly, got nonempty feedback, and a real feedback-conditioned retry changed the syntax tree and still gave a wrong answer. Both negatives must fit `--max-ratio` relative to the chosen program. The builder skips contradictory outcomes for this conversion. All other pairs retain their original first-answer format.

- `copy` shows the first error and rejects the unchanged program.
- `observed` shows the same prompt and rejects the actual failed retry. A row with `rejected_turn: repair` takes its negative from the repair of `rejected_trial`. The initial failure provides the only feedback, including when the retry failed a hidden check.

Inspect the `dpo` section of `audit.json`. When its `repair` count is zero, these settings yield identical training data. Use `--preference-loss rpo --rpo-anchor problem` on a pool that includes repairs to supervise all chosen answers on the original problem while keeping the failed program in the preference prompt. [Training options](training.md) explain the extra computation.

## Compare first-answer, repair-only and mixed SFT

To check whether the model is specializing in repair, build three datasets from the same scored file. No additional generations, model weights or judge are needed. These commands also work with the hand-written demo.

```bash
codeforge demo --out runs/example
for source in first repair mixed; do
    codeforge build-data --input runs/example/trajectories.jsonl \
        --sft-source "$source" --out "runs/data-$source"
done
cat runs/data-mixed/audit.json
```

On the demo, the three SFT files contain **2 first answers**, **1 repair** and **all 3 examples**, respectively. The DPO, GRPO and review files stay identical. `--sft-source` applies before the per-task cap. A repair-only run can therefore keep several repairs for one problem. `mixed` alternates the available examples and does not promise a 50/50 split.

Inspect `audit.json` before training. It counts the training trials considered, excluded evaluation trials, missing case fingerprints, successful attempts and repairs, rows and tasks per pool, tasks contributing both SFT kinds and preference negatives that failed only on hidden training cases. A task can appear in several pools. A dataset may have zero examples of the requested kind. `review.jsonl` still contains only tasks with no usable solution of either kind. The audit contains counts and selection settings. It cannot establish that a submitted verdict is true.

To compare the three pools with the default profile, train a separate adapter from the **same base** for each. Keep evaluation prompts, failure inputs, decoding budgets and judge settings fixed. Report example counts and optimizer steps. A larger mixed pool may give the model more updates. Match training budgets across variants before attributing a difference to the choice of prompt types. The historical `coder-3b` SFT runs used repair records. The profile also accepts genuine first-answer SFT examples in full optimizer batches.

A [matched-target experiment](../recipes/codeforge-coder-3b/results/targets/protocol.md) asks a more specific question. When the problem-only prompt is identical, does it help to use an answer actually written on the first try? The design fixes the problem, row position and number of updates, then compares a verified correction with a verified first answer. [Build the three aligned pools and run SFT followed by RPO](solution-sources.md).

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
