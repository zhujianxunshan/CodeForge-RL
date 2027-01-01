# Evaluate solving and repair separately

A stronger solver changes the set of problems left for repair. A lower repair rate can simply mean that the remaining failures are harder. Use two comparisons on a held-out split. Choose settings on development data and freeze them before running a final test.

## 1. Start both models from the problem

Use the same model directory, prompt template, tasks, trials, image, time limit and decoding settings in both runs. The adapter is the only intended change in this example.

```bash
MODEL=models/Qwen2.5-Coder-3B-Instruct
TASKS=tasks.jsonl
codeforge run --model "$MODEL" --tasks "$TASKS" --split dev \
    --seed 17 --samples 4 --out runs/base.jsonl
codeforge run --model "$MODEL" --adapter adapters/sft --tasks "$TASKS" --split dev \
    --seed 17 --samples 4 --out runs/tuned.jsonl
codeforge evaluate --baseline runs/base.jsonl --input runs/tuned.jsonl --strict --out runs/solving
```

Look at first success, final success, timeouts and task coverage together. If a gain comes from repeated successes on problems both models already solve, coverage may stay flat. The JSON report lists newly covered and lost task IDs. A regression flag records the direction of a change, regardless of its size.

## 2. Hold the error and feedback fixed

Reuse the baseline run above. The repair command preserves first programs, discards previous repairs when explicitly requested, and asks the adapter for one retry per eligible public failure.

```bash
codeforge repair --model "$MODEL" --adapter adapters/sft --tasks "$TASKS" \
    --input runs/base.jsonl --replace-repairs --seed 17 --out runs/fixed-raw.jsonl
codeforge judge --tasks "$TASKS" --input runs/fixed-raw.jsonl --out runs/fixed.jsonl
codeforge evaluate --baseline runs/base.jsonl --input runs/fixed.jsonl --out runs/repair
```

The judge scores the programs again. A timeout, a changed error message or a nondeterministic program can alter the first verdict. When the retry file has collection metadata, the judge rejects a change to the original feedback. To avoid running the first answers again, use the frozen-verdict workflow below. A run with no retries has no fixed-repair estimate.

### Freeze the original verdicts for a controlled replay

For a strict comparison, start with a trusted file of **first-only judgments** from your own judge. Use it for both repair prompts and scoring. This keeps the original program, visible feedback, and eligibility decision even when a timeout might vary on another run.

```bash
codeforge generate --model "$MODEL" --tasks "$TASKS" --split dev \
    --samples 4 --seed 17 --out runs/first-raw.jsonl
codeforge judge --tasks "$TASKS" --input runs/first-raw.jsonl --out runs/first-scored.jsonl
for name in base tuned; do
    flags=()
    if [ "$name" = tuned ]; then flags=(--adapter adapters/sft); fi
    codeforge repair --model "$MODEL" "${flags[@]}" --tasks "$TASKS" \
        --input runs/first-scored.jsonl --temperature 0 --out "runs/$name-retry.jsonl"
    codeforge judge --tasks "$TASKS" --first-verdicts runs/first-scored.jsonl \
        --input "runs/$name-retry.jsonl" --out "runs/$name-frozen.jsonl"
done
codeforge evaluate --baseline runs/base-frozen.jsonl --input runs/tuned-frozen.jsonl \
    --bootstrap 2000 --out runs/frozen
```

Run the example in Bash. `--first-verdicts` accepts the full output of `repair` or a sparse file containing exactly one `id`, `trial` and raw `repair` string per observable failure. Use an empty string for an invalid retry. Missing, duplicate, surplus, or mismatched records fail validation. The CLI checks case fingerprints and task identity. It trusts the original statuses and does not authenticate external verdict files. Preserve those files with your experiment logs.

### Did fewer copies turn into successful repairs?

A low copy rate can also mean the model replaced one error with another. Compare two repair policies on the same saved first attempts, public feedback and retry positions. Give `evaluate` the two files with those repairs. Both policies must use the `repair` strategy.

```bash
codeforge evaluate --baseline runs/control-fixed.jsonl \
  --input runs/candidate-fixed.jsonl --out runs/copy-review
```

In `report.json`, open `splits.dev.comparison.transitions.repairs` for a development comparison. Each row describes the baseline retry. Columns describe the candidate on that exact trial. The four labels are `copy_failed`, `copy_passed`, `different_failed` and `different_passed`. An equality check trims surrounding whitespace. Each retry counts once, including an invalid completion. The table is omitted when the failure inputs or retry masks differ, or when either policy rewrites or resamples.

Read the `copy_failed` row first. Its `different_passed` cell counts previously repeated failures that a different answer now solves. The `different_failed` cell counts changes that still fail. Inspect `copy_passed` for timing variation or whitespace-sensitive behavior. Use a [judge recheck](#review-first-answer-timeouts) before interpreting these as improvements. This descriptive breakdown does not establish a cause.

## 3. Compare three ways to retry

Use the same model, original failures, token limit and temperature. The baseline from step 1 already contains feedback-conditioned retries. For a policy comparison use the following inputs.

| Strategy | User message on the second attempt |
| --- | --- |
| `repair` | Problem, failed program and its public feedback |
| `rewrite` | Problem and public feedback, with instructions to start over |
| `resample` | Original problem alone |

```bash
codeforge repair --model "$MODEL" --tasks "$TASKS" --input runs/base.jsonl \
    --replace-repairs --strategy resample --seed 17 --out runs/resample-raw.jsonl
codeforge judge --tasks "$TASKS" --input runs/resample-raw.jsonl --out runs/resample.jsonl
codeforge evaluate --baseline runs/base.jsonl --input runs/resample.jsonl \
    --bootstrap 2000 --seed 17 --out runs/strategies
```

Replace `resample` with `rewrite` in the command and output paths for the feedback-only variant. Each retry uses a different seed from the first attempt. The same trial uses the same retry seed across strategies. Choose a nonzero temperature for an independent draw. Greedy decoding of the same prompt often returns the same program. Prompt lengths and actual token counts may differ. A positive final change in the example favors resampling.

The second program stays in the `repair` field for file compatibility. A separate `retry_strategy` field determines how it is counted. `fixed_inputs` checks the shared failures and mask. `fixed_repairs` additionally requires both runs to use `repair`. A rewrite or independent draw counts as a retry and never enters the repair training pool. For the [3B policy study](../recipes/codeforge-coder-3b/retries.md), the GPU runner keeps batch assignments and per-batch seeds fixed across all three strategies.

## Review first-answer timeouts

Check where the timeout occurred. A public timeout can trigger a retry. A timeout after passing every public case is hidden from the model. To test whether concurrent judging could affect the observed failures, run the diagnostic on an isolated judge with the original image already present.

```bash
codeforge recheck --tasks "$TASKS" --run base=runs/base.jsonl \
    --first-only --status timeout --out runs/timeouts
cat runs/timeouts/summary.json
```

This example reruns first answers originally classified as timeouts. The counts separate original timeouts on public cases from those after all public cases passed. Use `--resume` for an interrupted recheck.

To check both **passes and timeouts**, including retries, supply one or more named runs. Preview the number of distinct programs without executing them. Then repeat the command without `--dry-run`.

```bash
codeforge recheck --tasks "$TASKS" --run base=runs/base.jsonl \
    --run tuned=runs/tuned.jsonl --out runs/stability --dry-run
```

The command needs a matching catalog and original judge metadata. All selected stages must use the same pinned image and per-case timeout. It runs a single Docker worker. The raw programs, scored reruns and input manifest stay in a separate private directory. No additional model calls are made.

- `groups` in `summary.json` counts distinct programs by task, case fingerprint and exact source. If the same program originally both passed and timed out, it runs once in the pass group. `pass_timeout_overlap` counts such conflicts.
- `policies` maps the new verdict back to every original observation, so repeated trials still count. `confirmed_final_passes` counts only originally successful trials whose passing program passed again. A timed-out program that now passes never replaces an original verdict or changes retry eligibility.
- Changes can reflect load or nondeterminism. A subset recheck does not measure the success rate of a full new run. See the [development study](../recipes/codeforge-coder-3b/results/dev/README.md) for an example.

### Estimate how much a rerun could change the result

Use `--sensitivity` with the default pair of statuses. For a completed run, add `--resume` with exactly the same inputs to use the saved reruns without new executions.

```bash
codeforge recheck --tasks "$TASKS" --run base=runs/base.jsonl \
    --run tuned=runs/tuned.jsonl --out runs/stability --sensitivity --resume
```

`sensitivity.json` reports **trial counts**. The original score stays fixed. `first_confirmed` and `final_confirmed` require the same program to pass both times. They count the original calls. A second diagnostic substitutes the serial verdicts only for originally passing or timed-out programs. It holds the other outcomes fixed.

If the first answer now passes, no repair is needed. If it fails only on hidden cases, it cannot be repaired. A new public failure or changed error message has no corresponding generated reply. `final_replay_lower` counts those cases as failures and `final_replay_upper` counts them as successes. The difference is `unknown_retries`. These bounds describe missing replies under the recorded rerun, without statistical coverage guarantees. `retry_replay_on_original_inputs` scores the recorded retries while keeping the original inputs. A first-only run reports first-answer counts only.

## Audit passes with additional cases

Use this when more tests become available **after generation**. Leave the original task catalog and judged runs unchanged. Prepare a second task file with the same IDs, statements, evaluation splits and output comparison settings. Keep `public` empty. Put new cases in `hidden`. A subset of the original tasks is fine. The command rejects repeated inputs, including inputs that differ only in whitespace.

```bash
codeforge audit-passes --tasks original.jsonl --extra-tasks additional.jsonl \
    --run base=runs/base.jsonl --run tuned=runs/tuned.jsonl \
    --out runs/additional --dry-run
```

The preview counts eligible attempts and distinct programs with additional cases. It needs the original judge metadata but no Docker installation. To run the actual checks, remove `--dry-run` **on the isolated judge**. The command uses one worker, the original image and the recorded timeout. It tests only earlier passes. Identical source on the same task is checked once across all runs and phases. No new model calls are made. The program receives no public feedback.

Use `--resume` after an interruption or `--first-only` to exclude retries. Keep the output directory private. The saved inputs and verdicts contain programs. `summary.json` has counts by run and phase, including `first`, `repair` and the original two-stage path (`final`). For three trials on one problem the counts can include three passes.

| Field | Interpretation |
| --- | --- |
| `original_passes` | All passes in the original records |
| `audited` and `uncovered` | How many passes had extra tests and how many did not |
| `passed_both` | Original passes that also passed every additional test |
| `failures` | First new failing verdict on covered attempts, by status |
| `retained` | Original passes minus observed new failures, including uncovered passes |

For example, 20 original passes, 8 covered and 2 new failures leave 18 retained. Only 6 of those passed both suites. The other 12 have no extra evidence. Report coverage separately and use [single-worker replay](#estimate-how-much-a-rerun-could-change-the-result) to measure instability on unchanged cases. See the [3B example with additional official tests](../recipes/codeforge-coder-3b/results/external/README.md#extra-official-tests).

## Sampled first answers

Use `--pass-at` when each problem has several independently sampled first answers. For example, after running each model with `--samples 8 --temperature 0.75`, use the following command.

```bash
codeforge evaluate --baseline runs/base.jsonl --input runs/tuned.jsonl \
    --pass-at 1 2 4 8 --strict --bootstrap 2000 --out runs/budgets
```

For each task, `pass@k` estimates the chance that at least one of k first answers passes all tests. With n samples and c passes, the estimate is `1 − choose(n − c, k) / choose(n, k)`, averaged equally over tasks ([Chen et al., 2021, Eq. 1](https://arxiv.org/abs/2107.03374)). For example, one pass among four samples gives 25% at k = 1 and 50% at k = 2. This metric assumes an evaluator can recognize a correct answer. It does not measure whether the model can choose one unaided.

- Ordinary `run` and `generate` commands sample every trial at positive temperature. The [batched 3B recipe](../recipes/codeforge-coder-3b/README.md) starts with a greedy trial at index zero. Its schedule tells CodeForge to exclude that trial. Neither mode uses retries, and an invalid sampled answer counts as a failure.
- Keep each `.meta.json` file. Missing decoding settings, greedy-only generation, incomplete trial grids and budgets above the number of samples are rejected. Recorded settings cannot establish that an external producer actually used independent random draws.
- Results appear in HTML and Markdown and under `splits.SPLIT.sampled_first` in JSON. Paired intervals resample whole tasks. The 3B recipe also provides a separate [contest-level estimator](../recipes/codeforge-coder-3b/summarize.py) for the anonymous contest counts.

## Denominators

A trial contains one first answer and at most one repair. A pass always requires all public and hidden tests. Invalid trials count in the denominator of first and final success.

| JSON field | Definition |
| --- | --- |
| `first_rate` | Passing first programs divided by all trials |
| `final_rate` | Passing first programs plus successful retries, divided by all trials |
| `coverage` | Distinct tasks with at least one passing first program divided by all tasks |
| `final_coverage` | Distinct tasks solved at least once, including successful retries, divided by all tasks |
| `first_timeout_rate` | First programs timing out on any case divided by all trials |
| `repair_rate` | Successful repairs divided by attempted repairs |
| `repair_task_macro` | Compute the repair rate within each retried task, then average those rates equally |
| `retry_rate`, `retry_task_macro` | The same pooled and task-averaged rates including retries from all three strategies |
| `copy_rate` | Retries identical to their failed first program after trimming surrounding whitespace, divided by attempted retries |
| `visible_failures` | Number of non-invalid first programs failing public tests |
| `hidden_only_failures` | Number passing all public tests but failing a hidden test |
| `public_timeouts`, `hidden_timeouts` | First-attempt timeout counts before and after passing the public cases |
| `hidden_only_statuses` | Counts by verdict among the first attempts that failed only on hidden cases |

Every evaluation writes `report.html`, `report.md` and `report.json`. The offline HTML omits programs unless you pass `--include-code`. That option adds a bounded preview of changed repair programs. A diff can contain sensitive text. Review it before sharing. The JSON lists gained and lost task IDs, paired trial transitions and the errors associated with first-answer gains and losses.

For example, suppose task A has one successful repair out of one, and task B has no successful repairs out of three. The pooled repair rate is 1/4 (25%). The task average is (1 + 0)/2 (50%). The JSON stores rates as fractions, changes as percentage points and undefined rates as null. The Markdown renders a dash for undefined rates.

## Optional paired intervals

With `--baseline`, specify `--bootstrap N` for 100 to 10,000 draws. Each draw samples task IDs with replacement and keeps all trials from each selected task together in both runs. First and final rates recompute the pooled denominator on every draw. Coverage counts the sampled tasks. Fixed-input retry intervals sample only the retried tasks and average equally over those tasks. The endpoints are the interpolated 2.5th and 97.5th percentiles of paired differences in percentage points.

The report omits intervals with fewer than two eligible tasks. Estimates from very small or unrepresentative task sets can be unstable. These intervals describe task sampling variation for the observed outputs. They do not capture variability across training seeds.

## Score fixed preference pairs

A larger preference margin can occur even if the model makes the chosen answer less likely. Run `score-pairs` before and after a preference fit to see both sides. This uses the trainer's prompt, answer delimiters, EOS and answer-token mask. There is no generation, training or program execution. The command assumes the labels in the file. Use [verify-data](verify-data.md) separately to recheck training labels.

Start with a local model and a [prepared DPO file](import-data.md#import-labeled-sft-or-preference-data). Match the profile you used for training. Omit `--adapter` on the first command if preference training began from the bare base.

```bash
MODEL=models/Qwen2.5-Coder-3B-Instruct
PAIRS=runs/train/dpo.jsonl
codeforge score-pairs --model "$MODEL" --data "$PAIRS" --adapter adapters/sft \
    --micro-batch-tokens 2560 --out runs/pairs-before
codeforge score-pairs --model "$MODEL" --data "$PAIRS" --adapter adapters/dpo \
    --micro-batch-tokens 2560 --reference runs/pairs-before/scores.json \
    --out runs/pairs-after
```

Use `--dry-run` for a token preview without loading model weights or checking a reference. Every row must have the selected split, `train` by default. Use `--split dev` or `--split test` on a separate file of labeled evaluation pairs. Training still rejects these splits. You can supply `--tasks` locally to check IDs, text and any supplied test fingerprints.

Read `summary.json`. Each score is a mean across individual pairs (`pair_mean`) or an equal-weight mean of per-task averages (`task_mean`). The `change` section measures current minus reference on the same rows.

| Field | Interpretation |
| --- | --- |
| `chosen_per_token`, `rejected_per_token` | Average log probability of the corresponding answer tokens, in nats. Higher means more likely under teacher forcing. |
| `margin_sum` | Chosen log probability sum minus rejected sum. Longer answers generally have more negative sums. |
| `margin_per_token` | Difference of the two answer means. Each answer has its own denominator. |
| `chosen_higher_sum`, `chosen_higher_per_token` | Fraction of strict wins by each definition. Ties count as zero. |
| `change.*.margin_up_chosen_down` | Fraction of **all** pairs where the per-token margin rose and chosen log probability per token fell, with the selected weighting. |

For example, a change in chosen/rejected means from −1/−2 to −1.5/−3 widens the gap from 1 to 1.5 even though both answers became less likely. Use [first attempts and controlled retries](#compare-multiple-training-seeds) to measure behavior on other tasks.

The reference check matches the base weights, input order, token sequences, profile, token limits, device type, dtype and package versions. A checksum detects accidental edits. `scores.json` contains numeric token counts and log probability sums in input order, so treat it as private. The summary does not include prompts or programs. Tiny floating-point changes can flip the sign of a near-tie.

In the [3B scoring example](../recipes/codeforge-coder-3b/results/likelihood/README.md), DPO increased the chosen-minus-rejected gap by 0.06123 per answer token on problem-only prompts. The chosen score fell by 0.04419 and the rejected score fell by 0.10542. The report separates the two changes for four training methods and two prompt types.

## Compare multiple training seeds

Suppose you trained DPO and RPO from the same parent three times. Use one `--pair` for each training seed. Each argument triple gives the training seed, the baseline file and the candidate file, in that order. Each file contains a complete set of judged trajectories with its `.meta.json` sidecar. The example uses local paths to your own results.

```bash
codeforge compare-seeds \
    --pair 17 runs/dpo17/own.jsonl runs/rpo17/own.jsonl \
    --pair 29 runs/dpo29/own.jsonl runs/rpo29/own.jsonl \
    --pair 43 runs/dpo43/own.jsonl runs/rpo43/own.jsonl \
    --fixed 17 runs/dpo17/fixed.jsonl runs/rpo17/fixed.jsonl \
    --fixed 29 runs/dpo29/fixed.jsonl runs/rpo29/fixed.jsonl \
    --fixed 43 runs/dpo43/fixed.jsonl runs/rpo43/fixed.jsonl \
    --groups contests.json --bootstrap 10000 --seed 17 --out runs/dpo-vs-rpo
```

For a simpler run, omit all `--fixed` arguments and `--groups`. Training with a single seed also works. Use `--seed` to set the random seed for resampling.

- **Own trajectories** can be first-only runs or runs with exactly one repair for every eligible public failure. Use the same mode on all sides. Use a single dev or test split. Every task needs the same consecutive trial numbers starting at zero. The command runs strict pairing checks across seeds, including test fingerprints and decoding settings. It requires adapter identity for each stage. Use the same base revision, inference seed and sampling budget throughout.
- **Fixed replays** use a [common set of failed programs](#freeze-the-original-verdicts-for-a-controlled-replay). Supply a complete file per policy, including tasks that received no retry. The frozen solver, first judgments and public feedback must match across all seeds. Each repairer must match its own trajectory's retry adapter. A base file shared by many comparisons can appear more than once. Repeating an identical pair of policies under another seed is rejected. The training seed labels are supplied by the user. Check them against the original training histories.
- **Groups** are optional. A JSON object such as `{"sum":"round1","sort":"round1","maze":"round2"}` assigns one string label to each evaluated task ID. Supply exactly the evaluated IDs. Each draw samples whole groups with replacement, keeping both policies, every trial and all seeds together. Without a map the sampling unit is a task. The map's labels sort lexicographically. Different group orders can give slightly different finite-sample intervals.

The command writes aggregate `report.md` and `report.json` files without task IDs, group labels, paths, code or feedback. Each delta is the candidate rate minus the baseline rate in percentage points. The balanced design makes pooling equivalent to averaging the rates across training seeds. Fixed metrics count eligible attempts. Gained and lost events count paired changes. For timeouts and copies a gain means more occurrences.

The 95% percentile intervals describe variation across tasks or groups with these models fixed. Read the seed-level counts separately to judge training variation. A draw with no eligible fixed failure contributes only to the own-trajectory metrics. JSON includes the number of usable draws. Intervals need two contributing units and at least two usable draws.

In the [3B development comparison](../recipes/codeforge-coder-3b/results/preferences/README.md), RPO gained 15 final solves and lost 13 compared with DPO across 528 seed-task pairs. The net gain of two corresponds to +0.38 points with a paired 95% interval of −1.95 to +2.61. Inspect the [aggregate output](../recipes/codeforge-coder-3b/results/preferences/paired-seeds.json). The recorded intervals use 144 contest groups ordered as in the released matrix. The individual gains and losses require the original trial joins and cannot be inferred from marginal contest counts.

### Does a better repairer help a different solver?

A model can fix more errors made by a bare base and still struggle with the programs that a stronger solver gets wrong. To measure this, run both repairers on two sets of errors. Within each seed, keep the solver's first answers and all public messages identical. For the second set, reuse one frozen base run across seeds. [Replaying the original verdicts](batch-inference.md) keeps timeouts and public failure text fixed.

```bash
codeforge compare-seeds --retry-transfer \
    --pair 17 runs/solver17/self.jsonl runs/solver17/switched.jsonl \
    --fixed 17 runs/base/repair-a17.jsonl runs/base/repair-b17.jsonl \
    --groups contests.json --bootstrap 10000 --seed 17 --out runs/transfer
```

Here the first pair uses solver 17, first with repairer A and then with repairer B. The frozen pair uses the same two repairers in the same order. Repeat both flags for each additional seed. A recorded change in the solver, first program or public feedback within a pair is an error.

The report shows three denominators. `final` uses **all attempts**, `solver_repair` uses only the solver's observable failures, and `fixed` uses the frozen failures. Suppose B adds four solves among 80 solver errors and ten among 100 fixed errors. The repair gains are +5 and +10 percentage points. Their difference, `repair_gain_gap_pp`, is −5 points. The two pools can differ in difficulty, programs and feedback.

Each bootstrap draw keeps both pools together and recomputes their separate denominators. The interval for the difference uses only draws with failures in both pools. Check the number of usable draws, the copy counts and timeouts. The [3B study design](../recipes/codeforge-coder-3b/results/roles/protocol.md) explains how we chose two replacement adapters using development results.

## Pairing checks and limits

Keep each generated file with its `.meta.json` companion. The companion binds the JSONL bytes to decoding settings, the judge image ID, timeout and worker count. A stale companion is an error. The hashes catch accidental edits and do not authenticate the producer. Files from earlier versions remain readable.

New generation records identify the adapter weights and configuration for each stage. An explicit null marks a bare base. When a solver and repairer differ, the report labels the run as a two-stage policy. This works for a single `run` command and for separately generated retries. Adapter changes between models are allowed in controlled comparisons. Older files may lack both identities, so check the original logs before selecting a checkpoint.

Use `evaluate --strict --baseline ...` for controlled comparisons. The `comparison.comparability` field reports one of three outcomes.

| Status | Meaning |
| --- | --- |
| `matched` | Recorded budgets and retry opportunities agree. Differences in retry strategy are labeled separately. |
| `unverified` | Test fingerprints or collection settings are unavailable on both or either side. |
| `mismatch` | A recorded setting changed, one run received an extra chance, or a run skipped some eligible failures. |

Strict comparisons require `matched` on every split. Other comparisons retain descriptive numbers and include warnings. Different numbers of failures are expected when the first solvers differ. Retrying every observable failure in each run gives equal opportunities. For instance, if the very same first answers score 1/2 and an extra retry solves the remaining task, the apparent +50 percentage points cannot be attributed to a change in the model.

- Both inputs must contain exactly the same splits, task IDs, problem text and trial numbers. Order can differ. Generated records include `cases_sha256`. A missing or changed fingerprint on just one side is an error. For externally supplied rows without fingerprints on either side, confirm test equality separately.
- Identical first records include code, status, public pass flag and feedback. Fixed repair also requires the same retry mask and at least one attempted repair.
- Equal settings still permit sampling and runtime variation. Match software, hardware and decoding budgets manually. Report multiple seeds for research claims, and keep repeated trials of a problem together when estimating uncertainty.
- The [bundled report](../examples/report.md) uses deliberately chosen programs. The CPU integration test also trains and evaluates on the same synthetic example. Neither estimates generalization.
