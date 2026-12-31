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

## 3. Compare repair with another independent draw

Use the same model and original failures for both policies. The baseline from step 1 already contains feedback-conditioned retries. For the other arm, give the model only the original problem on the same retry positions.

```bash
codeforge repair --model "$MODEL" --tasks "$TASKS" --input runs/base.jsonl \
    --replace-repairs --strategy resample --seed 17 --out runs/resample-raw.jsonl
codeforge judge --tasks "$TASKS" --input runs/resample-raw.jsonl --out runs/resample.jsonl
codeforge evaluate --baseline runs/base.jsonl --input runs/resample.jsonl \
    --bootstrap 2000 --seed 17 --out runs/strategies
```

Each retry uses a different random seed from the first attempt. The same trial uses the same retry seed across strategies. Choose a nonzero temperature for resampling. Both policies have the same number of opportunities and maximum completion length. They can use different prompt lengths and actual token counts. A positive final change here favors resampling.

The second program stays in the `repair` field for file compatibility. A separate `retry_strategy` field determines how it is counted. `fixed_inputs` checks the shared failures and mask. `fixed_repairs` additionally requires both runs to use feedback. The report labels independent draws separately.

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
| `retry_rate`, `retry_task_macro` | The same pooled and task-averaged rates including retries from either strategy |
| `copy_rate` | Retries identical to their failed first program after trimming surrounding whitespace, divided by attempted retries |
| `visible_failures` | Number of non-invalid first programs failing public tests |
| `hidden_only_failures` | Number passing all public tests but failing a hidden test |

For example, suppose task A has one successful repair out of one, and task B has no successful repairs out of three. The pooled repair rate is 1/4 (25%). The task average is (1 + 0)/2 (50%). The JSON stores rates as fractions, changes as percentage points and undefined rates as null. The Markdown renders a dash for undefined rates.

## Optional paired intervals

With `--baseline`, specify `--bootstrap N` for 100 to 10,000 draws. Each draw samples task IDs with replacement and keeps all trials from each selected task together in both runs. First and final rates recompute the pooled denominator on every draw. Coverage counts the sampled tasks. Fixed-input retry intervals sample only the retried tasks and average equally over those tasks. The endpoints are the interpolated 2.5th and 97.5th percentiles of paired differences in percentage points.

The report omits intervals with fewer than two eligible tasks. Estimates from very small or unrepresentative task sets can be unstable. These intervals describe task sampling variation for the observed outputs. They do not capture variability across training seeds.

## Pairing checks and limits

Keep each generated file with its `.meta.json` companion. The companion binds the JSONL bytes to decoding settings, the judge image ID, timeout and worker count. A stale companion is an error. The hashes catch accidental edits and do not authenticate the producer. Files from earlier versions remain readable.

Use `evaluate --strict --baseline ...` for controlled comparisons. The `comparison.comparability` field reports one of three outcomes.

| Status | Meaning |
| --- | --- |
| `matched` | Recorded settings and retry opportunities agree. A repair vs. resampling contrast is labeled separately. |
| `unverified` | Test fingerprints or collection settings are unavailable on both or either side. |
| `mismatch` | A recorded setting changed, one run received an extra chance, or a run skipped some eligible failures. |

Strict comparisons require `matched` on every split. Other comparisons retain descriptive numbers and include warnings. Different numbers of failures are expected when the first solvers differ. Retrying every observable failure in each run gives equal opportunities. For instance, if the very same first answers score 1/2 and an extra retry solves the remaining task, the apparent +50 percentage points cannot be attributed to a change in the model.

- Both inputs must contain exactly the same splits, task IDs, problem text and trial numbers. Order can differ. Generated records include `cases_sha256`. A missing or changed fingerprint on just one side is an error. For externally supplied rows without fingerprints on either side, confirm test equality separately.
- Identical first records include code, status, public pass flag and feedback. Fixed repair also requires the same retry mask and at least one attempted repair.
- Equal settings still permit sampling and runtime variation. Match software, hardware and decoding budgets manually. Report multiple seeds for research claims, and keep repeated trials of a problem together when estimating uncertainty.
- The [bundled report](../examples/report.md) uses deliberately chosen programs. The CPU integration test also trains and evaluates on the same synthetic example. Neither estimates generalization.
