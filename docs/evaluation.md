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
codeforge evaluate --baseline runs/base.jsonl --input runs/tuned.jsonl --out runs/solving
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

The judge scores the programs again. A timeout, a different error message or a nondeterministic output can change the first verdict. CodeForge withholds the fixed-repair delta if the first records or attempted retry positions differ. Investigate inconsistent verdicts before comparing. A run with no retries has no fixed-repair estimate.

## Denominators

A trial contains one first answer and at most one repair. A pass always requires all public and hidden tests. Invalid trials count in the denominator of first and final success.

| JSON field | Definition |
| --- | --- |
| `first_rate` | Passing first programs divided by all trials |
| `final_rate` | Passing first programs plus successful repairs, divided by all trials |
| `coverage` | Distinct tasks with at least one passing first program divided by all tasks |
| `first_timeout_rate` | First programs timing out on any case divided by all trials |
| `repair_rate` | Successful repairs divided by attempted repairs |
| `repair_task_macro` | Compute the repair rate within each retried task, then average those rates equally |
| `copy_rate` | Repairs identical to their failed first program after trimming surrounding whitespace, divided by attempted repairs |
| `visible_failures` | Number of non-invalid first programs failing public tests |
| `hidden_only_failures` | Number passing all public tests but failing a hidden test |

For example, suppose task A has one successful repair out of one, and task B has no successful repairs out of three. The pooled repair rate is 1/4 (25%). The task average is (1 + 0)/2 (50%). The JSON stores rates as fractions, changes as percentage points and undefined rates as null. The Markdown renders a dash for undefined rates.

## Pairing checks and limits

- Both inputs must contain exactly the same splits, task IDs, problem text and trial numbers. Order can differ. Generated records include `cases_sha256`. A missing or changed fingerprint on just one side is an error. For externally supplied rows without fingerprints on either side, confirm test equality separately.
- Identical first records include code, status, public pass flag and feedback. Fixed repair also requires the same retry mask and at least one attempted repair.
- Equal settings still permit sampling and runtime variation. Match software, hardware and decoding budgets manually. Report multiple seeds for research claims, and keep repeated trials of a problem together when estimating uncertainty.
- The [bundled report](../examples/report.md) uses deliberately chosen programs. The CPU integration test also trains and evaluates on the same synthetic example. Neither estimates generalization.
