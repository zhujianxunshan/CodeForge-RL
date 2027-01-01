# Check a training export against executable tests

Use `verify-data` when you inherit prepared SFT, DPO or GRPO examples. A row marked “correct” may have been judged with different tests. This command joins the problem ID, split and exact statement, deduplicates programs across files and runs the current tests again. Only the judge host needs the tests. No model or GPU is required.

## Try the complete workflow

Run from a checkout with the package installed. The dry run reads the inputs and reports the amount of work. The next step executes candidate programs. Use a [dedicated Docker judge](judge.md), pre-pull the trusted image and keep the output directory private.

```bash
codeforge demo --out runs/source
verify_examples() {
    codeforge verify-data --tasks runs/source/tasks.jsonl \
        --sft runs/source/train/sft.jsonl --dpo runs/source/train/dpo.jsonl \
        --grpo runs/source/train/grpo.jsonl --out runs/check "$@"
}
verify_examples --dry-run
verify_examples
cat runs/check/verified/audit.json
```

If interrupted, call `verify_examples --resume` with the same inputs and judge settings. The command checks the ordered programs, input digests, package version, image ID, worker count and timeout before reuse. A dry run does not create a verification directory.

## Which records survive?

| Input | Evidence required |
| --- | --- |
| SFT | The target passes all available tests. |
| Single-negative DPO, including RPO and SimPO | The preferred program passes. The rejected one gets a wrong answer. A timeout, runtime error or pass cannot serve as the rejected answer. |
| [Two failures](paired-negatives.md) with `--paired-negatives` | The target passes, `rejected` gives a wrong answer and `rejected_alt` gives a runtime error or timeout. |
| Any row using a repair prompt | In addition to the requirements above, the broken program must produce a visible wrong answer or runtime error with feedback. |
| GRPO first-answer prompt | There is no answer to label. Only the task join and training split are checked. |

A program can fail hidden tests and serve as a negative first answer. This never supplies hidden feedback. For repair examples the verifier replaces imported feedback with a fresh public observation. It writes only training fields and the current test fingerprint. A supplied fingerprint that disagrees with the catalog stops verification. The audit counts missing historical fingerprints. Passing now cannot prove which tests a previous run used.

The private `programs.jsonl` and `verdicts.jsonl` files contain source code. Share only data you have the right to redistribute. Read the per-pool counts under `verified/audit.json` before training. A filtered pool can be empty. Use the verified files as `data` paths in a [prepared experiment](experiments.md), or run a single stage.

```bash
codeforge train --method sft --model models/base \
    --data runs/check/verified/sft.jsonl --out adapters/verified
```

A single pass is evidence for these tests, limits and interpreter only. For high-stakes labels independently repeat the checks, exclude disagreements and measure coverage on additional cases. Split training and evaluation by task family before building data. Exact IDs alone cannot catch paraphrases.
