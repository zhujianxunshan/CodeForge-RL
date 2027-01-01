# Import a local programming dataset

`codeforge import-data` creates a private task catalog for [collection](collection.md) or a [live experiment](experiments.md). It works offline, reads files you supply and never executes submissions. Each task needs a problem statement, a stable ID, a split and separate public and hidden stdin/stdout checks. Keep the local catalog private because it contains the expected answers.

Working with [TACO training shards](taco-training.md)? The example filters references, protects existing contests and separates local screening from isolated execution.

## Try the example

Run from a source checkout after installing CodeForge. These four original tasks demonstrate the format. They are too small for meaningful training or benchmarking.

```bash
codeforge init study --live
codeforge import-data --input examples/import-data/problems.json \
    --mapping examples/import-data/mapping.json --out study/tasks.jsonl
codeforge validate --tasks study/tasks.jsonl
```

Expect two training tasks, one dev task and one test task, with four public and eight hidden cases in total. The [mapping](../examples/import-data/mapping.json) extracts nested fields from [these tasks](../examples/import-data/problems.json) and converts `validation` to `dev`. Replace the examples with your own data in a new directory. Put a compatible local model in `study/models/base` and run `codeforge experiment --config study/experiment.json --dry-run` to inspect the plan.

## Import labeled SFT or preference data

If you already have problems and labeled answers, you can prepare both stages without a test catalog or a model. This command maps fields. It never runs the submitted programs. **Only train on labels you trust.** If your files include tests, use the optional join and [check the labels](verify-data.md) before training.

For an installed wheel, `codeforge init fit --prepared` creates `fit/experiment.json`, a starter `fit/training-map.json` and empty `private/` and `models/` directories. It does not download weights or copy your dataset. You can use a labeled file directly with the steps below.

Here is a small [example](../examples/import-data/preferences.json) with `question`, `chosen` and `rejected` columns. Its [mapping](../examples/import-data/training-map.json) is `{"problem": "question", "target": "chosen"}`. Use the chosen column for SFT and both answers for DPO. These two tasks illustrate the format.

```bash
codeforge init fit --prepared
PAIRS=examples/import-data/preferences.json
for method in sft dpo; do
    codeforge import-training --method "$method" --input "$PAIRS" \
        --mapping fit/training-map.json --out "fit/private/$method.jsonl"
done
```

Use the sample path from a source checkout or set `PAIRS` to your own file. Edit `fit/training-map.json` to match its columns **before** importing. Existing CodeForge SFT and DPO files can go straight into `fit/private/` with those names. For only one stage, use [`codeforge train`](training.md#train-on-your-data) and omit `--tasks` if you have no catalog.

Put a compatible local base under `fit/models/base` and install the [training dependencies](training.md). The [generated configuration](../examples/experiments/generic.json) assumes a CUDA device and a tokenizer with a chat template. For a plain language model, set `"profile": "plain"` in `fit/experiment.json`. Set `"device": "cpu"` for a small CPU trial.

```bash
codeforge experiment --config fit/experiment.json --until train --dry-run --check-tokens
```

This validates both files and [tokenizes every stage](training.md#check-token-lengths-before-loading-weights). Expect `train/sft` followed by `train/dpo` and a `token_budgets` entry for each stage. Omit `--check-tokens` for a plan with coverage counts and model file hashes using just the core package. On your full training set, remove both `--dry-run` and `--check-tokens` to fit the two adapters. Add `--resume` to continue an interrupted experiment with unchanged inputs. For a task catalog that still needs sampling and judging, start with [`init --live`](experiments.md#start-from-a-task-catalog).

### Training columns

- Supply JSON arrays, JSONL, CSV or Parquet. Repeat `--input` for shards. Mapping keys are the column names below. Values are source paths such as `response.chosen`. Unmapped names default to themselves. Other fields are dropped.
- Supply a `problem` statement and a `target` containing a raw Python program or one complete Python code block. DPO also needs a different `rejected` program. CodeForge adds its own prompt. For message arrays, use the [chat importer](#import-single-turn-chats). If your only solution field is named `code`, map `target` to `code`.
- Each `split` must be `train`. For an already isolated training file with no split column, explicitly pass `--assume-train`. It cannot override an existing dev or test label. Supply a stable string or integer `id` to match your catalog. If the field is absent, the importer derives an ID from the exact statement text.
- Use `kind: first` for direct solutions or `kind: repair` for corrections. Repairs require the failed `code` and nonempty, **public** `feedback`. When `kind` is absent the importer infers a repair from nonempty feedback. Review feedback for hidden material before sharing records with a trainer.
- `--tasks study/tasks.jsonl` checks the training identity and attaches the test fingerprint. `catalog_checked` records this join. `execution_verified` stays false until you separately verify programs. With no tests, CodeForge cannot verify correctness, split provenance or public feedback.
- The importer counts exact duplicate normalized records once, rejects contradictory DPO labels for the same task and checks for identical answers after removing fences. It keeps each output private and refuses to overwrite a file. The experiment [coverage summary](experiments.md#check-what-supervision-each-stage-adds) flags exact same-task targets used as rejections across stages. Review differences in whitespace, task identity and test coverage separately.

We converted the [cross-model training inputs](../recipes/codeforge-coder-3b/results/generic/README.md) to each supported source format with nested field names and fenced target programs. Importing with the original task catalog restored all 61 SFT rows and 27 preference pairs byte for byte in each format.

### Import single-turn chats

Use `--chat` for a user problem with an assistant solution or for a pair of comparable assistant answers. The [chat example](../examples/import-data/chat-pairs.json) expresses the [same two problems](../examples/import-data/preferences.json) with an explicit prompt in one row and a shared user message in the other. From the source checkout, use a new `chat-fit` directory for the outputs.

```bash
codeforge init chat-fit --prepared
for method in sft dpo; do
    codeforge import-training --chat --method "$method" \
        --input examples/import-data/chat-pairs.json \
        --out "chat-fit/private/$method.jsonl"
done
```

Both files should contain two first-answer records. After placing your local model under `chat-fit/models/base`, run `codeforge experiment --config chat-fit/experiment.json --dry-run --until train`. On your own dataset, choose a supported layout.

| Fields | Message roles in order | Methods |
| --- | --- | --- |
| `messages` | user, assistant | SFT |
| `prompt` and `completion` | user in the prompt, assistant in the completion | SFT |
| `prompt`, `chosen` and `rejected` | user in the prompt, one assistant per answer | SFT or DPO |
| `chosen` and `rejected` | user, assistant on both sides, with identical user text | SFT or DPO |

Every field in this table holds an array, even for a single message. Each message must have only `role` and a nonempty text `content`. In CSV encode the arrays as JSON. Map nonstandard column names with `--mapping`, for instance `{"id":"task_id","messages":"data.dialogue"}`. Omit the default flat mapping from `init --prepared` when using these layouts.

SFT keeps the chosen side of a pair. The importer treats the complete user text as the problem statement and expects raw Python or one fenced Python block from the assistant. Training and inference rebuild prompts using the model profile. System messages, tool calls, multimodal content and multi-turn histories cannot be represented here. For feedback-based repairs use the explicit `code` and `feedback` columns above. The same training split and optional catalog checks apply.

We encoded 61 first-answer SFT rows and 27 preference pairs as the four layouts above. Importing JSON, JSONL, CSV and Parquet with the task catalog reproduced the original training files byte for byte in all 16 checks.

## Reserve source groups before training

Use `codeforge split-tasks` when you have one **unused** catalog marked `train` and need a held-out split. Existing development and test assignments are rejected. Keep official dataset splits intact. Use the exact IDs emitted by the importer. Each task needs one entry in a local JSON object, for example `{"a": "round-1", "b": "round-1", "c": "round-2", "d": "round-3"}`. A nested object with a `group` field, such as the TACO recipe's `groups.json`, also works.

```bash
codeforge split-tasks --tasks private/pool.jsonl --groups private/groups.json \
    --dev-groups 1 --test-groups 1 --seed experiment-1 --out private/split
codeforge audit-overlap --tasks private/split/train.jsonl \
    --tasks private/split/dev.jsonl --tasks private/split/test.jsonl \
    --fail-on-match --out private/overlap.json
```

1. Tasks from the same source group stay together. Identical test suites and matching statements also join groups, including transitive matches. The [overlap rules](#check-overlap-before-training) use `--min-percent 80` by default. Use `--by-task` instead of `--groups` only if source groups are unavailable. It still checks text and tests.
2. The requested counts refer to **merged groups**. One group can contain many tasks. The smallest member group name represents each group. Sort by `digest([seed, name])` using the string seed. Take test groups first, then development groups, leaving at least one training group. Reordering the source file keeps memberships fixed. Adding tasks can change them, so save each split before training.
3. Use `train.jsonl` only for fitting, `dev.jsonl` for iteration and `test.jsonl` for the final comparison. Files for zero-count splits are omitted. The statement, judge options and example order are preserved. Keep the private files and `summary.json` together. The summary records the assignment digest, counts and file hashes.

Review the proposed split for translated duplicates, incorrect source groups and accidental exposure. The text filter does not catch all related tasks. On large catalogs, comparing similar questions can be expensive. The matcher indexes the full input in memory.

## Check overlap before training

A renamed task, a slightly edited problem or the same test suite in a different order can cross a split boundary. On the machine holding the private catalogs, run the following after import.

```bash
codeforge audit-overlap --tasks study/tasks.jsonl --out study/overlap.json
```

For separate files, repeat `--tasks`. Every row still needs a split. The audit accepts collisions **between** splits so you can diagnose an import that would otherwise fail. It checks each task individually and rejects duplicate IDs within one split. It needs at least two splits. The input format is the [canonical task catalog](collection.md). No model, Docker or network access is required.

| Flag | What matches |
| --- | --- |
| `same_id` | Identical task IDs |
| `same_cases` | Identical complete sets of input and output string pairs, ignoring order, visibility and judge options |
| `same_text` | Equal problem statements after Unicode NFKC normalization, case folding and whitespace folding |
| `similar_text` | A Jaccard score of at least `--min-percent`, default 80, between sets of distinct five-character windows of normalized text |

A shorter statement contributes one window containing the whole string. The score is the size of the intersection divided by the size of the union. The implementation indexes prefixes of the smaller split and verifies candidates with full sets. It can still require quadratic work for many duplicate tasks. `pairs_checked` is the number of possible cross-split pairs, including those ruled out by the index. `pairs_flagged` counts the union of the flags. A pair can satisfy multiple flags. For `train_test`, `left_flagged` counts distinct training rows and `right_flagged` counts distinct test rows.

The default report is aggregate only. Use `--examples 20` to include at most 20 task ID pairs per comparison, ordered by decreasing text similarity. Keep those reports private. `--fail-on-match` returns 1 after writing the report if any pair matches. An existing report is never overwritten.

Inspect flags before fixing your splits. Short templates and small test suites can coincide by chance. A clean result cannot rule out translations, paraphrases, partial test overlap or exposure during pretraining. The command leaves every input and split unchanged. See the [3B catalog check](../recipes/codeforge-coder-3b/results/overlap/README.md).

## Use solutions already in the dataset

A small base model can produce several wrong answers to the same problem and leave you with no positive example for SFT or DPO. If you have permission to train on supplied Python solutions, stage them as **unjudged training candidates**. Run every candidate through the same local tests. A record labelled “accepted” elsewhere receives no special treatment.

After the import above, try the [four short submissions](../examples/import-data/solutions.json). Only the two training problems have solutions. The first command runs offline. Run the remaining commands on a [dedicated judge](judge.md) with a local `python:3.12-alpine` image.

```bash
codeforge import-solutions --tasks study/tasks.jsonl \
    --input examples/import-data/solutions.json --out study/candidates.jsonl
codeforge judge --tasks study/tasks.jsonl --input study/candidates.jsonl \
    --out study/verdicts.jsonl
codeforge build-data --input study/verdicts.jsonl --sft-source first --out study/training
```

Expect four candidates, two passing programs, two wrong answers and two same-task DPO pairs. Each program is judged on the public and hidden checks. Inspect `study/training/audit.json`. Use the resulting `sft.jsonl` and `dpo.jsonl` with a [prepared training config](../examples/experiments/generic.json) after collecting enough data for your batches.

For a real dataset, the solution column can be part of the original problem file. Map identifiers, problem statements and Python code with dot-separated paths. The following example also includes raw model responses from [`generate --split train`](collection.md) so a successful supplied answer can be paired with a failed model attempt. Omit `--attempts` to import only the supplied solutions.

```bash
codeforge import-solutions --tasks private/tasks.jsonl \
    --input private/problems-with-code.parquet \
    --id-field meta.number --problem-field question --code-field answers.python \
    --attempts private/model-first.jsonl --out private/candidates.jsonl
```

- Use one source string, a list of source strings, or null. In a CSV cell, a string is one complete program. Add `--csv-array` to interpret the cell as a JSON array. Repeat `--input` for shards with the same field names. Filter languages upstream and supply Python source only.
- Task IDs and problem statements must match the checked catalog. The catalog determines the split. Dev and test records are skipped before their solution field is read. Unknown IDs, mismatched training identities and inconsistent fingerprints stop publication. No tests or reference labels are copied to the output.
- `--attempts` must contain complete training identities and case fingerprints, distinct trial IDs per task, and raw first answers. The command preserves their trial numbers, then appends supplied programs in source order. It skips blank and exact duplicate additions. The judge and [pool builder](data.md) handle execution and label conflicts.
- Use these combined rows for training only. They mix sources, so a pass fraction on them cannot measure model accuracy. Evaluate the trained model separately on held-out problems with a fixed [decoding protocol](evaluation.md).



## Map your fields

Use `--input` for files with a split column. For pre-split files, supply any combination of `--train`, `--dev` and `--test` instead. Repeat a flag for additional files, for example `--train one.parquet --train two.parquet`. A split in the source must agree with the supplied flag. Include all splits in one import so CodeForge can check for overlap.

```bash
codeforge import-data --train local/train.jsonl --dev local/valid.jsonl \
    --test local/test.jsonl --mapping local/fields.json --out private/tasks.jsonl
```

Files can use UTF-8 JSON Lines (`.jsonl` or `.ndjson`), a JSON array (`.json`), CSV with a header (`.csv`), or Parquet (`.parquet`, install `python -m pip install '.[parquet]'` in the checkout). JSON arrays load in full. JSON Lines and CSV stream records. Parquet reads batches. In CSV, encode nested objects as JSON, `casefold` as `true` or `false` and `output_kib` as an integer. Prefer JSON Lines for large fields.

`--mapping` is a JSON object. Each key below defaults to the same field name in the source. Dots select nested object keys, including inside JSON-encoded strings. Case paths are relative to each group or case. Other paths start at the task.

| Mapping key | Value to select |
| --- | --- |
| `id` | Nonempty string or integer. CodeForge strips surrounding whitespace and converts integers to strings. |
| `problem` | Full statement for the model. Include any examples it should see. |
| `split` | `train`, `dev` or `test`. Optional with pre-split files. |
| `split_values` | Optional dictionary of aliases such as `{"validation":"dev"}`. Canonical labels cannot be remapped. |
| `public`, `hidden` | Lists of test cases. Hidden checks are required. A dev or test task can set `public` to `[]`. |
| `input`, `output` | Raw stdin and expected stdout as strings. A group can contain a list of case objects, one case object, or equal-length arrays in a single object. |

The importer copies only the fields above and any canonical `casefold`, `output_kib` or `cases_sha256` present in the task. It drops reference solutions and unrelated metadata. Check that you mapped the right fields and that the problem text itself contains no hidden tests or solutions. Exact input duplicates within a task, conflicting split labels, repeated IDs and whitespace-equivalent questions across splits abort the import. Use the [overlap audit](#check-overlap-before-training) for near-duplicates and inspect translations separately. No partial catalog is published and an existing output is never overwritten.

### CodeContests-style columns

To preserve every usable row and fail on the first invalid record, map the original columns explicitly. For exports where repeated test inputs should be deduplicated or unusable tasks counted and skipped, use [`import-codecontests`](collection.md#import-a-local-codecontests-export).

```json
{"id":"name","problem":"description","public":"public_tests","hidden":"private_tests"}
```

### A single pool of stdin/stdout cases

An APPS-style `input_output` field can hold a JSON object or its string encoding. Use this only for standard input problems with one unambiguous expected output string per input. Function calls, multiple accepted outputs and custom checkers require separate conversion.

```json
{"id":"problem_id","problem":"question","cases":"input_output","input":"inputs","output":"outputs"}
```

Save that mapping as `local/stdio.json`. **Only if the first test in each record is cleared for use as public feedback**, the following command declares it public and keeps the remaining tests hidden.

```bash
codeforge import-data --train local/stdio.jsonl --mapping local/stdio.json \
    --public-count 1 --out private/stdio-tasks.jsonl
```

`--public-count N` takes the first N tests in source order. Every task must retain at least one hidden case. The importer never infers a public subset. For a first-answer-only evaluation use `--public-count 0` on dev or test data. Every original case stays hidden and no answer gets a retry. Training tasks require at least one public example. Never promote private evaluation cases to create training feedback.
