# Import a local programming dataset

`codeforge import-data` creates a private task catalog for [collection](collection.md) or a [live experiment](experiments.md). It works offline, reads files you supply and never executes submissions. Each task needs a problem statement, a stable ID, a split and separate public and hidden stdin/stdout checks. Keep the local catalog private because it contains the expected answers.

## Try the example

Run from a source checkout after installing CodeForge. These four original tasks demonstrate the format. They are too small for meaningful training or benchmarking.

```bash
codeforge init study --live
codeforge import-data --input examples/import-data/problems.json \
    --mapping examples/import-data/mapping.json --out study/tasks.jsonl
codeforge validate --tasks study/tasks.jsonl
```

Expect two training tasks, one dev task and one test task, with four public and eight hidden cases in total. The [mapping](../examples/import-data/mapping.json) extracts nested fields from [these tasks](../examples/import-data/problems.json) and converts `validation` to `dev`. Replace the examples with your own data in a new directory. Put a compatible local model in `study/models/base` and run `codeforge experiment --config study/experiment.json --dry-run` to inspect the plan.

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

The importer copies only the fields above and any canonical `casefold`, `output_kib` or `cases_sha256` present in the task. It drops reference solutions and unrelated metadata. Check that you mapped the right fields and that the problem text itself contains no hidden tests or solutions. Exact input duplicates within a task, conflicting split labels, repeated IDs and whitespace-equivalent questions across splits abort the import. Check translations and near-duplicates separately. No partial catalog is published and an existing output is never overwritten.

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
