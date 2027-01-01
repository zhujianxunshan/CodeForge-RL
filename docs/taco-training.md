# Build a training pool from TACO

[中文](taco-training.zh-CN.md) · [Import your own dataset](import-data.md) · [Isolate the judge](judge.md)

Use this example when a dataset contains many answers per question and its labels need checking. Start with the [nine TACO training shards](https://huggingface.co/datasets/BAAI/TACO/tree/d593ed0a2becbbc952230bb89be09189bf1056dc/ALL) and your own task catalogs. The output is private. Review the dataset card, upstream terms and permitted uses before downloading or distributing material. The example includes only file hashes and code.

## 1. Protect existing tasks

Use the original filenames in one directory. From a source checkout, install the optional Parquet reader. Supply all development and test catalogs as well as any earlier training catalogs whose problems you want to exclude. Repeating `--exclude` adds a catalog.

```bash
python -m pip install '.[parquet]'
python examples/taco_training.py --shards private/taco/ALL \
  --exclude private/dev.jsonl --exclude private/test.jsonl \
  --exclude private/previous-train.jsonl --out private/candidates
codeforge validate --tasks private/candidates/tasks.jsonl
```

The [script](../examples/taco_training.py) checks the size and SHA-256 of every [training shard](../examples/taco-train.json) before loading any rows. It reads seven columns in batches of 32 without running dataset scripts. It does not fetch model weights or run a submission.

- **Task format.** Use stdin/stdout tasks from five sources. Drop starter-code tasks, recognized pictures, links, some ambiguous prompts and questions outside 120–4,096 characters. This is an exact-output subset.
- **Test budget.** Require four distinct nonempty short inputs and corresponding nonempty answers. Reject contradictory expected answers for the same trimmed input. Keep up to six checks in digest order. For this example the first is public and the rest hidden. This is a constructed split. It does not reproduce the original TACO evaluator.
- **Candidate.** In a fixed order by answer digest, take the first program that passes the Python syntax, size, import and I/O filters. Normalize it with `ast.unparse` and compare its parsed tree to the input. Drop repeated program trees. Even a syntactically valid, apparently harmless answer can be wrong or malicious.
- **Overlap.** A protected ID of the form `cf/<contest>/<index>` blocks the whole Codeforces contest. For every source check IDs, complete selected test suites, normalized problem text and character five-gram Jaccard similarity of at least 60%. Also remove later matches within the candidate pool. The resulting task and group keys stay in the private directory. A missing contest identifier falls back to the individual problem where supported.

These checks can miss translations, unseen aliases, partial case overlap, equivalent solutions and pretraining exposure. Inspect `summary.json` and the distribution by source. Use `groups.json` to keep related tasks together for any subsequent partition. Reserve that partition **before** using any labels for training.

If you need a project holdout, [split by group](import-data.md#reserve-source-groups-before-training) at this point. For example, the following reserves 272 groups. Choose your count before evaluating models and leave at least one group for training.

```bash
codeforge split-tasks --tasks private/candidates/tasks.jsonl \
  --groups private/candidates/groups.json --references private/candidates/candidates.jsonl \
  --test-groups 272 --seed codeforge-p12 --min-percent 60 --out private/reserved
```

The optional `--references` file must contain exactly one raw answer per task with `id`, `trial` set to zero, `cases_sha256` and `first`. The command checks every binding and keeps the answers private. In step 2 use `train.jsonl` and `train-references.jsonl` for training. Keep `test.jsonl` and `test-references.jsonl` apart. Never present a reference verdict as a model score. On the project's filtered candidate pool this [replayed the original assignment](../recipes/codeforge-coder-3b/results/coverage-replay/split-replay.json) for all 1,711 tasks. The general sampler alone will produce a different pool.

## 2. Judge the candidate programs

Move only `tasks.jsonl` and `candidates.jsonl` to a [separate disposable judge](judge.md) without host mounts, credentials or network access for submissions. Run the following in the dedicated judge environment with a preloaded image. Keep statements, answers, logs and cases private.

```bash
codeforge judge --tasks tasks.jsonl --input candidates.jsonl \
  --out verdicts.jsonl --workers 3 --timeout 3
codeforge build-data --input verdicts.jsonl --sft-source first --out verified
```

Review `verified/audit.json`. `verified/sft.jsonl` contains solutions that passed the selected cases. No solution is certified for all inputs. To form preferences, collect additional model attempts on the same training tasks and [combine them with the references](import-data.md#use-solutions-already-in-the-dataset). A single candidate per problem cannot supply both sides of a preference.

## 3. Train independently of the judge

Transfer only the intended training table to the training workspace. Check its split, token lengths and model template using the [prepared workflow](training.md#train-on-your-data). Keep the candidate file and test suites off the training host. A higher pass count on these examples measures training-data yield. Evaluate generalization on separately reserved problems.

## 4. Check for false passes on reserved problems

If you set aside whole source groups **before training**, the same TACO rows may still have unused tests. Use an original `dev` or `test` catalog from those groups. Keep the sampler's original task IDs, statements and case ordering. Never relabel problems used for training. Supply each earlier task catalog with a separate `--protect` flag.

```bash
python examples/taco_extra_tests.py --shards local/taco \
  --tasks private/holdout.jsonl --protect private/train.jsonl \
  --protect private/earlier.jsonl --out private/spare
```

The sampler checks all shard hashes, rejects changed source rows and keeps up to 12 unused inputs per task. It excludes whitespace variants, inputs visible in the problem and longer inputs reused across catalogs. `extra.jsonl` contains private hidden cases. No programs have run. Verify the proposed suites with preselected references on the isolated judge. Then follow [Audit passes with additional cases](evaluation.md#audit-passes-with-additional-cases) on the original model attempts. Report coverage as well as failures. The [project protocol](../recipes/codeforge-coder-3b/results/coverage-replay/extra-protocol.md) describes one use of this diagnostic.
