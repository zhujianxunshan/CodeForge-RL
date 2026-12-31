# From problems to scored attempts

CodeForge reads UTF-8 JSON Lines files. Keep these files private unless you have redistribution rights. A catalog includes hidden inputs and expected outputs. Generated trajectories contain problem text and submitted code.

## Verify the demo

After installation, create a new example directory. The first command only reads bundled files. The second and third commands need the [Docker judge](judge.md) on a dedicated host.

```bash
codeforge demo --out runs/replay
docker pull python:3.12-alpine
codeforge judge --tasks runs/replay/tasks.jsonl --input runs/replay/candidates.jsonl \
    --workers 2 --out runs/replay/fresh.jsonl
codeforge evaluate --input runs/replay/fresh.jsonl \
    --baseline runs/replay/trajectories.jsonl --out runs/replay/check
```

The [example cases](../src/codeforge/fixtures/tasks.jsonl) use integer inputs and outputs. All reported changes should be zero. To check every verdict and feedback field, compare the two JSONL files directly.

## Supply a task catalog

Each object in `tasks.jsonl` needs the following fields.

| Field | Required value |
| --- | --- |
| `id` | Unique nonempty string, stable across runs |
| `split` | `train`, `dev` or `test` |
| `problem` | Full problem statement sent to the model, including any examples it should see |
| `public` | Objects with string `input` and `output`. For dev/test only, `[]` enables first-answer-only evaluation |
| `hidden` | Additional nonempty list following the same schema |

```json
{"id":"double","split":"train","problem":"Read an integer n and print twice its value.","public":[{"input":"2\n","output":"4\n"}],"hidden":[{"input":"-7\n","output":"-14\n"}]}
```

Run `codeforge validate --tasks tasks.jsonl`. The validator rejects duplicate IDs, repeated inputs within one task, conflicting expectations, oversized cases and equal problem text across splits after whitespace normalization. Review near-duplicates, translations and validity of the checker separately.

## Import a local CodeContests export

For a [CodeContests](https://github.com/google-deepmind/code_contests) dataset you are allowed to use, export each split to local JSONL. The command below takes up to 20 usable problems per supplied split. Omit `--limit` to process each full file. Review problems for deterministic stdin/stdout scoring first. A problem that permits many correct outputs or requires interactive judging needs a different checker.

```bash
codeforge import-codecontests --train train.jsonl --dev valid.jsonl --test test.jsonl \
    --limit 20 --out runs/catalog.jsonl
codeforge validate --tasks runs/catalog.jsonl
```

The command streams the input. It reads `name`, `description`, `public_tests` and `private_tests`. Pass `--include-generated` to add `generated_tests` as hidden cases. Each test group can contain parallel input/output arrays or a list of input/output objects. A minimal synthetic source line follows.

```json
{"name":"double","description":"Read an integer n and print twice its value.","public_tests":{"input":["2\n"],"output":["4\n"]},"private_tests":{"input":["-7\n"],"output":["-14\n"]}}
```

The public copy of a repeated input takes precedence. Conflicting outputs, cases beyond the judge limits, or missing distinct public and hidden cases cause the whole problem to be skipped. The summary counts each reason. Malformed records, duplicate IDs or matching descriptions across selected splits stop the import before the output appears. Review these checks and near-duplicates before training. The importer omits all solution fields. It does not download, redistribute or license any dataset.

## Use your own generation backend

Save one candidate per line. A trial is a nonnegative integer unique within a task. Optional `problem` and `split` fields must match the catalog. Supply raw Python strings with no Markdown fences. Omit `repair` or use JSON `null` for an attempt without a retry.

```json
{"id":"double","trial":0,"first":"print(int(input()) * 3)","repair":"print(int(input()) * 2)"}
{"id":"double","trial":1,"first":"print(int(input()) * 2)"}
```

Run `codeforge judge --tasks tasks.jsonl --input candidates.jsonl --out judged.jsonl`. The judge scores first answers and any supplied repairs. It rejects a retry if the first program passed public cases or the first answer was invalid. Use `--workers N` to allow up to N simultaneous containers, between 1 and 32.

A scored attempt has the same ID, trial, problem and split. Each scored answer becomes an object with `code`, `status`, `public_ok` and `feedback`. Missing retries remain null. `invalid` means there was no usable completion. See the [verdict table](judge.md#scoring) for executable programs. The optional `cases_sha256` digest identifies the ordered test inputs and expected outputs. Preserve it when converting between formats.

The `repair` field holds the second program. When a second program comes from an independent draw on the problem alone, include `"retry_strategy":"resample"`. The default is `repair`, which means the model saw the previous code and feedback. Keep this distinction when importing your own candidates. The data builder excludes resampled second answers from repair supervision.

## Generate locally, one stage at a time

Install `python -m pip install -e '.[train]'` and provide a trusted local model with a tokenizer chat template. Use a disposable Docker host for judging. The staged commands below need the full catalog. To keep the test cases on a separate judge, [export requests and use batched inference](batch-inference.md). [Online GRPO](separate-judge.md) can also run with a remote judge.

```bash
MODEL=models/Qwen2.5-Coder-3B-Instruct
TASKS=tasks.jsonl
codeforge generate --tasks "$TASKS" --split train --model "$MODEL" \
    --samples 4 --out runs/first.jsonl
codeforge judge --tasks "$TASKS" --input runs/first.jsonl --out runs/first-scored.jsonl
codeforge repair --tasks "$TASKS" --input runs/first-scored.jsonl \
    --model "$MODEL" --out runs/with-repairs.jsonl
codeforge judge --tasks "$TASKS" --input runs/with-repairs.jsonl --out runs/scored.jsonl
codeforge build-data --input runs/scored.jsonl --out runs/train
```

The last judge call checks first programs again. To freeze trusted first verdicts and run only the retries, add `--first-verdicts runs/first-scored.jsonl` to that call. This is the [recommended option for a fixed-failure comparison](evaluation.md). For a single-machine workflow, `codeforge run` combines generation, judging and repair while scoring the first program only once. All four collection commands support `--resume`. Generation accepts `--adapter`, `--device cpu|cuda|mps|auto`, `--temperature`, `--seed` and `--max-new-tokens`. A temperature of zero is greedy. Repeating greedy trials usually gives identical results.

The model sees the problem only on first attempts. A repair includes the original code and the first public failure. The default parser accepts one complete Python fence or unfenced source. A completion missing EOS, containing malformed fences or exceeding 128 KiB becomes an empty program with an invalid verdict. The [`coder-3b` profile](../recipes/codeforge-coder-3b/README.md) starts the Python fence in the prompt and accepts the first closing fence or model end token. The [`fenced` profile](training.md#choose-a-model-profile) prefills the opener for a chat model and requires a complete closing fence. Keep enough context for both prompt and generation.

## Use a different adapter for retries

On a machine with a dedicated Docker judge, `run --retry-adapter` loads the base once. The optional `--adapter` handles first answers. For an observable failure, the generator switches to the retry adapter, then returns to the solver on the next problem. Omit `--adapter` to use the bare base first. Exactly one adapter is active at a time during adapted inference. Hidden-only failures and invalid completions receive no retry.

```bash
codeforge run --model models/Qwen2.5-Coder-3B-Instruct --profile coder-3b \
    --adapter adapters/solver --retry-adapter adapters/repairer \
    --tasks tasks.jsonl --split dev --temperature 0 --samples 1 \
    --out runs/solver-then-repairer.jsonl
```

Use standard CodeForge LoRAs trained on the same base with the same [attention projections](training.md#choose-a-model-profile). The CLI rejects unsupported configuration fields, bias updates and saved base modules when switching. It records the config and weight hashes for each role in `.meta.json`. The report labels the result as a two-stage policy and excludes it from single-checkpoint selection. Use the [two-stage experiment](../examples/experiments/two-stage.json) to also run the controls and compare on the same frozen failures. To keep tests off a separate GPU host, run [batched collection](batch-inference.md) with the appropriate adapter on each pass.

## Recover after interruption

Run the same command with `--resume` and the same output path. A sibling `<filename>.partial/` directory contains a configuration fingerprint and checksummed rows. Only completed trials are reused. Keep the same judge worker count. Never run two processes against the same output path.

The fingerprint includes the package version, case catalog, input candidates, options, local model and adapter file sizes and modification times, and the resolved Docker image ID where relevant. The standalone commands check the base model by file attributes. Record model revisions separately. The [experiment runner](experiments.md#recovery-and-outputs) hashes model contents and can restart an interrupted training stage at the last complete adapter. To start over, choose a new output path.
