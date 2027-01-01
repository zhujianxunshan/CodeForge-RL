# Evaluate Python functions with private tests

[中文](python-functions.zh-CN.md) · [Batched generation](batch-inference.md) · [Judge isolation](judge.md)

This workflow asks for a complete Python function. The model receives the public stub, including its docstring and examples. The judge runs a hidden `check(candidate)` suite once per response. It gives the model no feedback or second attempt.

## Prepare a catalog

Use UTF-8 JSONL or gzip-compressed JSONL. Each record needs `task_id`, `entry_point`, `prompt` and `test`. This small example can be saved as `my-functions.jsonl`.

```json
{"task_id":"toy-1","entry_point":"triple","prompt":"def triple(x: int) -> int:\n    \"\"\"Return three times the integer x.\"\"\"\n","test":"def check(candidate):\n    assert candidate(0) == 0\n    assert candidate(-8) == -24\n"}
```

The prompt must parse as Python and define a top-level function with that name. The test must define `check` with one positional argument and contain assertions. The prompt and test each have a 64 KiB limit. Check that the tests are meaningful and validate reference answers independently. The importer discards other fields, including `canonical_solution`. Import never executes source text.

```bash
codeforge import-functions --input my-functions.jsonl --split test \
  --out private/functions.jsonl
codeforge prepare-requests --tasks private/functions.jsonl --split test \
  --out exchange/requests.jsonl
```

Keep the original data and private catalog on the judge. Transfer only `requests.jsonl` to the model host. It contains `id`, `problem`, `python_entry`, `split` and a case digest. Review the public prompt text for unintended answers. Use separate files for function and standard-input tasks.

## Generate one solution per task

Install the training extra and supply local weights. Omit `--adapter` for the base run. For a fair paired comparison, preserve all other settings and use a new output name.

```bash
codeforge predict --input exchange/requests.jsonl --model "$MODEL" \
  --adapter "$ADAPTER" --profile fenced --device cuda --batch-size 32 \
  --max-input-tokens 32768 --max-new-tokens 768 --seed 71251 \
  --out exchange/predictions.jsonl
```

The function field selects the instruction automatically. The profile controls chat formatting and answer extraction. The `fenced` profile starts a Python code block for the model. With dense Qwen3.5 use [`qwen35-direct`](qwen35.md). Return both the predictions and `predictions.jsonl.meta.json` to the isolated judge. The metadata records `python-function-v1` and the model, adapter and decoding settings.

## Judge and recheck

Run these commands only inside a [dedicated disposable evaluation environment](judge.md) with Docker and the local judge image. The prompts, tests and submissions are all executable code.

```bash
codeforge judge --tasks private/functions.jsonl --input exchange/predictions.jsonl \
  --workers 3 --timeout 3 --out private/scored.jsonl
codeforge recheck --tasks private/functions.jsonl \
  --run candidate=private/scored.jsonl --out private/repeat
```

Each suite runs in one fresh container. Its time budget covers the whole suite. Imports and helpers from the public stub are available. The submitted module must define the requested callable. The judge loads the original helpers separately for use by the tests and binds the candidate to the requested name. It seeds Python's `random` with 17 before loading the tests. An assertion failure counts as a wrong answer. Unhandled exceptions count as runtime errors. A success requires the completion marker, so a process that exits early without producing it cannot pass. The recheck reruns distinct passes and timeouts and preserves the first verdicts.

The harness and candidate share an interpreter inside the container. Separate Python namespaces prevent accidental name collisions. They provide no protection from deliberate test inspection or tampering. Use this for cooperative model evaluation. Keep private artifacts out of source control.

[HumanEval](https://github.com/openai/human-eval) uses the same input fields. Our complete-function chat instruction, container image, extraction and test harness differ from the original completion evaluator. Label results with the exact setup. Public benchmark problems may have appeared in pretraining.
