# Direct Python answers with dense Qwen3.5

This optional profile loads the **language model** from a local dense Qwen3.5 checkpoint. It uses the Transformers implementation and local safetensors. The vision tower is outside this experiment. The training extra for the original Qwen2.5 recipe pins a different Transformers family, so install in a separate virtual environment. Use Python 3.10 or later.

```sh
python3 -m venv .venv-qwen35
. .venv-qwen35/bin/activate
python -m pip install '.[train-qwen35]'
python -m unittest discover -s tests -p 'test_qwen35.py'
```

The small offline test builds a random model with linear and full attention. It checks SFT, continuing an adapter with RPO, reloading it, producing a batch of text and sampling rollout tokens. It requires no external weights or execution of model responses. A GPU build of PyTorch must support your local driver. Optional acceleration kernels are specific to hardware and software versions.

## Run the profile

Start from a local snapshot such as [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). Retain the chat template, tokenizer, model config, shard index and safetensors. Use the same profile for training, generation, preference scoring and comparisons.

```sh
model=/path/to/local-snapshot
codeforge train --device cuda --model "$model" --profile qwen35-direct \
    --method sft --data private/sft.jsonl --batch 16 --micro-batch-tokens 1536 \
    --out runs/sft --dry-run

codeforge train --device cuda --model "$model" --profile qwen35-direct \
    --method sft --data private/sft.jsonl --batch 16 --micro-batch-tokens 1536 \
    --out runs/sft

codeforge train --device cuda --model "$model" --profile qwen35-direct \
    --method dpo --preference-loss rpo --adapter runs/sft --data private/pairs.jsonl \
    --batch 16 --micro-batch-tokens 1536 --out runs/rpo
```

Set `"profile": "qwen35-direct"` in a [live experiment](experiments.md) to use these prompts throughout the pipeline. See [data import](import-data.md) for turning chosen and rejected solutions into the training files. A microbatch budget limits grouping. An oversized example still runs individually. Inspect the longest sequences in the preview before scaling up.

## Export an adapter

Use the identifier of the exact checkpoint you trained from. For the official 4B example above, run

```sh
codeforge export-adapter --adapter runs/rpo --base-id Qwen/Qwen3.5-4B \
    --out adapters/qwen35-rpo
(cd adapters/qwen35-rpo && shasum -a 256 -c SHA256SUMS)
```

Keep the base revision separately. Reload the exported directory as a single adapter on that base. The exporter checks the tensors and keeps their original bytes. It strips machine paths from the generated configuration. PEFT 0.19 can include null `lora_ga_config` and `use_bdlora` fields in a standard LoRA. An active or unfamiliar tuner setting stops export because the compact configuration might change the model. See [adapter portability](training.md#move-a-trained-adapter-to-another-machine).

## What changes

- The tokenizer receives `enable_thinking=False`. CodeForge checks that the assistant prompt contains an empty, closed thinking block before prefilling the Python fence. A template that ignores the flag fails validation.
- SFT and preference losses score the program, closing fence and end token. The model generates code directly under the same prefix. A truncated answer with no closing fence is invalid.
- The loader rejects missing text weights, unexpected text keys or a mismatched model family. The end token comes from the tokenizer. Generation uses explicit parameters so a saved sampling policy cannot silently override a greedy control.
- The default rank-16 adapter targets `q_proj` and `v_proj` in full-attention layers. The linear-attention blocks use different projections and stay frozen. Inspect `training.json` for the number of trainable parameters.

Changing model family, chat template, tokenizer or output format can change the measured pass rate. Compare the base model, SFT and preference adapter under one fixed setup. Report the checkpoint identifier, revision, licenses and any uncertainty about the provenance of third-party training data.
