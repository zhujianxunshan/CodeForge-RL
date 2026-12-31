# Timing a token budget on one 40 GB A100

[Training guide](../../../../docs/training.md) · [Benchmark script](../../../../examples/benchmark_batching.py) · [Measurements](measurements.json)

Grouping short training rows reduced end-to-end time on these two small workloads. The same optimizer still ran every 16 examples. SFT used more memory when grouped. BF16 changed some weight values, so a throughput comparison cannot establish equal quality.

| Workload | Serial, seconds | Grouped, seconds | Ratio of medians | Serial → grouped peak allocated, GiB |
| --- | --- | --- | ---: | ---: |
| SFT | 24.53, 24.43 | 14.72, 14.93 | 1.65× | 14.28 → 16.23 |
| DPO | 55.77, 55.19 | 29.93, 30.02 | 1.85× | 16.97 → 16.97 |

We took the first 128 records by stable row digest from each historical training pool. SFT used a new rank-16 LoRA. DPO started from the same self-repair SFT adapter for every run. The model was Qwen2.5-Coder-3B-Instruct on a shared machine with an NVIDIA A100 PCIe 40 GB card per process, PyTorch 2.10.0, Transformers 4.57.6 and PEFT 0.18.1.

After a one-batch warmup per method and execution mode, each comparison ran serial, grouped, grouped, serial. The timer includes model loading, tokenization, reference scoring where needed, training and adapter saving, with CUDA synchronization at the boundaries. Memory is peak allocated tensor memory reported by PyTorch. Measurements omit the warmup. The two workloads could run concurrently on separate cards. These short trials do not predict throughput on other models or hardware.

At a 2,560 padded token budget, SFT took 46 gradient accumulation groups and DPO took 69, down from 128 each. The maximum absolute weight differences between grouped and serial fits were below 0.00060 for SFT and 0.00041 for DPO. Paired gradient tests in [test_training.py](../../../../tests/test_training.py) use a tiny FP32 model. The matched 3B prompt and preference experiments use serial execution.

## Repeat with your own files

From the repository root, install the [3B dependencies](../../requirements.txt). The following example expects 128 valid examples for each method and a compatible starting SFT adapter for DPO. Keep outputs private. They include adapters, training metadata and a small warmup split.

```bash
BASE=models/Qwen2.5-Coder-3B-Instruct
python examples/benchmark_batching.py --model "$BASE" --profile coder-3b \
    --method sft --data private/sft-128.jsonl --batch 16 --budget 2560 \
    --seed 17 --passes 2 --out runs/time-sft
python examples/benchmark_batching.py --model "$BASE" --profile coder-3b \
    --method dpo --adapter adapters/sft --data private/dpo-128.jsonl \
    --batch 16 --budget 2560 --seed 17 --passes 2 --out runs/time-dpo
```

A comparison on different data will have different padding and token counts. Use more repetitions on a reserved device for capacity planning.
