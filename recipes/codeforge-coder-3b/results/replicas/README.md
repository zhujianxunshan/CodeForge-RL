# Do several GPUs apply the same training objective?

[中文](zh-CN.md) · [Full measurements](counts.json) · [Launch instructions](../../../../docs/training.md#use-more-than-one-gpu-on-a-node)

Each of six local jobs trained a single LoRA for 16 optimizer updates with 256 training examples, global batch 16, seed 17, a BF16 base and FP32 trainable parameters. One, two or four A100 40 GB GPUs shared the work inside a node. Each worker scored one example at a time. Every arm started from the same weights within its objective. All arms used Qwen2.5-Coder-3B-Instruct, PyTorch 2.10.0, Transformers 4.57.6 and PEFT 0.18.1.

| Objective | GPUs | Elapsed seconds | First loss | Last loss | Largest absolute step loss gap vs one GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT | 1 | 54.64 | 0.126062 | 0.180103 | — |
| SFT | 2 | 43.62 | 0.126062 | 0.180925 | 0.001669 |
| SFT | 4 | 34.26 | 0.126062 | 0.179574 | 0.001579 |
| RPO | 1 | 159.38 | 0.724998 | 0.604631 | — |
| RPO | 2 | 131.80 | 0.724998 | 0.605685 | 0.004152 |
| RPO | 4 | 98.13 | 0.724998 | 0.609815 | 0.006411 |

The SFT input combined 128 independent solutions with 128 successful repairs from the historical pools. The RPO run continued the historical self-repair SFT parent, with 157 first-answer pairs and 99 feedback-conditioned pairs. It used a problem-only likelihood term, weight 0.2 and β = 0.1. Labels here come from historical records. These short runs check the training path. They are excluded from checkpoint selection.

**The weights differ.** The first loss agreed. Later losses diverged. In two-GPU SFT the largest individual parameter change relative to the one-GPU result was 0.000609 in absolute value. The relative L2 difference for LoRA B was 12.34%. B starts at zero and has a small norm after 16 steps. See the JSON for both A and B. We verified the input and response token digests, optimizer schedule, adapter dimensions and all returned file hashes. For model comparisons, keep hardware and grouping settings fixed.

Each timing includes loading, training and export inside the training call. There was one measurement per configuration, two jobs overlapped on each node and each objective used a different node. The timings do not estimate steady-state throughput or model quality.

Run the CPU test from a checkout with the training dependencies installed. The test compares serialized outputs and losses within tolerance, uses Gloo and checks a one-row final batch over two epochs.

```bash
CODEFORGE_DISTRIBUTED_TESTS=1 python -m unittest discover -s tests -p test_training.py
```
