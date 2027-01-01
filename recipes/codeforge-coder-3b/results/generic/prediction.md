# What changes when you batch requests?

[Inference guide](../../../../docs/batch-inference.md) · [Checksums and training checks](README.md) · [Timings](prediction-batches.json)

Grouping 24 first-answer prompts into three calls reduced mean 3B decoding time from 165.34 to 37.57 seconds on a 40 GB A100. **Eleven of the 24 parsed outputs changed** even though both configurations used greedy decoding. Hold the batch limits fixed in model comparisons.

## Single requests versus groups of eight

All measurements use the unadapted Qwen2.5-Coder-Instruct models, BF16, the default chat profile, a 12,288 padded input token limit and up to 512 new tokens per output. Each row uses one GPU for all four measurements. We warmed the model with two requests, then ran each configuration twice in ABBA or BAAB order. The other three GPUs ran the remaining comparisons concurrently.

| Model and task | Decode seconds, 1 → 8 | Command seconds, 1 → 8 | Peak allocated GiB, 1 → 8 | Changed outputs | Invalid, 1 → 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3B first | 165.34 → 37.57 | 188.19 → 59.12 | 5.83 → 6.31 | 11/24 | 5 → 3 |
| 7B first | 103.19 → 33.76 | 154.93 → 85.29 | 14.31 → 15.12 | 8/24 | 0 → 1 |
| 3B retry | 254.73 → 51.60 | 279.40 → 72.77 | 5.88 → 6.78 | 0/24 | 24 → 24 |
| 7B retry | 134.17 → 29.22 | 186.36 → 82.91 | 14.41 → 15.89 | 1/24 | 0 → 0 |

Synchronized decode time includes generation and decoding. Wall time also includes model loading, input preparation, hashing and file output within each invocation. Memory is the maximum allocated by PyTorch across repetitions. Same-configuration repeats reproduced every parsed program, including empty outputs. The 3B retry comparison shows why identical results alone are insufficient. Both runs returned empty strings for every trial. Times reflect the actual output lengths and shared host load.

We selected the first 24 tasks by ID digest among 173 eligible public wrong answers in a shard of 297 training tasks. We limited statements to 2,400 characters, failed programs to 1,200 and public feedback to 600. Each model received the same questions and, separately, the same previously failed programs. These are two fixed workloads. A retry here never depends on the corresponding first output in this table.

## Why did the 3B retry parser return nothing?

We repeated the grouped calls on the same inputs and checked each generated sequence against the pinned tokenizer. The default configuration reproduced all four sets of parsed outputs. On 3B retries, **23 of 24 completions had explanatory text around a complete code block**. The remaining one reached 512 tokens without the required end token. The strict parser correctly refused to turn those responses into standalone programs.

We then changed the start of the assistant response. The [`fenced` profile](../../../../docs/training.md#choose-a-model-profile) supplies the opening Python fence. The model must still close the block. We kept the user message, maximum batch size and output token limit unchanged.

| Model and task | Parseable, default → fenced | Generated tokens, default → fenced |
| --- | ---: | ---: |
| 3B first | 21 → 24 | 4,755 → 4,216 |
| 7B first | 23 → 23 | 4,250 → 4,034 |
| 3B retry | 0 → 24 | 7,201 → 4,400 |
| 7B retry | 24 → 24 | 4,580 → 4,484 |

Each row covers 24 calls per profile. Token counts exclude padded positions and include the generated stop token where present. The input now contains the opening fence. Its tokens count toward the prompt budget. Decoding can stop at the closing fence, so both the input and stop rule change. See [format and stopping counts](prediction-format.json). A well-formed response may still be wrong.

## Did parseable programs pass?

We scored all 192 responses on the same 24 training tasks in an isolated Docker judge, with one worker and three seconds per case. Each retry receives the same frozen public failure under both profiles. An empty extraction counts as invalid. We never run it. A pass requires all selected public and hidden tests.

| Model and task | Passed, default → fenced | Both passed | Fenced only | Default only |
| --- | ---: | ---: | ---: | ---: |
| 3B first | 0 → 0 | 0 | 0 | 0 |
| 7B first | 1 → 1 | 1 | 0 | 0 |
| 3B retry | 0 → 0 | 0 | 0 | 0 |
| 7B retry | 1 → 1 | 1 | 0 | 0 |

For 3B retries the parser accepted 24 more outputs after the prompt change. **All 24 produced wrong answers.** Formatting removed one obstacle to execution. This selected training slice gives little information about general solving ability. The [paired status counts](prediction-format.json) preserve both gains and losses.

## 中文摘要

在同样的 24 道训练题上，3B 首答从逐条生成改为每批最多 8 条，平均解码用时从 165.34 秒降至 37.57 秒。11 份解析结果发生变化。同一配置重复运行的结果一致。对比模型时需要固定批次设置。

另给模型 24 份固定错误代码和对应的公开反馈。3B 默认提示下有 23 份输出在代码块前后附加说明，1 份达到长度上限。预填 Python 代码块开头并要求模型完整闭合后，24 份输出都能解析。7B 的两种提示均得到 24 份可解析输出。隔离判题后，3B 修复的 24 份可解析程序全部得到答案错误。这个小样本来自训练题，只能说明在这组输入上解决了输出格式问题，修复通过数仍为零。

## What changes when complete batches run on different GPUs?

The [multi-GPU command](../../../../docs/batch-inference.md#use-multiple-gpus-on-one-host) assigns whole batches while keeping their membership and random seeds fixed. For this engineering check we reused the 24 first requests and 24 frozen retry requests from the training split. All configurations used the `p3solver43` adapter selected on development data, the `coder-3b` profile, BF16, greedy decoding, seed 17 and up to 512 new tokens. A batch held up to three programs and 12,288 padded prompt tokens. Every command used eight batches.

| Request | GPUs | Command seconds | GPU-seconds¹ | Changed from 1 GPU | Invalid |
| --- | ---: | ---: | ---: | ---: | ---: |
| first | 1 | 156.94 | 156.94 | 0/24 | 0/24 |
| first | 2 | 145.89 | 291.77 | 0/24 | 0/24 |
| first | 4 | 122.35 | 489.40 | 0/24 | 0/24 |
| retry | 1 | 174.96 | 174.96 | 0/24 | 0/24 |
| retry | 2 | 136.78 | 273.56 | 0/24 | 0/24 |
| retry | 4 | 126.98 | 507.90 | 0/24 | 0/24 |

¹ Command seconds multiplied by assigned devices. Each timing includes worker startup, loading and checking weights, generation and output assembly. These are single runs with different concurrent loads on a shared host. The earlier pilot above used a different model configuration and batching rule. Only compare times within a request type in this table.

We interrupted the parent after its first batch save on 2 GPUs for first requests. Resuming reused 1 of 8 batches and published all 24 outputs. The recovered JSONL matched the clean run byte for byte.

We interrupted the parent after its first batch save on 4 GPUs for retry requests. Resuming reused 1 of 8 batches and published all 24 outputs. The recovered JSONL matched the clean run byte for byte.

The [measurements and file digests](prediction-devices.json) include empty completions. We checked the task order, trials, model, metadata and joins against the original private catalog. No generated program was run for this check. The comparisons concern output stability and cost, and do not measure solve rates.
