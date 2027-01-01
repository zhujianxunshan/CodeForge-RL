# Does the same seed produce the same adapter?

[Training options](../../../../docs/training.md#request-deterministic-training-operations) · [SFT plan](repeatability.md) · [CLI plan](strictcli.md) · [SFT records](repeatability-check.json) · [CLI records](strictcli-check.json)

Two SFT fits with the same data, trainer snapshot and seed diverged at the second recorded loss. With strict PyTorch operations and a fixed cuBLAS workspace setting, two fresh SFT fits agreed at every update. The exported adapter files matched byte for byte. We then checked the [public option](https://github.com/zhujianxunshan/CodeForge-RL/commit/161b143298519710e04c8f8359f31a466b0f5d2e) on another SFT fit and two RPO fits.

## What we kept fixed

All jobs used one A100 40 GB each on the same host, Qwen2.5-Coder-3B-Instruct, the `coder-3b` profile, seed 17, a 2,560-token microbatch budget, rank 16 LoRA on query and value projections, PyTorch 2.10.0, Transformers 4.57.6 and PEFT 0.18.1. The data order, number of microbatches, learning rates and reported step counts were checked against the appropriate original run.

- SFT used the same 1,824 repairs for 57 steps at batch size 32. The original P3 and P5 fits used distinct trainer snapshots. Their difference alone cannot identify a cause. Default A/B and Strict A/B all used the P5 snapshot on four different devices. For the strict pair a process wrapper enabled deterministic operations, disabled cuDNN benchmarking and set `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- The SFT CLI fit used the built-in switch. Both RPO fits used the [original P5 SFT adapter](../targets/sft/training-counts.json) as their common parent. They used all 1,840 problem-only pairs for 115 steps at batch size 16. We never selected or evaluated these seven engineering fits as new policies.

## Loss traces and weights

| Fits | First unequal loss step | Different values | Max absolute change | Relative L2 | Identical files |
| --- | ---: | ---: | ---: | ---: | ---: |
| P3 parent vs P5 parent | 2 | 3,686,352 | 0.001106 | 0.005479 | no |
| P5 parent vs Default A | 2 | 3,686,347 | 0.001041 | 0.005247 | no |
| P5 parent vs Default B | 2 | 3,686,371 | 0.001225 | 0.005788 | no |
| Default A vs Default B | 2 | 3,686,360 | 0.0009571 | 0.005488 | no |
| Strict A vs Strict B | none | 0 | 0 | 0 | yes |
| Strict A vs SFT CLI | none | 0 | 0 | 0 | yes |
| Strict B vs SFT CLI | none | 0 | 0 | 0 | yes |
| RPO CLI A vs RPO CLI B | none | 0 | 0 | 0 | yes |

Each file represents 3,686,400 learned values. We compared all tensors element by element and divided the L2 norm of their difference by the norm of the left member. File equality uses SHA-256 independently of the numerical check. A large count of different elements can coexist with a small norm difference. These are parameter measurements. They cannot predict how many programs will pass.

Default SFT jobs took 236 and 241 seconds. The strict wrapper jobs took 255 and 250 seconds. The three public option runs took 258 seconds for SFT and 529 and 529 seconds for RPO. These are single jobs including startup and export, under varying concurrent load. Exact equality in these comparisons offers no general guarantee across versions, devices or parallel settings.

## Recheck the published traces

```bash
python3 -BS recipes/codeforge-coder-3b/verify_engineering.py
```

The standard-library check cross-references the earlier fits, verifies plan digests, recomputes the first differing loss and checks file equality against the recorded weight digests. Computing the tensor distances themselves requires the original weight files.

## 中文摘要

固定训练数据、代码版本和随机种子后，两次默认设置的 SFT 从第 2 步开始出现损失差异。比较 3,686,400 个可训练参数时，虽然绝大多数数值有差异，参数差值的二范数约为第一份权重二范数的 0.55%。不能据此推断解题效果。

启用严格确定性选项后，同一台服务器上两次 SFT 的 57 步损失和适配器文件完全相同。用公开接口再训练一次 SFT，得到同样的结果。另两次从同一个父模型出发的 RPO 训练，115 步损失也逐步一致，权重文件相同。这里只验证了这些特定配置。表中 P3、P5 是此前研究的记录，另外七次训练只做工程验证。
