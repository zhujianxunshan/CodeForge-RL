# How the comparison was specified

[3B recipe](../README.md) · [Preference experiments](../../../docs/preference-experiments.md) · [Objective references](../../../docs/baseline-notes.md)

The motivating question is whether a model can learn to change an incorrect answer and still solve new problems from scratch. We fixed an error pool because a model that solves more easy problems on the first attempt may have only difficult cases left to repair.

These files preserve the local plans, including the information available when each decision was made. Development results from earlier runs informed later comparisons. The public commit comes after some development outcomes, before scoring the independent catalog. The digests let readers verify file identity. They do not independently certify when a file was written.

| Study | What changes | What remains fixed |
| --- | --- | --- |
| [P1 · Preference objective](preferences.md) | DPO, RPO or SimPO | SFT parent, 2,048 response pairs, three shuffle seeds and 128 updates |
| [P2 · Public feedback](conditioning.md) | Share of repair prompts with the original rejection shown | The DPO control from P1, answer tokens and row order |
| [P3 · Problem-only supervision](anchor.md) | Whether the auxiliary likelihood term sees the failed program | Clean SFT parent and, in the main contrast, identical pair prompts and answers |
| [P4 · Observed failures](expansion.md) | Rejecting a copied answer or a genuinely changed, unsuccessful retry | Additional verified solutions, matched repair prompts and identical positive targets |

P1 and P2 preserve historical training labels. We found disagreements when executing those programs again on a recovered catalog. P3 and P4 filter on the new verdicts. Their training populations and token counts can differ from those of P1. A cross-study comparison therefore measures the **whole recipe**. Only the within-study controls isolate an individual change.

Read the development results for [P1, changing the loss](../results/preferences/README.md) and [P2, adding public feedback](../results/conditioning/README.md). Both include per-seed counts and transitions on identical failed programs.

For [P3's data audit](../results/anchor/data-audit.json), we ran 7,623 distinct programs on 563 recovered training problems. This removed 5 of 1,984 repair rows and 45 of 2,048 preference pairs. Restricting both pools to eligible training problems and dropping incomplete batches left 1,824 repairs and 1,840 pairs. The [rebuild script](../../../examples/verified_preferences.py) reproduced each training file byte for byte from the local verdicts. A disagreement with a historical label can reflect a change in the available tests.

In the [P3 development matrix](../results/anchor/matrix.json), solver reached 114 final passes, mixed 105 and anchor 109 out of 528. The [paired comparison of anchor with mixed](../results/anchor/paired-seeds.json) moved the final score by +0.76 percentage points, with a 95% interval of −1.27 to +2.94. The primary change was inconclusive. Solver advances by the ranking rule. It fixed 33 of 447 identical failures, compared with 34 and 35 for the other arms. See the [training counts](../results/anchor/training-counts.json) and [repair transitions](../results/anchor/repair-transitions.json).

The [P4 data audit](../results/expansion/data-audit.json) counts a further 304 pairs from new training attempts. Of these, 186 use a solution from the base, 79 from the earlier 3B adapter and 39 from a 7B teacher. The three [reconstructed pools](../../../examples/expand_preferences.py) have 2,144 rows each. The copy and observed arms differ in the rejected code on 333 historical rows. We held positive answers, instructions, case fingerprints and row order fixed between those two arms.

How many new problems did the 304 pairs actually add? We ran the [prepared-data check](../../../docs/experiments.md#check-what-supervision-each-stage-adds) on the exact SFT file followed by each preference file. SFT used 465 tasks. Preferences added 54 tasks in [P3](../results/anchor/coverage.json) and 148 in [P4](../results/expansion/coverage.json). Counting each problem once across both stages, coverage rose from 519 to 613, a gain of 94. The remaining new pairs come from problems already present in SFT or the original preferences.

A separate [overlap audit](../results/overlap/README.md) checks the fixed splits without using predictions or changing the catalogs.

The separate [matched SFT target study](../results/targets/protocol.md) tests how much it matters that the model wrote a correct program before seeing an error. Its results stay on the development set and are excluded from selection. See [how to run it](../../../docs/solution-sources.md).

## Check the training histories

The [training index](study-snapshots.json) covers **34 completed fits and 4,218 optimizer updates** in P1–P4. These total 23,564 seconds (6.55 A100 device-hours) on the successful single-GPU jobs. This includes model loading and checkpoint writing. It excludes earlier training, interrupted attempts, generating answers, data preparation, judging and other experiments. Some jobs overlapped and the studies ran at different times. The total counts each successful job separately.

| New training jobs | Fits | Updates | Source snapshot |
| --- | ---: | ---: | --- |
| P1 · DPO, RPO, SimPO | 9 | 1,152 | `p1` |
| P2 · mixed, public | 6 | 768 | `p2` |
| P3 · shared SFT plus three preference variants | 10 | 1,092 | `p3` |
| P4 · replay, copy, observed | 9 | 1,206 | `p3` |

P2 reuses the three P1 DPO fits. The index includes the new SFT parent shared by P3 and P4. P1 and P2 used a historical SFT parent outside this count.

The implementation evolved between studies. The `CodeForge-RL-0.3.0-study.zip` archive prepared for [release 0.3.0](https://github.com/zhujianxunshan/CodeForge-RL/releases) preserves the code staged for these fits, the 3B prediction entry point, 34 training configurations and all per-update histories. Use the current package to train new models. To inspect the records, save the ZIP in the repository root and run the following with Python 3.9 or later. No dependencies, extraction or code execution from the archive are required.

```bash
R=recipes/codeforge-coder-3b
python3 "$R/verify_study.py"
python3 "$R/verify_study.py" --archive CodeForge-RL-0.3.0-study.zip
```

The first command checks the run inventory, parents, training input digests across seeds and expected update counts. The second checks the entire ZIP and reconciles all 145 files with the archive inventory and the per-run histories with their configurations. `seconds` comes from timing the successful job externally. Model weights and private training inputs are excluded, so their recorded digests cannot recover or independently validate the original files.

## Which difference matters most?

On the 176 development tasks, rank each family by mean final solves across three seeds, breaking ties by first solves, then fewer first timeouts and a fixed order. Select one recipe from each study and one main family from P3 and P4. A shared recipe contributes one set of results. Lock all checkpoint hashes and the demonstration seed before scoring the [416 independent tasks](../results/external/README.md).

The [primary comparison](heldout.md) is the main family minus the matched P1 winner in final solve rate after at most one public-feedback retry. Report the original first answers, first timeouts and successful repairs of the same frozen base errors alongside that result. The paired interval resamples 285 contests, keeping the same training seeds together. It quantifies variation across contests, with seed variation visible in separate counts. The [65 transfer tasks](../results/transfer/README.md) come from previously explored collections and stay separate.

The [execution recheck](stability-plan.md) was added after observing disagreement between passing and timed-out programs on development tasks. It uses one judge worker and preserves every original score. A changed public observation might call for a new retry that was never generated. Report a range for those cases.

To check all six original files from this directory, run `shasum -a 256 -c SHA256SUMS` or `sha256sum -c SHA256SUMS`.

### Recomputing the decisions

When the development matrices and the independent counts are present, pass `--verify-dev` and the 3B recipe directory to [heldout.py](../heldout.py). It recomputes all four family choices, the primary comparator and the demonstration seed before it loads test counts. It also compares the DPO control across the two studies and checks the six protocol digests. These aggregate checks cannot recover trial identities or validate model weights. Those checks require the original private files.

### Which problems changed outcome?

The [paired counts script](../paired_solves.py) checks how many solves the primary candidate gained and lost relative to P1. We added this diagnostic after seeing some development first answers, before scoring the independent catalog. It has no role in selection or the primary uncertainty calculation.

Pair the two policies by the same task, trial and training seed. For each seed, `own` is a 3 × 3 table whose rows are P1 and columns are the candidate. The categories in order are first pass, pass on retry and unsolved. The `fixed` table uses the same frozen base failures on both axes, ordered by unsuccessful then successful repair. Equal marginal totals need not mean the same programs were fixed. The script checks both axes against the contest totals. Only the private joins can establish whether the underlying task identities and failures matched.

## 中文导读

先比较三种偏好损失，再固定答案、改变错误反馈的比例。复判历史程序发现标签分歧后，重新筛选训练对，研究只给题面的正确答案监督能否减少首答退步，最后比较两种负例。一个是直接复制错误程序，另一个是模型确实修改过、但依旧未通过测试的程序。

新增 304 对偏好样本后，训练覆盖了多少新题？将 SFT 与偏好训练的题目合并去重，[P3](../results/anchor/coverage.json) 覆盖 519 题，[P4](../results/expansion/coverage.json) 覆盖 613 题。新增样本中有 94 道新题，其余 210 对来自已有训练题。

[训练索引](study-snapshots.json)列出四组研究中 34 次训练、4,218 次参数更新。成功的训练任务合计使用约 6.55 个 A100 卡时，包括加载模型和保存权重。生成答案、判题、早期训练和中断重试等单独计算。发布附件中另存三版实际使用的训练代码、配置和每次更新的损失记录，可用上文命令核查。

每个条件保留三个训练种子，开发集负责选方案。独立集只检验已锁定的方案。主指标为一次公开反馈重试后的最终通过率，同时报告首答、超时及同一批错误上的修复结果。不同研究之间训练数据可能变化，不能把整套方案的差异归因于单个损失项。
