# Run a post-training experiment

[Home](../README.md) · [中文操作指南](zh-CN.md) · [Example configurations](../examples/experiments/) · [Reading metrics](evaluation.md)

An experiment records one baseline, named checkpoints and a common evaluation budget. It asks how many first answers passed, how many failures a retry corrected, and which previously passing attempts were lost. Training and selection are optional.

## Pick the smallest workflow that fits

| Mode | Inputs | What runs |
| --- | --- | --- |
| `demo` | The packaged fixtures | Build three training pools, replay a teaching comparison and write a report |
| `replay` | Scored JSONL files and optional training logs | Check paired trials, recompute metrics, optionally select on dev and write a report |
| `live` | A local base, a task catalog and optional adapter or training files | Collect predictions, train, judge and compare the requested checkpoints |

The runner supports Linux and macOS. Install the core package with `python -m pip install .` at the repository root. It needs only Python 3.9+ for JSON experiments. For YAML use `python -m pip install '.[config]'`. For live training and inference use `python -m pip install '.[train,config]'` with a compatible PyTorch environment. Prepare [a dedicated Docker judge](judge.md) for any step that runs programs, including online GRPO. A run that only replays scores or trains on prepared SFT and DPO rows does not execute submissions.

```bash
codeforge init demo
codeforge experiment --config demo/experiment.json --dry-run
codeforge experiment --config demo/experiment.json
```

Open `demo/runs/first/report/report.html` locally. The demo builds data from three training tasks. Its two dev attempts illustrate a control that repeats a wrong program and a recorded retry that fixes it. The bundled test task stays out of this comparison. The separate `codeforge demo` command exports all five tasks for inspection.

## Choose the initial weights

The default training run starts a new LoRA on the local base. Set `starting_adapter` to a compatible local LoRA directory to collect training attempts with those weights and continue training from them. Omit `rank` when loading an adapter. A new optimizer starts at each stage. The evaluation baseline still uses the plain base unless you set `baseline_adapter`. Set both keys to the same directory to measure the incremental effect of continued training.

The [model profiles](training.md#choose-a-model-profile) support both chat tokenizers and plain base LMs. Use `collect.dpo_context` to choose the [preference prompt](data.md#use-public-errors-in-preference-pairs). Inside a DPO stage, `preference_loss` selects `dpo`, `rpo`, `simpo` or `dpop`. The [training guide](training.md) explains their scales. Each SFT or preference stage can opt into `micro_batch_tokens`. Keep that setting fixed across comparisons.

## Start from a task catalog

Use `codeforge init study --live --format yaml` for an editable one-stage template or copy [live.yaml](../examples/experiments/live.yaml) to an empty project. All relative paths are resolved against the configuration file. The template does not download weights or create your catalog.

1. Put local safetensors weights and the matching tokenizer under `study/models/base`. Set `profile: plain` if there is no chat template.
2. Prepare `study/tasks.jsonl` with disjoint `train` and `dev` entries in the [task format](collection.md). Keep evaluation cases off the generation host when machines are separate.
3. Review the plan before committing GPU time.

```bash
cfg=study/experiment.yaml
codeforge experiment --config "$cfg" --dry-run
codeforge experiment --config "$cfg" --until collect
cat study/runs/first/data/counts.json
codeforge experiment --config "$cfg" --resume --until train
codeforge experiment --config "$cfg" --resume
```

The paths above follow `init --live`. The checked-in two-stage example uses `runs/repair`. A single `codeforge experiment --config "$cfg"` on a new output runs through the report. Use fresh directories for changed settings.

**Dry runs** parse and validate the requested plan, load the catalog and prepared rows, and hash local inputs, including model weights. Hashing large weights can take time. A dry run does not create outputs, allocate GPU memory, tokenize every sequence, start Docker or predict how many training rows will pass. Check context length, model compatibility and available memory on the execution host.

**Collection** draws `collect.samples` first answers per training task, with at most one public-feedback repair each. Only an observable failure triggers a second attempt. The builder filters and deduplicates supervision into `data/sft.jsonl`, `data/dpo.jsonl`, `data/grpo.jsonl` and `data/review.jsonl`. A pool can be empty. DPO needs passing and wrong first answers for the same task. Check `data/counts.json` and start a new run with more diverse collection if needed.

**Training** follows the listed order. Each stage starts from the preceding adapter, with a new optimizer. A stage without an explicit `name` uses the method as its name. A repeated method needs a unique name. The first stage starts from the base. Entries in `checkpoints` are separate evaluation candidates and do not initialize the training chain. Use [individual train commands](training.md) to branch or start with an existing adapter.

**Evaluation** runs the base and every candidate on a single common split. The default strategy is `repair`. The alternatives are `rewrite` for public feedback without the failed program and `resample` for the original problem alone. Each candidate normally retries its own observable failures. Setting `fixed_repairs: true` also gives each candidate exactly the baseline's failed programs and feedback. The frozen verdicts avoid rerunning the first answers. A baseline with no eligible failures has no fixed-repair estimate.

### Use one checkpoint to solve and a second to repair

The fixed comparison also measures a practical two-stage policy. The baseline solves every problem. When its program fails a public test, a second adapter sees the failed code and public feedback. No action depends on a hidden verdict.

For a base solver and a trained repair adapter, start with [adapter.json](../examples/experiments/adapter.json). For an existing solver adapter, set `baseline_adapter` as in [two-stage.json](../examples/experiments/two-stage.json). This option only sets the evaluation control. Training still begins with the base model, and collection stays unchanged. All adapters must match the same base.

Read the results under `fixed.NAME` for the two-stage policy. The `current.final_rate` there uses the baseline's original first passes plus the second adapter's successful repairs, divided by all trials. The corresponding `baseline` uses the solver for both stages. The regular `comparisons.NAME` instead measures the candidate on its own first answers. The default selection rule uses the regular comparisons. An optional [fixed repair limit](#protect-repair-skill-while-improving-first-answers) also checks the frozen failures. Check retry timeouts and the cost of loading a second adapter when comparing options.

## Start from prepared files or an adapter

- For labeled data and an installed package, run `codeforge init fit --prepared`. It writes a [generic two-stage configuration and column mapping](import-data.md#import-labeled-sft-or-preference-data). Import your labels or put existing training files in `fit/private/`. The SFT adapter initializes DPO.
- [prepared.json](../examples/experiments/prepared.json) shows a separate GPU host running `--until train`. Use the [3B data schemas](../recipes/codeforge-coder-3b/data.md) for the two input files. This route needs neither a case catalog nor Docker. It checks the training split and record identity. Without a catalog it cannot verify held-out separation or test provenance on your behalf.
- [adapter.json](../examples/experiments/adapter.json) compares a local copy of the released 3B LoRA against the matching Qwen base. Download the adapter, base and tokenizer separately. Both inference and Docker judging take place locally in this workflow. Use the [batched recipe](../recipes/codeforge-coder-3b/README.md) for split GPU and judge hosts.

```bash
codeforge experiment --config prepared.json --dry-run --until train
codeforge experiment --config prepared.json --until train
```

Add `--check-tokens` to the dry run to validate the tokenizer, chat template and sequence lengths across **all prepared stages**. The [training extra](training.md) is required. The output adds a `token_budgets` object keyed by stage name, leaving the run fingerprint unchanged. This reads the base configuration and tokenizer once. It does not load weights, run a judge or write a run directory. The experiment still hashes the local weight files for reproducibility. When the data will be sampled during collection, check lengths with [`train --dry-run`](training.md#check-token-lengths-before-loading-weights) after building the pools.

If only the tokenizer and `config.json` are available locally, use [`--dry-run --until train --tokenizer-only`](training.md#check-token-lengths-before-loading-weights). This prints the same per-stage budgets, skips all model and adapter weight checks, and omits the run fingerprint. A real launch, resume or regular dry run always checks the weight files.

### Check what supervision each stage adds

For prepared files, the dry run and the new run's `run.json` include a `prepared_data` summary. Inspect it before setting the training budget. The basic check needs no training extras. In the [two-task import example](import-data.md#import-labeled-sft-or-preference-data), DPO has `new_tasks: 0` and `targets_seen_earlier: 2`. The DPO pairs add negatives for the same answers the model already saw in SFT.

| Counter | Interpretation |
| --- | --- |
| `first`, `repair` | Rows by prompt after any SFT context change. Counts ignore epochs. |
| `first_only_tasks`, `repair_only_tasks`, `both_tasks` | Disjoint groups of task IDs in the stage. A repair can have the same correct target as a first answer. |
| `new_tasks` | Distinct tasks absent from all previous stages. |
| `unique_targets`, `targets_seen_earlier` | Distinct task and target-program pairs in this stage and how many already appeared in an earlier stage. GRPO states have no supervised target. |
| `rejected_copies` | Preference rows whose rejection exactly repeats the failed program in the repair prompt. |
| `extra_problem_prompts` | Additional problem-only likelihood terms for repair rows under RPO with `rpo_anchor: problem`. These do not add preference pairs. |
| `missing_case_hashes` | Rows without an explicit test fingerprint, even if a separate task catalog was supplied. |

At the top level, `targets_also_rejected` counts distinct task and program pairs seen in both roles anywhere in the plan. Equality uses the same ID and exact program text, including whitespace. Review these cases before training. A relative preference can depend on context, while an execution label can change if a test suite changes. The summary neither drops examples nor executes any program. To test labels, use [verify-data](verify-data.md).

All stages must use prepared files together or share a newly collected pool. The `coder-3b` training profile requires prepared files, one epoch, rank 16 and complete batches. It accepts first answers, repairs or both for SFT. Its GRPO inputs are repair states. Prebuilt GRPO still requires training cases and an isolated judge. The default profile accepts both first-answer and repair supervision.

## Replay existing runs

Bring each scored JSONL together with its matching `.meta.json`. The [full replay example](../examples/experiments/replay.json) reads the outputs from [live.yaml](../examples/experiments/live.yaml) when both configs are in the same directory. Remove `fixed` if the baseline had no eligible failures. Save the following minimal configuration as `replay.json`.

```json
{
  "version": 1,
  "mode": "replay",
  "output": "runs/review",
  "baseline": "judged/base.jsonl",
  "checkpoints": {"tuned": "judged/tuned.jsonl"},
  "evaluation": {"split": "dev", "strict": true, "bootstrap": 2000, "seed": 17},
  "select": {"metric": "final_rate", "max_first_drop_pp": 0, "max_timeout_increase_pp": 0}
}
```

```bash
codeforge experiment --config replay.json --dry-run
codeforge experiment --config replay.json
```

A replay never loads weights, generates new answers or runs the supplied programs. Use `records` to build train-only pools from separate judged training trajectories. Map checkpoint names under `fixed` to additional scored files with the baseline's exact first verdicts, eligible rows and feedback. Map training stage names under `training` to `training.json` files. Only the method, step count and numeric per-batch loss or rollout counts enter the imported curves. The names are labels supplied by the operator. Verify independently that a log belongs to the checkpoint in question.

When working with older records, omit `select` and use `strict: false` for a descriptive comparison. Missing evidence is reported. A stale sidecar, shifted task or altered test fingerprint is an error. Keep unknown settings unknown.

A fixed replay also checks known adapter fingerprints. The solver must match the baseline's first stage and the repairer must match the named candidate's retry stage. An explicit `null` means the bare base. Older files may omit identity fields. Their model labels still require independent verification.

## Choose a checkpoint without tuning on test

The optional `select` section requires `split: dev`, `strict: true` and matching retry strategies with one checkpoint per run. Runs collected with a separate [retry adapter](collection.md#use-a-different-adapter-for-retries) are suitable for policy comparisons. Live training always evaluates on dev. To measure a frozen adapter on test, use a separate evaluation-only config with `evaluation.split` set to `test` and no `select`, `collect` or `stages`.

All thresholds are **percentage points relative to the same baseline**. The candidate must improve `metric` by a positive amount meeting `min_gain_pp`. Its first-pass rate may fall by at most `max_first_drop_pp`, and its first-attempt timeout rate may rise by at most `max_timeout_increase_pp`. The three limits default to zero. If none qualify the baseline stays selected. Ties favor higher first-pass rate, then fewer timeouts, then lexicographic name order.

The default metric is `final_rate`. Other choices are `first_rate`, `coverage` and `final_coverage`. The decision uses observed point estimates. Use the paired intervals and lost tasks to assess uncertainty. This policy does not test significance or account for searching many candidates. It writes a recommendation and never deploys, deletes or replaces weights.

### Protect repair skill while improving first answers

A new solver can show a higher final score while losing the ability to correct the same errors. If that loss matters, add `max_fixed_repair_drop_pp` under `select`. Set the limit before examining development results. For a live experiment with greedy decoding, the following sections require better first answers, no extra first-answer timeouts and no drop on the baseline's repair tasks.

```json
{
  "evaluation": {"split": "dev", "fixed_repairs": true, "temperature": 0},
  "select": {"metric": "first_rate", "max_fixed_repair_drop_pp": 0}
}
```

The repair measurement averages each problem's success rate across its eligible baseline failures, then gives every affected problem equal weight. For example, if a candidate loses one repair on a problem with ten failures and gains one on a problem with just one failure, the raw number of repairs is unchanged. Across those two problems the mean rises by 45 percentage points. Use `0.5` to tolerate a drop of up to half a point. Omitting the key leaves repair performance out of selection.

- In live mode enable `evaluation.fixed_repairs` with the repair strategy. With no observable baseline failures the limit cannot be evaluated, so the baseline stays selected.
- In [replay mode](../examples/experiments/replay.json) use `strict: true` on `dev` and provide one `fixed` file for each checkpoint. This option needs explicit LoRA identities in the decoding metadata. The frozen solver must be the baseline and the new repairer must be the named checkpoint.
- Inspect `selection.decisions.NAME.fixed_repair_delta_pp` in `report.json`. A negative change means fewer repairs after averaging across tasks. The reasons `fixed_repair_drop` and `fixed_repair_unavailable` identify a drop beyond the limit or missing opportunities. A positive difference still needs independent evaluation.

## Recovery and outputs

| Artifact inside `output` | Purpose |
| --- | --- |
| `run.json` | Initial plan, input fingerprint and package version |
| `collection/rows.jsonl`, `data/` | Scored training attempts and the generated supervision pools |
| `data/audit.json` | Source and retained counts, SFT composition, task overlap and missing case fingerprints |
| `train-NAME/adapter/` | PEFT files and `training.json` with step history and adapter hashes |
| `base/`, `eval-NAME/` | First answers and each run's own retries |
| `frozen/`, `retry-NAME/`, `fixed-NAME/` | Baseline first verdicts, raw retries and scored fixed-failure results |
| `report/report.html` | Self-contained, script-free report with outcome distributions, regressions and training curves |
| `report/report.md`, `report/report.json` | Text review and machine-readable details, including task IDs gained or lost |

Keep one writer per output directory. `--resume` checks input fingerprints and completed stage files. Collection continues from saved trials. By default, an interrupted training stage restarts from its original parent and a fresh optimizer. Keep the original model, inputs, config and output directory together during recovery.

### Resume inside a training stage

Add `checkpoint_every` to each SFT or preference stage **before** starting a live experiment. Set it to a positive number of global optimizer updates. For example, these two stages save at steps 25, 50 and so on, plus the final update.

```json
[
  {"method": "sft", "batch": 8, "checkpoint_every": 25},
  {"method": "dpo", "batch": 8, "preference_loss": "rpo", "checkpoint_every": 25}
]
```

After interruption, repeat the command with `--resume`. The runner restores the latest completed snapshot, reshuffles from the original seed and skips the updates already recorded. DPO, RPO and DPOP recompute the frozen reference scores from the original parent before restoring the trained weights. Progress since the last snapshot is repeated. If interruption occurs before the first snapshot, the stage starts over.

Each running stage keeps one private `.train-NAME.safetensors` file in the run directory with the trainable weights, AdamW state, worker RNG states and numeric history. A new file replaces it only after a successful write. Allow space for two such files during replacement. The runner verifies the checksum and stage identity before loading, then removes the recovery file after committing the adapter. Use the same device count, software and inputs. Changes in hardware, kernels or reduction order can still change numerical results. GRPO and the standalone `train` command save at stage boundaries only.

The HTML report omits source programs, statements, feedback and test cases by default. `evaluation.include_code: true` enables up to three bounded repair diffs per candidate. The teaching config enables it only for hand-written fixtures. Treat the full run directory as private. Check your labels and any code snippets before sharing a report.

## Version 1 settings

Unknown keys, duplicate fields, invalid numbers and YAML aliases are rejected. Use plain JSON or safe YAML up to 256 KiB. Use paths to local files, with no shell substitutions. Stage and checkpoint names start with a lowercase letter and contain up to 48 lowercase letters, digits, hyphens or underscores. The names `base`, `baseline` and `current` are reserved.

| Section | Keys |
| --- | --- |
| Common | `version: 1`, `mode`, `output`, `evaluation` |
| Live | `model`, `device` (`auto`, `cpu` or `cuda`), `profile`, `tasks`, `baseline_adapter`, `starting_adapter`, `checkpoints`, `collect`, `stages`, `judge`, `select` |
| Replay | `baseline`, `checkpoints`, optional `records`, `training`, `fixed` and `select` |
| `collect` | `samples` (4), `temperature` (0.75), `max_new_tokens` (768), `seed` (17), `per_task` (6), `max_ratio` (1.4), `sft_source` (`mixed`, `first` or `repair`), `dpo_context` |
| `stages[]` | `name`, `method`, `data`, `epochs`, `lr`, `batch`, `seed`, [`deterministic`](training.md#request-deterministic-training-operations), `max_length`, `rank` on the first stage only |
| Method-specific | SFT uses `edit_weight`, `copy_penalty` and optional `sft_context`. SFT and preference stages accept `devices`, `micro_batch_tokens` and `checkpoint_every`. DPO uses `beta`, `preference_loss` and the applicable `rpo_alpha`, `rpo_anchor`, `dpop_lambda` or `simpo_gamma`. GRPO uses `samples`, `temperature` and `max_new_tokens` |
| `judge` | `image` (`python:3.12-alpine`), `timeout` (3 seconds per case) |
| `evaluation` | `bootstrap` (0 or 100–10,000), `seed` (17), `include_code` (false), plus `split`, `strict` and optional `pass_at` outside demo |
| Live evaluation | `samples` (1), `temperature` (0.75), `max_new_tokens` (768), `strategy`, `fixed_repairs` (false) |

Use `{"method": "sft", "data": "repairs.jsonl", "sft_context": "balanced"}` for one arm of a [matched prompt experiment](training.md#hold-the-target-programs-fixed). Other arms use `repair` and `problem`. Start three separate runs from the same base. Listing them as three stages would train one adapter sequentially. With live collection, omit `data` and set `collect.sft_source` to `repair`. Reusing a single prepared file keeps the targets identical across runs.

Set `"pass_at": [1, 2, 4]` under `evaluation` to include [sampled first-answer budgets](evaluation.md#sampled-first-answers) in the report. For live runs this example requires `"samples": 4` or more and a positive temperature. Replays require the original decoding metadata. This optional diagnostic does not affect checkpoint selection.

For a complete local integration check, install the training extra and prepare an isolated judge. Run `sh examples/check_experiment.sh` from the repository root. It creates a tiny CPU-only model, exercises collection and resume, runs SFT → DPO → GRPO, and checks the adapter lineage and report. The toy model has memorized two programs for one exercise. Its scores have no research significance.
