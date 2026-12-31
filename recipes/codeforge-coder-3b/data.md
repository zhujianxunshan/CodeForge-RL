# Preparing training data for CodeForge-Coder-3B

[Back to the recipe](README.md) · [General-purpose builder](../../docs/data.md)

The original source pool contained 1,816 automatically gradable CodeContests training problems. A model produced 37,660 first attempts and 69,702 repair attempts across collection rounds. Programs assembled the candidate pools, ran checks, removed duplicates and selected examples. Historical submissions supplied one source of repair pairs. This is a record of how the original data were constructed. Only software and aggregate measurements are released.

## Choose an input route

For a new project, `codeforge build-data` consumes [judged trajectories](../../docs/data.md) and creates mixed first/repair SFT rows, failed states and lexical-token-matched preference pairs. That route works with the default trainer. The 3B research profile uses only repair SFT and a stricter, generated-token-matched DPO pool. This recipe accepts either preselected rows or verified pools that still need sampling.

Every new data source must have permission for the intended use and explicit `"split":"train"` labels. Separate a holdout before collecting generations. Prevent duplicates across splits by checking contest identity, normalized prompts, near matches and tests. The optional `--heldout` check covers exact IDs and whitespace-normalized text only. It supplements a broader dataset audit.

### Start from CodeForge outputs

For a training split, preserve the raw first predictions from `replay.py combine --stage first`. Independently execute the same programs twice with the same catalog and limits. Run these commands in the isolated judging environment. Set `R=recipes/codeforge-coder-3b` at the repository root.

```bash
for name in check1 check2; do
    codeforge judge --tasks private/training-tasks.jsonl --input private/raw-first.jsonl \
        --out "private/$name.jsonl"
done
python "$R/review.py" --raw private/raw-first.jsonl --original private/check1.jsonl \
    --repeat private/check2.jsonl --out private/reviewed
```

The review checks trial keys, problem text, case digests, source code, completion metadata and repeated verdicts. It exports a first-answer candidate pool in `first.jsonl` and at most one visible failure per training task in `states.jsonl`. Use `first.jsonl` as the DPO selector input below. For pre-scored trajectories that include a second attempt by the same student, add `--self-repairs` to export twice-confirmed repairs in `self.jsonl`. The operator must establish model identity and independent execution. Copied logs cannot establish either. The review path requires two stable judgments even for hidden-only negatives, which is stricter than the historical pool.

## 1. Sample repairs

Each JSONL row has `id`, `problem`, `split`, `code`, `feedback`, `target`, `verified` and `origin`. Set `verified` to true only for a public failure paired with an independently checked passing solution. The feedback contains the first public failure. Selectors inspect syntax and provenance fields offline. They trust supplied verdicts, so verify programs first on the isolated judge.

```json
{"id":"double","split":"train","problem":"Read an integer and print twice its value.","code":"print(3*int(input()))","feedback":"Input 2. Expected 4. Got 6.","target":"print(2*int(input()))","verified":true,"origin":"student-self"}
```

| Origin | Failed program | Verified target | Quota |
| --- | --- | --- | ---: |
| `student-self` | Student first attempt | Its own correction | 2,048 |
| `student-repairs-submission` | Historical submission | Student correction | 2,048 |
| `archived` | Historical submission | Similar passing submission | 4,096 |

```bash
R=recipes/codeforge-coder-3b
python "$R/curate.py" sft --pool private/verified-repairs.jsonl \
    --counts 2048 2048 4096 --out private/repairs.jsonl
```

Quota order establishes priority when the same failed program appears in multiple sources. Within each source, tasks are visited round-robin in deterministic hash order. The third and subsequent uses of the same target syntax tree are deferred. A shortfall fails explicitly. The portable selector derives failure keys from problem text and code. The legacy sampler used precomputed keys. Use the archived selected file to preserve the original order.

## 2. Prepare online GRPO states

Provide one row per distinct training problem, in the order to be used, with `id`, `problem`, `split`, `code` and `feedback`. The original run used 384 public failures. The feedback cannot refer to a hidden test. Supply a matching training catalog with nonempty `public` and `hidden` lists of string-valued `input` and `output` cases. Include permitted extra training checks in the hidden list. Keep all evaluation tests separate. Only the judge receives the checks during scoring. Passing all available training cases earns reward 1.

## 3. Select first-answer preferences

A candidate row has `id`, `problem`, `split`, `kind="first"`, `code`, `status`, `public_ok`, `verified=true`, `checks` and `tokens_out`. Use the generated token count recorded at inference. A positive must pass all training checks. The negative must run and receive `wrong_answer` on the same problem. Remove truncated or malformed answers, timeouts, runtime errors and inconsistent verdicts. Positive and public-failure candidates require at least two consistent judgments. The research pool allowed a single judgment for a wrong answer that passed public tests.

```bash
python "$R/curate.py" dpo --pool private/verified-first.jsonl \
    --limit 2048 --rounds 6 --out private/preferences.jsonl
```

Match lengths within a 1.4× ratio. For lengths `n` and `m`, minimize `abs(log(n/m)) + 0.001 * abs(n-m) - 0.16 * public_ok_negative`. Exclude negatives whose syntax tree occurs among the positives. Take at most one pair per task per round, without reusing a selected syntax tree. The archived pool had 1,852 public-failure negatives and 196 hidden-only negatives. The DPO prompt contains only the problem. Neither the tests nor their feedback are part of that prompt.

## 4. Convert, audit and prepare the three training stages

```bash
python "$R/prepare.py" --sft private/repairs.jsonl \
    --grpo private/states.jsonl --tasks private/training-tasks.jsonl \
    --dpo private/preferences.jsonl --heldout private/test.jsonl \
    --out private/prepared
```

The command accepts JSONL or gzip JSONL. It validates task identity, split, case fingerprints, state coverage and duplicate failures. It writes `sft.jsonl`, `grpo.jsonl`, `dpo.jsonl`, a catalog covering the GRPO states, and `audit.json` with input digests and aggregate counts. Supply that catalog only to GRPO unless you have a full catalog covering all other stages as well.

For preselected DPO data use `id`, `problem`, `split`, `target` and `rejected`. When available, `--evidence` takes aligned records with `id`, `split`, `problem_sha` and objects `target` and `rejected`. Each object contains `status`, `public_ok`, `confirmed`, `tokens_out`, `code_sha` and `ast_sha`. Hashes use SHA-256 of UTF-8 text. The converter checks text digests, verification flags, recorded lengths and uniqueness of the supplied syntax identifiers. Without that evidence, `audit.json` marks the generation-length check as unverified.

The converter recognizes five original exports by exact SHA-256 to restore their omitted training split tags. Unrecognized inputs must specify the split. For the original files, the audit covered 8,192 repair labels, 384 state prompts and 4,096 DPO completions. Their prompt tokens, labels, SFT edit weights and divergence positions matched the legacy encoding wherever applicable. No third-party training text is distributed here.
