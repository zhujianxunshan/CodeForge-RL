# Can the model solve both versions?

[Protocol](protocol.md) · [Catalog and digests](catalog.json) · [Task builder](../../../../examples/paired_specs/) · [Tests](../../../../tests/test_paired_specs.py)

In one version, the program must print the first position of the maximum number. In the other, it must print the last. The two examples have the same answers in both versions. A program that ignores the changed requirement can pass both examples but will fail at least one of the two hidden suites.

The 32 original pairs cover sequences, parameterized rules, strings and grids. Each version has two examples and 16 hidden inputs. The inputs are identical within a pair. Eight hidden inputs distinguish the rules and eight do not. Two implementations must agree on the answers. The primary count requires **the same checkpoint to solve both versions**, with one greedy attempt per version. See the [protocol](protocol.md) for the systems, timing, sampling unit and limitations.

## Regenerate the tasks

From a repository checkout with the package installed, run these commands on the trusted judge machine.

```bash
mkdir -p private
PYTHONPATH=examples python -m paired_specs --out private/specs.jsonl
codeforge validate --tasks private/specs.jsonl
```

The builder refuses to replace an existing file. Leave out `--out` to check the task digest alone. The ordered digest should be `0cbdde9db5a72af1ce05447507860a786a1a48e2ee7af7edd62e6c5f68b365ae`. The [catalog](catalog.json) pins the builder sources and full JSONL before the first generation. We also checked the two implementations on 9,600 additional inputs across the 32 rules.

Keep the builder and full cases off the inference host. Send only problem statements and their identifiers through the [first-answer workflow](../../../../README.md). Run generated programs only inside an isolated judge. These small, deliberately constructed examples are a diagnostic. Anyone can regenerate the answers, so avoid using this set to select checkpoints or to claim performance on unseen contests.
