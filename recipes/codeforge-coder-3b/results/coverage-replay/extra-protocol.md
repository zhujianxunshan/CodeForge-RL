# How often do apparently correct programs fail new inputs?

This auxiliary check keeps the [P12 comparison](protocol.md), generation budget, models, test split and every original verdict fixed. We know which TACO reference programs passed the original cases and the sizes of the proposed suites. We have not seen any P12 model verdicts or executed any of the additional cases. No training or model selection uses this check.

## Choose the extra inputs before inference results

Use only the 240 tasks of the project holdout from the nine pinned TACO **training** shards. Use the [case sampler](../../../../examples/taco_extra_tests.py) and [candidate counts](extra-selection.json). Recover the same problem and original tests from each matching source row. Keep string inputs under 4,096 characters and outputs under 2,048, excluding blank and NUL-containing cases. Normalize whitespace for screening only. Exclude original inputs, substrings of the normalized question and conflicting token-level outputs for a duplicate input. Keep the raw first variant of duplicates that agree.

Protect normalized inputs of at least 12 characters from all 2,963 prior catalog entries, all 998 new eligible training problems, the entire primary holdout and earlier selected suites. Take up to 12 surviving cases per problem ordered by `digest(["p12-audit", case])` in the original shard order. The sampler found 2,671 candidate cases on 228 problems, including 218 with 12 each. An earlier inventory with fewer exclusions had 2,681 on 229 tasks. It was never executed.

- Primary holdout SHA-256 `dd49b1e90d2344ab393113523fe0505da24344155e56767bab1b63d79f54f726`.
- Candidate suites SHA-256 `31ccf0b1ea524658bc12fea5d0f0f77c8c7915df2d9ad5cff5a14a9b2f1fe4b6`.
- Previously selected reference programs, with new case digests, SHA-256 `194987ada00fc8cca86ae6de8699d4e014eefc0c29f1caff0c090b163d9c56ef`.

Use the same one reference per problem selected before primary evaluation. In the isolated three-worker Python judge require it to pass every additional case, with three seconds per case. If any case fails, omit the entire extra suite from the auxiliary check. Record all such exclusions by status. Keep the problem in the original denominator. No substitutions, revised expected answers or new tests after this point.

## Reuse the exact passing programs

Use [`codeforge audit-passes`](../../../../docs/evaluation.md) in the isolated judge with a single worker, the same image and the same per-case time limit. Include the original first, own-retry and fixed-retry passes from all 19 models, using the base retry for its own fixed pool. Deduplicate identical source on the same task and preserve its multiplicity in each policy. Do not generate a new retry after an additional failure. No model sees these inputs or the verdicts.

Report originally passing programs, coverage, failures and the count left after subtracting observed failures, for first, final and fixed passes. Keep the original denominators, including programs without extra tests. State how many passed both suites among those covered. An uncovered program has unknown status on new inputs. Neither a finite suite nor consistency with one reference proves correctness for all inputs. These are diagnostics on the same tasks, with no changes to primary estimates or support criteria.
