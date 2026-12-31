> This sample replays ten hand-written attempts on five toy problems. It demonstrates the report format.

# CodeForge evaluation

First and final success count each trial once. Coverage counts tasks with at least one correct first answer. A dash indicates zero eligible observations.

## Train

| Run | Tasks | Attempts | First | Final | Coverage | Timeouts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 3 | 6 | 33.33% | 50.00% | 66.67% | 0.00% |

| Run | First passes | Hidden-only failures | Repairs tried | Extra passes | Repair by task | Unchanged code |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 2 | 2 | 2 | 1 | 50.00% | 50.00% |

## Dev

| Run | Tasks | Attempts | First | Final | Coverage | Timeouts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 1 | 2 | 50.00% | 100.00% | 100.00% | 0.00% |

| Run | First passes | Hidden-only failures | Repairs tried | Extra passes | Repair by task | Unchanged code |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 1 | 0 | 1 | 1 | 100.00% | 0.00% |

## Test

| Run | Tasks | Attempts | First | Final | Coverage | Timeouts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 1 | 2 | 50.00% | 50.00% | 100.00% | 0.00% |

| Run | First passes | Hidden-only failures | Repairs tried | Extra passes | Repair by task | Unchanged code |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 1 | 1 | 0 | 0 | — | — |

## Reading these results

Final success retains correct first answers and adds successful repairs. Repair by task gives each retried task equal weight. Timeouts refer to first answers. Changes are descriptive and may reflect sampling variation. Check that prompts, tests and decoding budgets match across runs.
