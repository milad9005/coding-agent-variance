> **v1 report** of the first pre-registered tests (14–15 December 2026), kept for the record. Several of its conclusions were revised later; the paper (Appendix A) is authoritative.

# Why do agents fail tasks they can solve? (2026-12-14)

Data: nebius/SWE-rebench-leaderboard-trajectories, python_spring2026 (CC-BY-4.0). 36 agent configs x 110 tasks; pairs with 5 runs: 3,509.

## Headroom
| Same agent, same task, 5 runs | share |
| :-- | --: |
| 0/5 solved | 38.8% |
| 1-4/5 solved ("flaky") | 30.6% |
| 5/5 solved | 30.6% |

pass@1 46.5%, pass@5 61.2%: about 15 pp is within the model's reach but lost to run-to-run variation. That is the ceiling for a harness change that does not make the model smarter.

## Taxonomy of the 2,593 failed runs in 1,074 flaky pairs (reference = successful runs of the same pair)
| Category | share |
| :-- | --: |
| Right files, wrong change (all edited source files also edited by some success) | **71.0%** |
| Crash / context exhausted | 12.5% |
| Right files + extra files | 10.6% |
| Wrong location (no source file in common with any success) | 5.0% |
| No source change | 1.0% |

Noise check: successful runs of the same pair almost always share a source file with each other (2,491 vs 4), so file-level location is a stable reference.

## Process features: failed minus successful runs of the same pair (non-crash, paired, 95% bootstrap CI)
| Feature | successes | difference |
| :-- | --: | --: |
| Tested after last edit | 69% | -2.3 pp [-4.9, +0.2] |
| Test runs | 9.2 | -0.24 [-0.55, +0.07] |
| Made a reproduction script | 30% | -0.1 pp [-2.2, +1.7] |
| Tool calls | 57.9 | -1.5 [-2.7, -0.3] |
| Source files edited | 1.81 | -0.08 [-0.31, +0.09] |
| Source hunks | 3.88 | -0.23 [-0.50, -0.04] |

Failed runs follow the same process as successful ones: they test as often, test after their last edit as often, and write reproduction scripts as often. Location is almost never the problem.

## Interpretation
Most within-reach failures are semantic: the agent edits the right file, verifies with its own tests, sees them pass, and submits a change that is still wrong. A harness that enforces process (test before submit, reproduce first) would target behaviour that failed runs already show. What is missing is information the agent's own tests do not give.

## Limits
- File-level only; function-level location not checked.
- Edit detection is incomplete for Codex (55% of runs) and Junie has no events, which weakens "tested after last edit" for those.
- We cannot yet split "wrong change" into incomplete fix (fail-to-pass tests still fail) vs regression (pass-to-pass tests break); the dataset has only resolved yes/no.
- One benchmark (SWE-rebench Python, 110 tasks).

Code: analysis/features.py, analysis/flaky.py. Output: results/python_spring2026/02_flaky_taxonomy.json.
