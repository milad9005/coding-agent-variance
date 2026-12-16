# Third dataset, different domain: Terminal-Bench 2.0 leaderboard (pre-registration, written before fetching any labels, 2026-12-15)

Data: Hugging Face `harborframework/terminal-bench-2-leaderboard` (Apache-2.0), `submissions/terminal-bench/2.0/<agent>__<model>/<job>/`. Each submission ran every task at least 5 times (the leaderboard rule). Tasks are terminal tasks (build, debug, data, security, ML ops), not GitHub issues, and there are no patches. So only the claims that need outcomes and run cost can be tested: C1, C2, C3, C7. C4, C5 and C6 need patches or process logs in our format and are out of scope here.

## Units and cleaning
- Config = submission folder (agent and model). If a folder has several jobs, trials are pooled per (config, task).
- A trial counts if the job's `result.json` lists it under a reward value. Trials with no reward (infrastructure errors such as sandbox failures) are dropped. Agent timeouts have reward 0 and count as failures (the agent ran out of its budget).
- Reward is binary success if it equals 1.0; any other value is failure. If a submission has non-binary rewards, we report how many.
- A (config, task) pair is used if it has at least 5 counted trials; we use the first 5 trials in name order (names are random IDs, so this is an arbitrary but fixed choice). Configs with fewer than 30 usable tasks are dropped.
- Wall time per trial = `finished_at - started_at` of the trial's `result.json` (fetched per trial, needed for C2 and C3 only).

## Replicates if
| Claim | Condition |
| :-- | :-- |
| C1 flakiness | flaky share >= 15% of usable pairs, and pass@5 - pass@1 >= 7 pp |
| C2 restarts | pooled Luby - B1 at 2x median budget < 0 with 95% CI below 0 (same exact simulation as `luby.py`, wall time as the cost) |
| C3 run length | within-task resolve rate of longer-than-median trials is within 5 pp of shorter trials |
| C7 correlated failures | at matched pass@1, pass@5 of 5 runs of one config < pass@5 of 5 runs from 5 different configs, with the 95% CI of the gain above 0 |

C2 and C3 have a known confound on this benchmark: trials stop at a hard timeout, so failed trials pile up at the cap. We report the share of timed-out trials and also rerun C3 with timed-out trials removed. If per-trial times cannot be fetched for most trials, C2 and C3 are reported as not tested.

## Deviations (logged 2026-12-15, after the C1/C7 label results; before any C2/C3 result)
- Infrastructure errors (EnvironmentStartTimeoutError 12, VerifierTimeoutError 8, RuntimeError 5, InfraBootstrapFailure 1; none passed) are dropped instead of counted as failures. Agent timeouts stay as graded runs (676 of 4,142 passed: the verifier grades the state at timeout). NonZeroAgentExitCodeError is an agent-observable crash (148 of 220 passed); the restart simulation keeps its patch as a fallback (luby2.py).
- Task names are normalized ('.' to '-'): install-windows-3.11 and install-windows-3-11 are one task.
- Cost for C2/C3 is agent execution time when available, not total trial time (which includes setup and verification).
- 26 of 73 configs pool several jobs; a single-job sensitivity (the largest job per config) is reported next to the main result.
- C7 is reported against the additive null (c7_null.py) in addition to the registered CI-above-0 condition, which cannot fail under heterogeneity.
