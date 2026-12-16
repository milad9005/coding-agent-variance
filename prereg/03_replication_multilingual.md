# Replication on multilingual_2026_07: pre-registration (written before download, 2026-12-14)

Data: nebius/SWE-rebench-leaderboard-trajectories, config `multilingual_2026_07` (8,880 runs; languages other than Python). Same scripts as the primary analysis, with v2 language-aware test/doc rules (`analysis/common.py`). The primary config `python_spring2026` is rerun with v2 rules into `results/python_spring2026/`; if any primary number moves by more than its CI half-width, report both versions.

A claim REPLICATES if all its conditions hold on multilingual; otherwise it is reported as "not replicated" (with numbers), and the paper scopes it to Python.

| Claim | Replicates if |
| :-- | :-- |
| C1 flakiness | flaky share >= 15% of pairs with 5 runs, and pass@5 - pass@1 >= 7 pp |
| C2 restarts | pooled Luby - B1 at 2x median < 0 with CI below 0; fixed cutoff - B1 at 2x median CI includes 0 or below 0 |
| C3 run length | within-instance resolve rate of longer-than-median runs within 5 pp of shorter runs |
| C4 taxonomy | "same regions, different content" + "extra regions" together >= 50% of non-crash failed runs with a source patch; wrong location (disjoint) <= 15% |
| C5 process | paired difference in "tested after last edit" between failed and successful runs has |mean| <= 5 pp |
| C6 selection ceiling | best label-free selector (any of the five in baselines.py) recovers <= 50% of the pass@1-pass@5 gap on all pairs |
| C7 correlated failures | not run here (needs >= 5 configs with 5 runs on all tasks; checked separately if available) |

If fewer than 5 configs have 5 runs per task, C1-C6 are computed on what exists and the sample sizes are reported.
