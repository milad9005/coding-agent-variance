> **v1 report** of the first pre-registered tests (14–15 December 2026), kept for the record. Several of its conclusions were revised later; the paper (Appendix A) is authoritative.

# Luby kill test: result (2026-12-14)

**Verdict: KILL.** Pre-registered rule (prereg/01_restarts_luby.md): Luby vs retry-on-crash (B1) at budget 2x median, pooled; kill if gain < 2 pp or CI includes 0.

Data: nebius/SWE-rebench-leaderboard-trajectories, python_spring2026 (CC-BY-4.0). 31 agent configs with >= 4 runs per instance (Claude Code, Codex, Cursor, and 28 swelike-py model configs), 110 instances, 5 runs each.

## Pooled result (mean over configs of per-instance paired delta vs B1, 95% bootstrap CI over instances)
| Budget | Single run (B0) | Fixed cutoff (F, cross-fit) | Luby (L, cross-fit) |
| :-- | --: | --: | --: |
| 1x median | -0.02 to 0 pp | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 2x median | -0.30 [-0.40, -0.21] | 0.0 [0.0, 0.0] | **-13.95 [-17.10, -10.84]** |
| 3x median | -0.68 [-0.88, -0.51] | -1.67 [-2.38, -1.01] | -14.13 [-17.68, -10.62] |

- Cross-fitting picked the largest cutoff in the grid (= no restart) for 30 of 31 configs, so F equals B1.
- Luby hurts because it aborts long runs that would have succeeded.

## Why (diagnostic)
- Within the same instance, runs longer than that instance's median succeed as often as shorter ones: 46.7% (n=6,475) vs 45.4% (n=10,560). Long runs are not "stuck" runs, so there is nothing for a restart to rescue.
- Across instances, resolve rate falls with run length (51% below 0.5x median, 16% above 4x), but that is task difficulty, not a restart opportunity.
- Retrying only on detectable crashes (B1) is the best of the tested policies; it beats a single run by 0.3-0.7 pp.

## Limits
- Offline: a run truncated at c is assumed to fail if it had not finished by c; a run that knows its budget might behave differently.
- Budget is counted in tool calls, not tokens or dollars (not tested).
- Nogoods (carrying refuted facts across restarts) could not be tested offline. Without a restart benefit to build on, they would have to carry the whole effect on their own.
- One benchmark (SWE-rebench Python, 110 tasks).

## Reproduce
`python -I extract.py "data/*.parquet" runs.csv` (needs the 37 parquet files re-downloaded from Hugging Face), then `python -I luby.py runs.csv results.json`.
