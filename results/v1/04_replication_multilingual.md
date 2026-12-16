> **v1 report** of the first pre-registered tests (14–15 December 2026), kept for the record. Several of its conclusions were revised later; the paper (Appendix A) is authoritative.

# Replication on multilingual_2026_07 (2026-12-15)

Pre-registration: prereg/03_replication_multilingual.md. Data: 16 agent configs x 111 tasks x 5 runs (8,880 runs, non-Python languages). Same scripts with v2 language-aware rules; rerunning `python_spring2026` with v2 rules changed no number (taxonomy, process differences, omission and medoid results identical to v1).

**Result: C1-C6 all replicate under the pre-registered conditions.** Two sub-findings do not carry over (see "Does not replicate").

| Claim | Condition | Python | Multilingual | Verdict |
| :-- | :-- | :-- | :-- | :-- |
| C1 flakiness | flaky >= 15%, pass@5 - pass@1 >= 7 pp | 30.6%; 46.5 -> 61.2 (+14.8) | 35.6%; 49.6 -> 67.3 (+17.6) | replicates |
| C2 restarts | Luby - B1 at 2x < 0 with CI below 0; cutoff CI includes 0 or below | -13.95 [-17.1, -10.8]; 0.0 | -14.97 [-18.0, -12.0]; 0.0 | replicates |
| C3 run length | long vs short within 5 pp | 46.7 vs 45.4 | 49.4 vs 49.8 | replicates |
| C4 taxonomy | same-regions-different-content + extra regions >= 50%; disjoint <= 15% | 43.2 + 27.4 = 70.6%; 7.3% | 25.8 + 38.7 = 64.5%; 9.1% | replicates |
| C5 process | \|tested-after-last-edit difference\| <= 5 pp | -2.3 [-4.9, +0.2] | -1.9 [-4.8, +1.1] | replicates |
| C6 selection ceiling | best label-free selector recovers <= 50% of the gap (all pairs) | largest patch +2.6 of 14.8 (17%) | largest patch +2.0 of 17.6 (11%) | replicates |

## Does not replicate / shifts
- **Medoid (consensus) selection:** Python +6.3 [4.1, 8.5] on flaky pairs; multilingual +1.6 [-1.3, 4.6], not significant. Patch similarity: successes no longer agree more than failures (0.261 vs 0.268). Consensus selection is not a general effect.
- **Omission share:** 19.1% in Python (below the 20% rule, idea killed) but 23.3% in multilingual. The failure mix shifts by language: Python failures are mostly "right regions, wrong content" (43%), multilingual failures mostly "extra regions" (39%). Report the mix per dataset; do not claim one dominant failure type.
- **Crashes:** multilingual has almost none (3 prompt_too_long), so retry-on-crash equals a single run there.

## Selection baselines, multilingual (post hoc diagnostics)
Flaky pairs: largest patch +5.65 [1.8, 9.3], random non-crash +0.5, medoid +1.6 [-1.5, 4.6], smallest patch -5.0. All pairs: largest patch +2.0 [0.7, 3.3], medoid +0.6 [-0.5, 1.7].

## C7 correlated failures (checked after the main replication)
At matched pass@1 (~49.5%), 5 runs of one config vs 5 runs from 5 different configs (20,000 draws):
| Data | Configs | Same config pass@5 | 5 configs pass@5 | Gain |
| :-- | --: | --: | --: | --: |
| python_spring2026 | 28 | 64.6 | 73.7 | +9.1 |
| multilingual_2026_07 | 16 | 67.0 | 78.6 | +11.6 |
Replicates (no numeric condition was pre-registered for C7; reported as descriptive).
