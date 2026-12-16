# Luby kill test: pre-registration (written before looking at results, 2026-12-14)

Data: nebius/SWE-rebench-leaderboard-trajectories, config python_spring2026 (CC-BY-4.0): 110 instances, 5 runs per instance for most agent configs. Per run: tool_calls (T), resolved (S), exit_status.

## Deployable policies (the agent cannot see hidden tests)
An attempt with cutoff c ends when the run submits/finishes (T <= c): then we stop and accept its outcome S, right or wrong. If T > c the attempt is aborted and a fresh, independent run starts. A run that ends with a detectable failure (exit_status in error / exit_context / init / missing_result_event) may also be restarted where the policy says so.
- B0 single: one run, truncated at budget B.
- B1 retry-on-crash: like B0, but a detectable failure starts a new run while budget remains.
- F fixed cutoff c (+ retry-on-crash).
- L Luby with unit u (+ retry-on-crash): attempt lengths u * (1,1,2,1,1,2,4,...).
Fresh restarts are modelled as independent draws (with replacement) from that instance's runs. Total budget B in tool calls per task.

## Budgets
B = 1x, 2x, 3x the config's median tool calls (all runs).

## Anti-overfitting
c and u are chosen on one half of instances and evaluated on the other half (2-fold cross-fit, instances split by a fixed hash), grid over multiples of the median.

## Statistics
Per config: paired difference in expected resolve rate per instance (policy minus B1), averaged over instances; 95% CI by bootstrap over instances (2000 resamples). Pooled across configs with >= 4 runs per instance: mean of per-config deltas, CI by bootstrap over instances (same instance resampled across configs).

## Kill rule (primary: Luby vs B1 at B = 2x median, pooled)
- KILL if pooled gain < 2 percentage points, or the 95% CI includes 0.
- Otherwise PASS to a live pilot (which also tests nogoods, not testable offline).

## Known biases
- Plug-in success of k independent draws from 5 runs underestimates 1-(1-p)^k (Jensen), so restart gains are, if anything, understated.
- "Resolved at T <= c" assumes a run truncated at c would not have submitted earlier; truncation of the transcript is not the same as a run that knew its budget.
- Nogoods (carrying refuted facts across restarts) cannot be tested offline.
