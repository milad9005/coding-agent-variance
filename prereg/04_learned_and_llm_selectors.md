# Two stronger selectors: pre-registration (written before any run, 2026-12-15)

C6 says label-free selection among a config's 5 runs recovers at most a small part of the pass@1 to pass@5 gap. The five selectors we tried so far were simple heuristics, the best being "largest patch" (+2.6 of 14.7 pp on python, +2.0 of 17.6 on multilingual). The open question is whether a stronger selector closes the gap. We test two.

## M1: learned selector (cross-fitted)
- Per-run features already in `data/derived/<config>/{features,runs}.csv`: patch size (src lines, hunks, files), test/doc files touched, empty patch, crash/exit status, tool calls, edit calls, test runs, tested-after-last-edit, repro script, steps, cost, tokens, wall time. Each is also given as its within-group rank (0 to 1) among the 5 runs of the same (config, task).
- Models: L2 logistic regression and gradient-boosted trees (scikit-learn defaults, `random_state=0`). No config or task identifiers as features.
- Training labels come only from other tasks: 5-fold cross-fitting with folds grouped by `instance_id`. The selector picks the run with the highest predicted score in each group (ties: average).
- This is "label-free at deployment": it needs labelled history from other tasks, not tests for the task at hand.

## M2: LLM judge
- Input: the task's issue text (first user message of the trajectory, as the agent saw it) and the deduplicated non-empty patches of the 5 runs, labelled A..E in a random order (seed 0). Each patch is truncated to 12,000 characters. No tests, no test results, no trajectory.
- Instruction: pick the patch most likely to resolve the issue and pass the hidden tests. Output JSON `{"pick": "<label>"}`.
- Judges: Claude Sonnet 5.5 (`claude -p`) and an OpenAI model via Codex (`gpt-6.2-sol`, reasoning effort medium). Same prompt for both.
- Sample: only flaky groups matter (in a group where all runs pass or all fail, every pick gives the same outcome). We draw 240 flaky groups per dataset, stratified by config (seed 0). If a group's distinct patches are identical in outcome after dedup, it is kept as is.
- Overall gain = (share of groups that are flaky) x (mean gain on flaky groups), so it is comparable to the gap on all pairs.

## Metric (both methods)
Gain = success of the picked run minus the group's mean success (the expected value of a random pick), averaged over groups, with a 95% bootstrap CI over groups (2,000 resamples). Recovered share = overall gain / (pass@5 - pass@1).

## Decision rule
- C6 holds as written if, on both datasets, every method's recovered share has its 95% CI upper bound <= 50%.
- C6 is revised if any method's recovered share has a CI lower bound > 50% on both datasets. The claim then becomes "heuristics recover little; method X recovers Y%", and the method moves into the recommendations.
- Anything in between is reported as "partial": the paper states the point estimate and CI and does not claim a ceiling.
- Each method is also compared with "largest patch" on the same groups (paired bootstrap of the difference).

## Known risks, written down now
- The judge models share families with some of the agents (Claude, GPT). We report the gain separately on groups whose agent family matches the judge.
- Issue texts and patches are public (SWE-rebench, 2026 tasks); contamination is unlikely for tasks created after the judges' training cutoffs, but we cannot rule it out.
- Truncation at 12,000 characters may hurt very large patches; we report how many patches were truncated.

## Deviation (logged before any result, 2026-12-15)
scikit-learn's scipy binary does not load on this macOS version. M1's two models are implemented in numpy instead, with the same intent: L2 logistic regression (IRLS, lambda = 1) and gradient-boosted decision stumps (logistic loss, 300 rounds, learning rate 0.1, thresholds at feature deciles). Everything else is unchanged.

## Addendum: contamination control judge (2026-12-15, before the judge runs finished)
Disclosure: added after an interim look at 84 of the 240 Python groups, where the Sonnet 5.5 judge recovered about half of the gap. Because SWE-rebench tasks (2026-03 to 2026-06) may be in the training data of 2026 judges, a judge could recognize the upstream fix rather than reason about the patches.
- Control judge: Claude Opus 4.5 (released 2025-11-24), which cannot have seen any task in either dataset. Same prompt, same 240 groups per dataset.
- Reading: if the control judge's recovered share is within the CI of the Sonnet 5.5 judge's share, contamination does not explain the gain. If the control's share is near zero while Sonnet 5.5's is large, the Sonnet 5.5 result is reported as possibly contaminated and is not used for the C6 decision.
- The C6 decision rule (prereg above) is applied to the control judge and the two pre-registered judges alike; the paper reports all three.
