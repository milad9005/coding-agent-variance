# Omission and consensus kill tests: pre-registration (written before results, 2026-12-14)

Field: reliability of coding agents; turning run-to-run variance into gains with a fixed model.
Data: nebius/SWE-rebench-leaderboard-trajectories, python_spring2026 (CC-BY-4.0); final patch (`model_patch`) and `resolved` per run. Configs with 5 runs on a task. Source files only (tests, docs excluded; same rules as analysis/features.py).

## Patch representation
- Edit units: normalized changed lines, i.e. (file, "+"/"-", line with whitespace collapsed), ignoring blank lines and lines that are only comments.
- Regions: (file, hunk context from the `@@ ... @@ <context>` header, i.e. the enclosing function/class git reports; if empty, file plus hunk start line bucketed by 50).
- Patch similarity: Jaccard over edit units.

## Test 1: omission vs commission (flaky pairs, non-crash failed runs with a non-empty source patch)
- Core regions = regions edited by at least half of the successful siblings.
- Omission: the failed run's regions are a strict subset of the core regions (it edited only the right places but missed at least one).
- Report the shares of omission / same regions, different content / extra regions / disjoint.
- KILL the "completeness check before submit" idea if omission < 20% of these failures.

## Test 2: wrong-patch attractors and medoid selection (pairs with 5 runs)
- Attractor check: mean pairwise similarity among successful patches, among failed patches, and between the two groups, in flaky pairs.
- Medoid selection: pick the run whose patch has the highest mean similarity to the other 4 (ties averaged); runs with an empty source patch are never picked unless all are empty. Compare its resolve rate with the mean resolve rate of the 5 runs (= random pick).
- Primary: flaky pairs, pooled; secondary: all pairs.
- KILL "test-free consensus selection" if the gain over random pick is < 3 pp on flaky pairs, or the 95% bootstrap CI (over pairs) includes 0.
- Known prior art to cite either way: majority voting over normalized patches (Agentless), DEI.
