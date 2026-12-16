# Same Agent, Same Task, Different Outcome

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25291537.svg)](https://doi.org/10.5281/zenodo.25291537)

**What can a harness recover from coding-agent run-to-run variance?**
Milad Shabani ([ORCID 0009-0002-0721-5103](https://orcid.org/0009-0002-0721-5103)), Independent Researcher, 2026.
Paper: [paper/main.pdf](paper/main.pdf) · Preprint on Zenodo: [doi:10.5281/zenodo.25291537](https://doi.org/10.5281/zenodo.25291537)

When the same coding agent runs five times on the same task, it often succeeds in some runs and fails in others. This repository audits which simple harness policies recover that variance with the agent's model held fixed. The data are public leaderboard runs with five attempts per agent and task: two SWE-rebench sets (48 configurations, about 40 distinct scaffold-model setups) and the Terminal-Bench 2.0 leaderboard (67 configurations).

## Main findings
- 28-36% of (agent, task) pairs are flaky, and pass@5 exceeds pass@1 by 13 to 18 points. On a benchmark of about 100 tasks, telling two harness variants apart by 3 points takes 12 to 15 runs of each.
- No schedule-based restart (fixed cutoffs or Luby) beats letting runs finish at equal budget, on any dataset. Only visible failures, such as timeouts, are worth retrying.
- To pick one of five runs without executing tests:
  - Patch-size heuristics and learned selectors recover at most 16% of the gap.
  - 2026 LLM judges (Claude Sonnet 5.5, GPT-6.2), a newer generation than the agents they judge, recover 39-49%.
  - A judge released before the tasks (Claude Opus 4.5) recovers 26%, so part of the newer judges' advantage may come from exposure to the tasks or from strength.
- An agent's runs on a task are more all-or-nothing than its strength predicts. As a result, five runs of one agent cover fewer tasks than one run each of five agents.

## Layout
| Path | Contents |
| :-- | :-- |
| `paper/` | LaTeX source, figures, compiled PDF |
| `analysis/` | All analysis code. `run_all.sh` reproduces every number in the paper |
| `results/` | The paper's numbers as JSON, per dataset; `contamination/` for the judge contamination checks, `descriptives.json` for counts quoted in the text. `v1/` holds the reports of the first pre-registered tests (superseded where the paper says so) |
| `prereg/` | Analysis plans and logged deviations, written before the analyses they describe |
| `release/` | Derived per-run tables, LLM-judge inputs and picks, file-recall probe inputs and answers, and the judge tool audit |

## Reproduce
```bash
pip install -r requirements.txt
analysis/download.sh python_spring2026        # SWE-rebench parquet, about 470 MB
analysis/download.sh multilingual_2026_07     # about 190 MB
python analysis/tb2_fetch.py data/derived/tb2  # Terminal-Bench 2 per-trial results (slow; about 31k small files)
analysis/run_all.sh                            # every results/*.json and the figures
```
The download scripts are pinned to the dataset revisions used in the paper (SWE-rebench `ed7fa38`, downloaded 2026-12-14; Terminal-Bench 2 leaderboard `572b261`, fetched 2026-12-15); set `REV=main` for the latest data. The judge picks and probe answers are in `release/judge/`, so reproducing the numbers needs no LLM calls. Rerunning the judges (`analysis/judge_run.py`) or the probe (`analysis/memo_probe.py`) requires the Claude Code CLI or the Codex CLI. The v1 reports in `results/v1/` come from the v1 scripts (`luby.py`, `flaky.py`, `patch_tests.py`, `baselines.py`) and are not part of `run_all.sh`.

## Use the audit on your own agent
```bash
python analysis/variance_audit.py my_runs.csv --out report/ \
  --config agent --task task --success passed --cost tool_calls --crash-col exit_status
```
You need one row per run and five runs per (agent, task). The audit reports flakiness, pass@k, restart curves, run length on flaky pairs, and the diversity gain against an additive null.

## Data and licences
- Code: MIT (`LICENSE`).
- Derived data, figures and text: CC BY 4.0 (`LICENSE-CC-BY-4.0.md`).
- Source data:
  - SWE-rebench leaderboard trajectories (nebius/SWE-rebench-leaderboard-trajectories, CC BY 4.0).
  - Terminal-Bench 2.0 leaderboard submissions (harborframework/terminal-bench-2-leaderboard, Apache-2.0).
  - SWE-bench Verified (princeton-nlp/SWE-bench_Verified), used for the contamination control.
- `release/judge/*.items.jsonl.gz` and `release/judge/probe_*.items.jsonl` contain issue texts, agent patches and file lists from SWE-rebench and SWE-bench Verified, redistributed under their licences.

## Cite
```bibtex
@misc{shabani2026sameagent,
  author    = {Shabani, Milad},
  title     = {Same Agent, Same Task, Different Outcome: What Can a Harness Recover from Coding-Agent Run-to-Run Variance?},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25291537},
  url       = {https://doi.org/10.5281/zenodo.25291537},
  note      = {Preprint. Code and data: https://github.com/milad9005/coding-agent-variance}
}
```
