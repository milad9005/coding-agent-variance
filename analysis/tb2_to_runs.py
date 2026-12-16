"""Turn Terminal-Bench 2 trials.csv into the runs.csv schema used by core_stats.py and luby.py (prereg 05).

Usage: tb2_to_runs.py <trials.csv> <runs.csv> [--single-job]
v2 (logged in prereg 05): infrastructure errors (environment start, verifier timeout,
bootstrap, runtime) are dropped, not counted as agent failures; task names are normalized ('.' -> '-', which merges
install-windows-3.11 and install-windows-3-11); cost = agent execution time when present, else trial time;
--single-job keeps, per config, only the job with the most trials (sensitivity for pooled jobs).
- success = reward 1.0; trials without a reward are not in trials.csv (dropped upstream)
- first 5 trials per (config, task) in trial-name order; configs with < 30 usable tasks dropped
- tool_calls column = trial wall time in 10-second units (cost unit for the restart simulation)
- exit_status = "error" for exceptions other than AgentTimeoutError (detectable crash), else "completed"
- timed_out = "1" for AgentTimeoutError (used to rerun C3 without timed-out trials)
"""
import collections, csv, datetime as dt, sys

src, dst = sys.argv[1:3]
SINGLE = "--single-job" in sys.argv
INFRA = {"EnvironmentStartTimeoutError", "VerifierTimeoutError", "RuntimeError", "InfraBootstrapFailure"}


def ts(x):
    return dt.datetime.fromisoformat(x.replace("Z", "+00:00")).replace(tzinfo=None) if x else None


rows = collections.defaultdict(list)
nonbin = collections.Counter()
allrows = [r for r in csv.DictReader(open(src)) if r["exception"] not in INFRA]
if SINGLE:
    jc = collections.Counter((r["config"], r["job"]) for r in allrows)
    best = {}
    for (c, j), n in jc.items():
        if n > best.get(c, (None, -1))[1]:
            best[c] = (j, n)
    allrows = [r for r in allrows if r["job"] == best[r["config"]][0]]
for r in allrows:
    r["task"] = r["task"].replace(".", "-")
    if r["reward"] not in ("0.0", "1.0"):
        nonbin[r["config"]] += 1
    rows[(r["config"], r["task"])].append(r)
pairs = {k: sorted(v, key=lambda r: r["trial"])[:5] for k, v in rows.items() if len(v) >= 5}
per_cfg = collections.Counter(c for c, _ in pairs)
keep = {c for c, n in per_cfg.items() if n >= 30}
n_time = n_all = 0
with open(dst, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["instance_id", "agent_config_id", "run_index", "resolved", "exit_status", "tool_calls", "timed_out"])
    for (c, t), rs in sorted(pairs.items()):
        if c not in keep:
            continue
        for i, r in enumerate(rs):
            a, b = ts(r.get("agent_started_at")), ts(r.get("agent_finished_at"))
            if not (a and b):
                a, b = ts(r.get("started_at")), ts(r.get("finished_at"))
            sec = (b - a).total_seconds() if a and b else None
            n_all += 1; n_time += sec is not None
            exc = r["exception"]
            w.writerow([t, c, i, int(float(r["reward"]) == 1.0), "error" if exc and exc != "AgentTimeoutError" else "completed",
                        "" if sec is None else max(1, round(sec / 10)), "1" if exc == "AgentTimeoutError" else ""])
print(f"configs kept {len(keep)} of {len(per_cfg)}; pairs {sum(per_cfg[c] for c in keep)}; runs {n_all}; "
      f"with time {n_time}; non-binary rewards {dict(nonbin)}", file=sys.stderr)
