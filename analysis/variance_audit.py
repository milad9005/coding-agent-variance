"""variance-audit: measure run-to-run variance of an agent on your own repeated runs.

Usage:
  python variance_audit.py runs.csv --out report_dir \
      [--config agent_config_id] [--task instance_id] [--run run_index] \
      [--success resolved] [--cost tool_calls] [--crash-col exit_status --crash-values error,init] [--k 5]

Input: one row per run. You need at least config, task and success columns, and >= k runs per
(config, task). A cost column (tool calls, seconds, dollars, tokens) enables the restart and run-length
checks. Output: report_dir/report.md plus the raw JSON of each check.

Checks (numbers in the paper come from the same code):
  C1 flakiness: share of (config, task) pairs with mixed outcomes; pass@1..pass@k.
  C2 restarts (luby2.py): expected success of cutoffs and Luby restarts vs retry-on-crash with fallback, at equal
     budget, over grids that include "never restart"; with the full curves. Needs k = 5.
  C3 run length: success of longer- vs shorter-than-median runs within flaky pairs, and of runs still running
     at the median.
  C7 diversity: k runs of one config vs one run from each of k configs, against an additive (no-interaction) null.
Costs are rescaled so that the overall median run costs 100 units, so dollars or seconds work as well as counts.
"""
import argparse, csv, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("runs"); ap.add_argument("--out", required=True)
ap.add_argument("--config", default="agent_config_id"); ap.add_argument("--task", default="instance_id")
ap.add_argument("--run", default="run_index"); ap.add_argument("--success", default="resolved")
ap.add_argument("--cost", default=None); ap.add_argument("--crash-col", default=None)
ap.add_argument("--crash-values", default="error,exit_context,init,missing_result_event")
ap.add_argument("--k", type=int, default=5)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
csv.field_size_limit(sys.maxsize)

crash_vals = set(a.crash_values.split(","))
tmp = os.path.join(tempfile.mkdtemp(), "runs.csv")
n = 0
costs = []
if a.cost:
    for r in csv.DictReader(open(a.runs)):
        try:
            costs.append(float(r[a.cost]))
        except (TypeError, ValueError):
            pass
med_cost = sorted(costs)[len(costs) // 2] if costs else 0
scale = 100.0 / med_cost if med_cost > 0 else 1.0
with open(a.runs) as fi, open(tmp, "w", newline="") as fo:
    w = csv.writer(fo)
    w.writerow(["instance_id", "agent_config_id", "run_index", "resolved", "exit_status", "tool_calls"])
    for r in csv.DictReader(fi):
        succ = str(r[a.success]).strip().lower() in ("1", "1.0", "true", "yes", "resolved", "pass", "passed", "success")
        crash = a.crash_col and r.get(a.crash_col, "") in crash_vals
        cost = ""
        if a.cost and r.get(a.cost) not in ("", None):
            cost = max(1, round(float(r[a.cost]) * scale))
        w.writerow([r[a.task], r[a.config], r.get(a.run, n), int(succ), "error" if crash else "completed", cost])
        n += 1

py = sys.executable
subprocess.run([py, "-I", os.path.join(HERE, "core_stats.py"), tmp, os.path.join(a.out, "core_stats.json"),
                "--k", str(a.k)], check=True, stdout=subprocess.DEVNULL)
core = json.load(open(os.path.join(a.out, "core_stats.json")))
def optional(script, out, *extra):
    """run a check; return its JSON, or None if the data cannot support it (too few configs, no costs...)."""
    r = subprocess.run([py, "-I", os.path.join(HERE, script), tmp, os.path.join(a.out, out), *extra],
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        print(f"[skipped {script}: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'failed'}]", file=sys.stderr)
        return None
    return json.load(open(os.path.join(a.out, out)))


div = optional("c7_null.py", "diversity.json", "--k", str(a.k))
luby = None
if a.cost and a.k == 5 and costs and sorted(costs)[len(costs) // 2] > 0:
    lr = optional("luby2.py", "restarts.json")
    luby = lr["pooled"] if lr and lr.get("n_configs") else None

c1, c3 = core["C1"], core["C3"]
L = [f"# Variance audit of `{os.path.basename(a.runs)}`", "",
     f"{c1['n_pairs']} (config, task) pairs, {c1['n_configs']} configs, {c1['n_tasks']} tasks, k = {a.k} runs each.", "",
     "| Check | Result | What it means |", "| :-- | :-- | :-- |",
     f"| Flakiness | {c1['flaky_share']}% of pairs flaky {c1['flaky_ci']}; pass@1..{a.k}: {list(c1['pass_at_k'].values())}; gap {c1['gap_pp']} pp {c1['gap_ci']} | the gap is the most selection or retries among these runs could recover |"]
if a.cost and "flaky_pairs" in c3:
    f = c3["flaky_pairs"]; h = c3.get("hazard_flaky", {}).get("1.0x")
    L.append(f"| Run length (flaky pairs) | longer runs {f['longer_pp']}% vs shorter {f['shorter_pp']}% (diff {f['diff_pp']} pp {f['diff_ci']})"
             + (f"; still running at the median: {h['still_running_minus_pair_mean_pp']:+} pp vs pair mean {h['ci']}" if h else "")
             + " | positive or zero means long runs are not failing runs, so cutting them will not help |")
if div: L.append(f"| Diversity | {a.k} runs of one config: {div['same_config_passk']}; one run from {a.k} configs: {div['mixed_passk']} "
         f"(gain {div['gain_pp']} pp {div['gain_ci']}); additive null {div['additive_null_gain_pp']} pp; excess {div['excess_over_null_pp']} pp "
         "| the excess is the part an additive model of config strength and task difficulty with independent runs does not reproduce |")
if luby:
    for b in ("2.0", "3.0"):
        f, l, b1 = luby[f"B={b}x F-B1f"], luby[f"B={b}x L-B1f"], luby[f"B={b}x B1-B1f"]
        L.append(f"| Restarts at {b}x median cost | best cutoff {f['delta_pp']:+} pp {f['ci95']}; best Luby {l['delta_pp']:+} pp {l['ci95']}; "
                 f"discarding crashed patches {b1['delta_pp']:+} pp | vs retry-on-crash keeping the crashed patch as fallback; negative = worse |")
open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
