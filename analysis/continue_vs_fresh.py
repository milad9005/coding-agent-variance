"""The decision a restart actually faces, from the replayed runs.

Usage: continue_vs_fresh.py <runs.csv> <out.json>
For budget B = m x (config median cost) and a cut point c x median: among runs still going at the cut (T > c),
compare P(the run itself succeeds within B) with P(one fresh run of the same pair succeeds within the remaining
B - cut), averaged over the pair's 5 runs as the fresh draw (run-weighted; no crash retry). Pairs with exactly 5
runs and a cost value. CIs: 95% bootstrap over tasks.
"""
import collections, csv, json, random, statistics as st, sys

csv.field_size_limit(sys.maxsize)
src, out = sys.argv[1:3]
pairs = collections.defaultdict(list)
for r in csv.DictReader(open(src)):
    if r.get("tool_calls") not in ("", None):
        pairs[(r["agent_config_id"], r["instance_id"])].append((float(r["tool_calls"]), r["resolved"] == "1"))
pairs = {k: v for k, v in pairs.items() if len(v) == 5}
med = {c: st.median(t for (cc, _), v in pairs.items() if cc == c for t, _ in v) for c in {c for c, _ in pairs}}
by_task = collections.defaultdict(list)
for (c, i), v in pairs.items():
    by_task[i].append((c, v))
tasks = sorted(by_task)


def stat(sample, m, cut):
    cont = fresh = n = 0.0
    for t in sample:
        for c, runs in by_task[t]:
            B, C = m * med[c], cut * med[c]
            for T, s in runs:
                if T > C:
                    cont += s and T <= B
                    fresh += sum(1 for T2, s2 in runs if s2 and T2 <= B - C) / 5
                    n += 1
    return 100 * cont / n, 100 * fresh / n, n


rng = random.Random(0)
boots = [[rng.choice(tasks) for _ in tasks] for _ in range(1000)]
res = {}
for m in (2, 3):
    for cut in (0.5, 1.0, 1.5):
        if cut >= m:
            continue
        a, b, n = stat(tasks, m, cut)
        d = sorted((lambda x: x[0] - x[1])(stat(s, m, cut)[:2]) for s in boots)
        res[f"B={m}x cut={cut}x"] = {"runs_still_going": int(n), "continue_success_pct": round(a, 1),
                                     "one_fresh_run_success_pct": round(b, 1), "diff_pp": round(a - b, 1),
                                     "ci": [round(d[25], 1), round(d[974], 1)]}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
