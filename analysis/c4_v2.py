"""C4 v2: where failed runs edit, against a success-vs-success noise baseline.

Usage: c4_v2.py "<parquet glob>" <out.json>
For each flaky pair with >= 2 successes, compare a run's edited regions (file + hunk context; source files only,
generated/vendored/cache paths removed) with a reference set of successful runs of the same pair:
  - a success is compared with the other successes (leave one out, n_succ - 1 runs);
  - a failure is compared with a random subset of n_succ - 1 successes (same reference size).
Indicators per run (not mutually exclusive): disjoint (no region in common with the reference union),
missing (lacks a region that at least half of the reference runs edit), added (edits a region no reference run
edits), exact (same regions as that half-majority core). Reported: failure share, success share, difference,
95% bootstrap CI over tasks.
"""
import collections, glob, json, os, random, re, sys
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch_tests import parse  # noqa: E402

PAT, OUT = sys.argv[1:3]
JUNK = re.compile(r"(^|/)(\.gocache|\.cache|vendor|node_modules|dist|build|target|__pycache__|\.venv|venv|"
                  r"third_party|generated|\.git)/|\.(lock|min\.js|map|pb\.go|snap)$|(^|/)(package-lock\.json|"
                  r"yarn\.lock|go\.sum|Cargo\.lock|poetry\.lock)$")

groups = collections.defaultdict(list)
junk_runs = 0
for path in sorted(glob.glob(PAT)):
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["agent_config_id", "instance_id", "resolved", "model_patch"])
        for cfg, iid, res, patch in zip(*(t.column(i).to_pylist() for i in range(4))):
            _, regs = parse(patch)
            clean = {r for r in regs if not JUNK.search(r[0])}
            junk_runs += len(clean) < len(regs)
            groups[(cfg, iid)].append({"ok": int(res) == 1, "r": clean})
groups = {k: v for k, v in groups.items() if len(v) == 5}
rng = random.Random(0)
rows = []  # (task, is_success, indicators)
pair_rows = []  # (task, {key: failed mean - success mean}) with leave-one-out-averaged references
for (cfg, iid), runs in sorted(groups.items()):
    succ = [x for x in runs if x["ok"] and x["r"]]
    fails = [x for x in runs if not x["ok"] and x["r"]]
    if len(succ) < 2 or not fails or len(succ) == 5:
        continue

    def ind(x, ref):
        cnt = collections.Counter(r for y in ref for r in y["r"])
        core = {r for r, c in cnt.items() if c >= len(ref) / 2}
        union = set(cnt)
        return {"disjoint": not (x["r"] & union), "missing": bool(core - x["r"]),
                "added": bool(x["r"] - union), "exact": x["r"] == core}

    for k, x in enumerate(succ):
        rows.append((iid, True, ind(x, succ[:k] + succ[k + 1:])))
    for x in fails:
        rows.append((iid, False, ind(x, rng.sample(succ, len(succ) - 1))))
    # pair-level contrast: every leave-one-success-out reference, averaged; pairs weighted equally
    loo = [succ[:k] + succ[k + 1:] for k in range(len(succ))]
    keys = ("exact", "missing", "added", "disjoint")
    fm = {q: sum(ind(x, ref)[q] for x in fails for ref in loo) / (len(fails) * len(loo)) for q in keys}
    sm = {q: sum(ind(x, succ[:k] + succ[k + 1:])[q] for k, x in enumerate(succ)) / len(succ) for q in keys}
    pair_rows.append((iid, {q: fm[q] - sm[q] for q in keys}))

by_task = collections.defaultdict(list)
for r in rows:
    by_task[r[0]].append(r)
tasks = sorted(by_task)


def shares(sample, key):
    f = [r[2][key] for t in sample for r in by_task[t] if not r[1]]
    s = [r[2][key] for t in sample for r in by_task[t] if r[1]]
    return 100 * sum(f) / len(f), 100 * sum(s) / len(s)


boots = [[rng.choice(tasks) for _ in tasks] for _ in range(2000)]
res = {"n_failed_runs": sum(not r[1] for r in rows), "n_success_runs": sum(r[1] for r in rows),
       "n_tasks": len(tasks), "runs_with_junk_regions_removed": junk_runs, "indicators": {}}
for key in ("exact", "missing", "added", "disjoint"):
    f, s = shares(tasks, key)
    d = sorted((lambda x: x[0] - x[1])(shares(b, key)) for b in boots)
    res["indicators"][key] = {"failures_pct": round(f, 1), "successes_pct": round(s, 1), "diff_pp": round(f - s, 1),
                              "diff_ci": [round(d[50], 1), round(d[1949], 1)]}
pt = collections.defaultdict(list)
for t, d in pair_rows:
    pt[t].append(d)
ptasks = sorted(pt)
res["pair_weighted"] = {"n_pairs": len(pair_rows)}
for key in ("exact", "missing", "added", "disjoint"):
    f = lambda smp: 100 * sum(d[key] for t in smp for d in pt[t]) / sum(len(pt[t]) for t in smp)
    bb = sorted(f([rng.choice(ptasks) for _ in ptasks]) for _ in range(2000))
    res["pair_weighted"][key] = {"diff_pp": round(f(ptasks), 1), "ci": [round(bb[50], 1), round(bb[1949], 1)]}
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))
