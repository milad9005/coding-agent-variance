"""Label-free selection heuristics, v2: one definition of each rule, per-group gains saved.

Usage: selectors_v2.py "<parquet glob>" <gains.csv> <summary.json>
Eligible candidates: runs with a non-empty patch (crash-coded runs included: some of them pass).
If no run has a patch, every pick is a random run. Ties are broken by averaging over tied runs.
  largest  = most changed lines (+/- lines, headers excluded) in the full patch
  smallest = fewest changed lines
  random   = random eligible run
  medoid   = eligible run with the highest mean Jaccard similarity of edit units to the other eligible runs
Gain = success of the pick - mean success of the 5 runs. Writes one row per (config, task) group so that
other selectors (learned, LLM judges) can be compared on the same groups with paired, task-clustered bootstraps.
"""
import collections, csv, glob, json, os, random, statistics as st, sys
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch_tests import parse, jacc  # noqa: E402

PAT, OUT, SUMMARY = sys.argv[1:4]


def changed(p):
    return sum(1 for l in (p or "").splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---")))


groups = collections.defaultdict(list)
for path in sorted(glob.glob(PAT)):
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["agent_config_id", "instance_id", "run_index", "resolved", "model_patch"])
        for cfg, iid, ri, res, patch in zip(*(t.column(i).to_pylist() for i in range(5))):
            u, _ = parse(patch)
            groups[(cfg, iid)].append({"run": ri, "ok": int(res) == 1, "n": changed(patch),
                                       "empty": not (patch or "").strip(), "u": u})
groups = {k: sorted(v, key=lambda x: x["run"]) for k, v in groups.items() if len(v) == 5}


def pick_mean(runs, idx):
    return st.mean(runs[i]["ok"] for i in idx)


def argbest(cand, key):
    b = max(key(i) for i in cand)
    return [i for i in cand if key(i) == b]


rows = []
for (cfg, iid), runs in sorted(groups.items()):
    base = st.mean(x["ok"] for x in runs)
    cand = [i for i, x in enumerate(runs) if not x["empty"]] or list(range(5))
    sel = {
        "random": cand,
        "largest": argbest(cand, lambda i: runs[i]["n"]),
        "smallest": argbest(cand, lambda i: -runs[i]["n"]),
        "medoid": argbest(cand, lambda i: st.mean(jacc(runs[i]["u"], runs[j]["u"]) for j in cand if j != i)
                          if len(cand) > 1 else 0),
    }
    row = {"config": cfg, "instance_id": iid, "n_ok": sum(x["ok"] for x in runs), "oracle": max(x["ok"] for x in runs) - base}
    row.update({k: pick_mean(runs, v) - base for k, v in sel.items()})
    rows.append(row)

with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]))
    w.writeheader(); w.writerows(rows)

tasks = sorted({r["instance_id"] for r in rows})
by_task = collections.defaultdict(list)
for r in rows:
    by_task[r["instance_id"]].append(r)
rng = random.Random(0)
boots = [[rng.choice(tasks) for _ in tasks] for _ in range(2000)]
gap = st.mean(r["oracle"] for r in rows)


def mean_over(sample, key):
    xs = [r[key] for t in sample for r in by_task[t]]
    return sum(xs) / len(xs)


summary = {"n_groups": len(rows), "gap_pp": round(100 * gap, 2)}
for k in ("random", "largest", "smallest", "medoid"):
    vals = sorted(mean_over(b, k) / mean_over(b, "oracle") for b in boots)
    g = sorted(100 * mean_over(b, k) for b in boots)
    summary[k] = {"gain_pp": round(100 * mean_over(tasks, k), 2), "gain_ci": [round(g[50], 2), round(g[1949], 2)],
                  "share": round(mean_over(tasks, k) / gap, 3), "share_ci": [round(vals[50], 3), round(vals[1949], 3)]}
json.dump(summary, open(SUMMARY, "w"), indent=1)
print(json.dumps(summary, indent=1))
