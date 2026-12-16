"""C5 v2: process differences between failed and successful runs of the same pair.

Usage: c5_v2.py <features.csv> <out.json>
Measurement validity: "tested after last edit" needs the last edit to be detected. Edit detection fails for many
Codex, Junie and SWE-agent-style runs (non-empty patch but zero detected edit calls), so a pair is used only if
every run with a non-empty source patch has >= 1 detected edit call. Variants: crash-coded runs excluded / included.
Difference = mean over failed runs - mean over successful runs, per flaky pair, averaged over pairs.
CI: 95% and 90% bootstrap over tasks (2,000 resamples). Equivalence (TOST at 5%) for binary rates: the 90% CI lies
inside +-5 pp.
"""
import collections, csv, json, random, statistics as st, sys

csv.field_size_limit(sys.maxsize)
FEAT, OUT = sys.argv[1:3]
pairs = collections.defaultdict(list)
for r in csv.DictReader(open(FEAT)):
    pairs[(r["agent_config_id"], r["instance_id"])].append(r)
pairs = {k: v for k, v in pairs.items() if len(v) == 5 and 0 < sum(x["resolved"] == "1" for x in v) < 5}


def valid(runs):
    return all(x["n_edit_calls"] not in ("", "0") for x in runs
               if x["patch_empty"] == "0" and x["n_src_files"] not in ("", "0"))


FEATS = {"tested_after_last_edit": True, "n_test_runs": False, "made_repro_script": True, "n_calls": False,
         "n_edit_calls": False}
res = {"n_flaky_pairs": len(pairs), "n_valid_pairs": sum(valid(v) for v in pairs.values()),
       "valid_pairs_by_scaffold": dict(collections.Counter(v[0]["scaffold"] for v in pairs.values() if valid(v))),
       "variants": {}}
rng = random.Random(0)
for variant in ("exclude_crash", "include_crash"):
    out = {}
    for f, binary in FEATS.items():
        by_task = collections.defaultdict(list)
        for (cfg, iid), runs in pairs.items():
            if not valid(runs):
                continue
            ok = [x for x in runs if variant == "include_crash" or x["crash"] != "1"]
            s = [float(x[f]) for x in ok if x["resolved"] == "1" and x[f] != ""]
            fl = [float(x[f]) for x in ok if x["resolved"] != "1" and x[f] != ""]
            if s and fl:
                by_task[iid].append(st.mean(fl) - st.mean(s))
        tasks = sorted(by_task)
        mean = lambda smp: st.mean(d for t in smp for d in by_task[t])
        b = sorted(mean([rng.choice(tasks) for _ in tasks]) for _ in range(2000))
        k = 100 if binary else 1
        d = {"diff": round(k * mean(tasks), 2), "ci95": [round(k * b[50], 2), round(k * b[1949], 2)],
             "ci90": [round(k * b[100], 2), round(k * b[1899], 2)], "n_pairs": sum(len(v) for v in by_task.values()),
             "n_tasks": len(tasks)}
        if binary:
            d["equivalent_within_5pp"] = -5 < k * b[100] and k * b[1899] < 5
        out[f] = d
    res["variants"][variant] = out
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))
