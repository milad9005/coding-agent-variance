"""Sanity baselines for medoid selection (not pre-registered; diagnostics only)."""
import collections, glob, random, statistics as st, sys
import pyarrow.parquet as pq
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from patch_tests import parse, jacc, CRASH, boot_ci

pairs = collections.defaultdict(list)
for path in sorted(glob.glob(sys.argv[1])):
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["agent_config_id", "instance_id", "resolved", "exit_status", "model_patch"])
        for cfg, iid, res, ex, patch in zip(*(t.column(i).to_pylist() for i in range(5))):
            u, r = parse(patch)
            pairs[(cfg, iid)].append({"ok": int(res) == 1, "crash": ex in CRASH, "u": u, "n": len(u)})
pairs = {k: v for k, v in pairs.items() if len(v) == 5}
flaky = {k: v for k, v in pairs.items() if 0 < sum(x["ok"] for x in v) < 5}
rng = random.Random(0)

def evaluate(name, chooser, group):
    g = []
    for runs in group.values():
        picks = chooser(runs)
        g.append(st.mean(runs[i]["ok"] for i in picks) - st.mean(x["ok"] for x in runs))
    print(f"  {name:48s} gain {100*st.mean(g):+5.2f} pp  CI {boot_ci(g, rng)}")

def valid(runs):
    v = [i for i, x in enumerate(runs) if x["u"] and not x["crash"]]
    return v or [i for i, x in enumerate(runs) if x["u"]] or list(range(5))

def argbest(runs, cand, key):
    best = max(key(i) for i in cand); return [i for i in cand if key(i) == best]

def medoid(runs, cand):
    return argbest(runs, cand, lambda i: st.mean(jacc(runs[i]["u"], runs[j]["u"]) for j in range(5) if j != i))

def medoid_valid_only(runs):
    cand = valid(runs)
    return argbest(runs, cand, lambda i: st.mean(jacc(runs[i]["u"], runs[j]["u"]) for j in cand if j != i) if len(cand) > 1 else 0)

choosers = {
    "random among non-crash, non-empty runs": valid,
    "smallest patch (non-crash, non-empty)": lambda r: argbest(r, valid(r), lambda i: -r[i]["n"]),
    "largest patch (non-crash, non-empty)": lambda r: argbest(r, valid(r), lambda i: r[i]["n"]),
    "medoid (pre-registered)": lambda r: medoid(r, [i for i, x in enumerate(r) if x["u"]] or list(range(5))),
    "medoid among non-crash, non-empty only": medoid_valid_only,
}
for gname, group in (("flaky", flaky), ("all", pairs)):
    print(f"{gname} pairs (n={len(group)}), pass@1 {100*st.mean(x['ok'] for v in group.values() for x in v):.1f}, "
          f"oracle pass@5 {100*st.mean(max(x['ok'] for x in v) for v in group.values()):.1f}")
    for name, ch in choosers.items():
        evaluate(name, ch, group)
