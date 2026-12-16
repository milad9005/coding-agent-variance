"""Compare judges on the groups one judge answered (e.g. the Opus 4.5 clean-by-date judge, prereg 04 addendum).

Usage: judge_subset.py <items.jsonl> <selector_gains.csv> <out.json> REF=picks.jsonl NAME=orig.jsonl[,rev.jsonl] ...
The first judge (REF) defines the subset: groups where it returned a valid pick. All judges are scored with the
original candidate order only (REF has one order), so the comparison is like for like; the averaged-order value is
also reported for judges with two orders. Shares are relative to the oracle on the same subset, with inverse-inclusion
weights (F_c / n_c) as in judge_eval.py; CIs resample tasks; paired differences against REF.
"""
import collections, csv, json, random, sys

items = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[1])}
sel = {f'{r["config"]}|{r["instance_id"]}': r for r in csv.DictReader(open(sys.argv[2]))}
OUT = sys.argv[3]
specs = [a.split("=", 1) for a in sys.argv[4:]]
F = collections.Counter(r["config"] for r in sel.values() if 0 < int(r["n_ok"]) < 5)
ids_all = sorted(items)
n_c = collections.Counter(items[i]["config"] for i in ids_all)
W = {i: F[items[i]["config"]] / n_c[items[i]["config"]] for i in ids_all}


def load(p):
    return {json.loads(l)["id"]: json.loads(l).get("pick") for l in open(p)}


def gain(i, lab):
    return next(c["ok_mean"] for c in items[i]["candidates"] if c["label"] == lab) - items[i]["group_ok_mean"]


def rev_to_orig(i, lab):
    labs = [c["label"] for c in items[i]["candidates"]]
    return labs[len(labs) - 1 - "ABCDE".index(lab)]


ref_name, ref_path = specs[0]
ref = load(ref_path)
S = [i for i in ids_all if ref.get(i)]
tasks = sorted({items[i]["instance_id"] for i in S})
bt = collections.defaultdict(list)
for i in S:
    bt[items[i]["instance_id"]].append(i)
rng = random.Random(0)
boots = [[rng.choice(tasks) for _ in tasks] for _ in range(2000)]
oracle = {i: float(sel[i]["oracle"]) for i in S}


def share(g, sample):
    num = sum(W[i] * g[i] for t in sample for i in bt[t]); den = sum(W[i] * oracle[i] for t in sample for i in bt[t])
    return num / den


def summ(g, base=None):
    b = sorted(share(g, s) for s in boots)
    d = {"share": round(share(g, tasks), 3), "ci": [round(b[50], 3), round(b[1949], 3)]}
    if base is not None:
        diff = {i: g[i] - base[i] for i in S}
        bd = sorted(share(diff, s) for s in boots)
        d["minus_ref"] = round(share(diff, tasks), 3); d["minus_ref_ci"] = [round(bd[50], 3), round(bd[1949], 3)]
    return d


res = {"ref": ref_name, "n_groups": len(S), "n_tasks": len(tasks),
       "configs_covered": len({items[i]["config"] for i in S}), "judges": {}}
gref = {i: gain(i, ref[i]) for i in S}
res["judges"][ref_name] = summ(gref)
res["judges"]["largest_patch"] = summ({i: float(sel[i]["largest"]) for i in S}, gref)
for name, paths in specs[1:]:
    ps = [load(p) for p in paths.split(",")]
    g0 = {i: (gain(i, ps[0][i]) if ps[0].get(i) else 0.0) for i in S}
    res["judges"][name + "_order0"] = summ(g0, gref)
    if len(ps) == 2:
        g1 = {i: (gain(i, rev_to_orig(i, ps[1][i])) if ps[1].get(i) else 0.0) for i in S}
        res["judges"][name + "_avg_orders"] = summ({i: (g0[i] + g1[i]) / 2 for i in S}, gref)
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))
