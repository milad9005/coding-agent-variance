"""Follow-up analyses for the LLM judges (post hoc).

Usage: judge_extras.py <items.jsonl> <selector_gains.csv> "<parquet glob>" <out.json> NAME=orig.jsonl,rev.jsonl ...
1. Date split: recovered share by task creation month (contamination check: older tasks are more likely to be in a
   judge's training data; if memorisation drove the gain, it should fall for the newest months).
2. Order agreement as a confidence signal: gain on groups where the two orders pick the same candidate vs not,
   and the policy "use the judge's pick when both orders agree, else the largest patch" (costs two calls).
Shares use the same inverse-inclusion weights as judge_eval.py and are relative to the oracle on the same subset.
"""
import collections, csv, glob, json, random, sys
import pyarrow.parquet as pq

items = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[1])}
sel = {f'{r["config"]}|{r["instance_id"]}': r for r in csv.DictReader(open(sys.argv[2]))}
month = {}
for f in glob.glob(sys.argv[3]):
    t = pq.read_table(f, columns=["instance_id", "task_month"])
    month.update(zip(*(t.column(i).to_pylist() for i in range(2))))
OUT = sys.argv[4]
F = collections.Counter(r["config"] for r in sel.values() if 0 < int(r["n_ok"]) < 5)
ids = sorted(items)
n_c = collections.Counter(items[i]["config"] for i in ids)
W = {i: F[items[i]["config"]] / n_c[items[i]["config"]] for i in ids}
oracle = {i: float(sel[i]["oracle"]) for i in ids}
largest = {i: float(sel[i]["largest"]) for i in ids}
tasks = sorted({items[i]["instance_id"] for i in ids})
bt = collections.defaultdict(list)
for i in ids:
    bt[items[i]["instance_id"]].append(i)
rng = random.Random(0)
boots = [[rng.choice(tasks) for _ in tasks] for _ in range(1000)]


def share(g, subset):
    def f(sample):
        num = sum(W[i] * g[i] for t in sample for i in bt[t] if i in subset)
        den = sum(W[i] * oracle[i] for t in sample for i in bt[t] if i in subset)
        return num / den if den else float("nan")
    b = sorted(x for x in (f(s) for s in boots) if x == x)
    return {"n": len(subset), "share": round(f(tasks), 3), "ci": [round(b[int(.025 * len(b))], 3), round(b[int(.975 * len(b)) - 1], 3)]}


def gain(it, lab):
    return next(c["ok_mean"] for c in it["candidates"] if c["label"] == lab) - it["group_ok_mean"]


def rev_to_orig(it, lab):
    labs = [c["label"] for c in it["candidates"]]
    return labs[len(labs) - 1 - "ABCDE".index(lab)]


res = {}
for spec in sys.argv[5:]:
    name, paths = spec.split("=")
    o, r = [{json.loads(l)["id"]: json.loads(l).get("pick") for l in open(p)} for p in paths.split(",")]
    g, agree = {}, set()
    for i in ids:
        a = o.get(i); b = r.get(i); b = rev_to_orig(items[i], b) if b else None
        ga = gain(items[i], a) if a else 0.0; gb = gain(items[i], b) if b else 0.0
        g[i] = (ga + gb) / 2
        if a and b and a == b and len(items[i]["candidates"]) > 1:
            agree.add(i)
    multi = {i for i in ids if len(items[i]["candidates"]) > 1}
    policy = {i: (g[i] if i in agree else largest[i]) for i in ids}
    months = sorted({month[items[i]["instance_id"]] for i in ids})
    res[name] = {
        "by_task_month": {m: share(g, {i for i in ids if month[items[i]["instance_id"]] == m}) for m in months},
        "orders_agree": share(g, agree), "orders_disagree": share(g, multi - agree),
        "agree_rate": round(len(agree) / len(multi), 3),
        "policy_agree_else_largest": share(policy, set(ids)), "judge_alone": share(g, set(ids)),
    }
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))
