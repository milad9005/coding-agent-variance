"""Post hoc: majority vote over judge picks (judges x orders); ties averaged. Same weighting as judge_eval.py.
Usage: judge_vote.py <items.jsonl> <selector_gains.csv> <out.json> picks.jsonl[:rev] ...   (':rev' = reversed order)
"""
import collections, csv, json, random, sys
items = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[1])}
sel = {f'{r["config"]}|{r["instance_id"]}': r for r in csv.DictReader(open(sys.argv[2]))}
N = len(sel); gap = sum(float(r["oracle"]) for r in sel.values()) / N
F = collections.Counter(r["config"] for r in sel.values() if 0 < int(r["n_ok"]) < 5)
files = []
for a in sys.argv[4:]:
    p, _, rev = a.partition(":")
    files.append(({json.loads(l)["id"]: json.loads(l).get("pick") for l in open(p)}, rev == "rev"))
gains = {}
for i, it in items.items():
    labs = [c["label"] for c in it["candidates"]]
    votes = collections.Counter()
    for picks, rev in files:
        p = picks.get(i)
        if p and rev:
            p = labs[len(labs) - 1 - "ABCDE".index(p)] if "ABCDE".index(p) < len(labs) else None
        if p:
            votes[p] += 1
    if not votes:
        gains[i] = 0.0; continue
    top = max(votes.values()); win = [l for l in labs if votes[l] == top]
    gains[i] = sum(c["ok_mean"] for c in it["candidates"] if c["label"] in win) / len(win) - it["group_ok_mean"]
tasks = sorted({it["instance_id"] for it in items.values()})
bt = collections.defaultdict(list)
for i, it in items.items():
    bt[it["instance_id"]].append(i)
def w(sample):
    pc = collections.defaultdict(list)
    for t in sample:
        for i in bt[t]:
            pc[items[i]["config"]].append(gains[i])
    return sum(F[c] * sum(v) / len(v) for c, v in pc.items()) / N
rng = random.Random(0)
bs = sorted(w([rng.choice(tasks) for _ in tasks]) for _ in range(2000))
res = {"voters": len(files), "gain_pp": round(100 * w(tasks), 2), "share": round(w(tasks) / gap, 3),
       "share_ci": [round(bs[50] / gap, 3), round(bs[1949] / gap, 3)]}
json.dump(res, open(sys.argv[3], "w"), indent=1); print(res)
