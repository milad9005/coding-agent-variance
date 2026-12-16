"""Contamination checks for the LLM judges, and the cost view (post hoc).

Usage: contamination.py <judge_dir> <derived_dir> <out_dir>
  judge_dir   release/judge: probe_{2026,old}_tasks.items.jsonl, probe_{2026,old}_tasks.<judge>.jsonl,
              probe_repo_created.json, <dataset>.items.jsonl.gz and the judge picks
  derived_dir data/derived: <dataset>/runs.csv (or runs.csv.gz)
  out_dir     results/contamination

Writes
  probe_2026_tasks.json, probe_old_tasks.json  file-recall probe hit rates (same scoring as memo_probe.py score)
  probe_did.json          (judge minus Opus 4.5) on 2026 tasks minus the same on SWE-bench Verified tasks, points
  probe_did_logodds.json  the same difference in differences on the log-odds scale
  probe_by_repo_age.json  probe hit rate by repository creation date (before 2025 or later)
  cost_and_probe_split.json  configs whose 5 runs plus a judge are matched by one run of another config at no
                          higher cost; judge recovery on groups whose task the probe hit or missed
The probe prompt and answer collection are in memo_probe.py; the answers are released, so no model calls are needed.
"""
import collections, csv, gzip, json, math, os, random, statistics as st, sys

J, DER, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
JUDGES = ("sonnet55", "gpt62", "opus45")
SETS = {"2026": "probe_2026_tasks", "old": "probe_old_tasks"}


def jl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        return [json.loads(l) for l in fh]


def dump(obj, name):
    json.dump(obj, open(os.path.join(OUT, name), "w"), indent=1)


probes = {k: {p["instance_id"]: p for p in jl(f"{J}/{v}.items.jsonl")} for k, v in SETS.items()}
answers = {k: {m: {a["instance_id"]: a.get("files") for a in jl(f"{J}/{SETS[k]}.{m}.jsonl")} for m in JUDGES}
           for k in SETS}
base = os.path.basename

# 1. hit rates (identical to memo_probe.py score)
for k, name in SETS.items():
    res = {"n_tasks": len(probes[k])}
    for m in JUDGES:
        hits = top1 = n = 0
        for iid, p in probes[k].items():
            fs = answers[k][m].get(iid)
            if fs is None:
                continue
            gold = {base(g) for g in p["gold"]}
            names = [base(str(f)) for f in fs]
            n += 1; hits += any(x in gold for x in names); top1 += bool(names) and names[0] in gold
        res[f"{name}.{m}.jsonl"] = {"n": n, "any_hit_pct": round(100 * hits / max(n, 1), 1),
                                    "top1_hit_pct": round(100 * top1 / max(n, 1), 1)}
    dump(res, f"{name}.json")


def hits(k, m):
    out = {}
    for i, p in probes[k].items():
        g = {base(x) for x in p["gold"]}
        n = [base(str(f)) for f in (answers[k][m].get(i) or [])]
        out[i] = (int(any(x in g for x in n)), int(bool(n) and n[0] in g))
    return out


H = {k: {m: hits(k, m) for m in JUDGES} for k in SETS}

# 2. difference in differences, points (2,000 task resamples per set)
rng = random.Random(0); out = {}
for m in ("sonnet55", "gpt62"):
    for j, lab in ((0, "any"), (1, "top1")):
        def did(a, b):
            d1 = sum(H["2026"][m][i][j] - H["2026"]["opus45"][i][j] for i in a) / len(a)
            d2 = sum(H["old"][m][i][j] - H["old"]["opus45"][i][j] for i in b) / len(b)
            return 100 * d1, 100 * d2, 100 * (d1 - d2)
        A, B = list(H["2026"][m]), list(H["old"][m])
        pt = did(A, B)
        bs = sorted(did([rng.choice(A) for _ in A], [rng.choice(B) for _ in B])[2] for _ in range(2000))
        out[f"{m}_{lab}"] = {"gap_2026": round(pt[0], 1), "gap_old": round(pt[1], 1), "did": round(pt[2], 1),
                             "ci": [round(bs[50], 1), round(bs[1949], 1)]}
dump(out, "probe_did.json")

# 3. the same on the log-odds scale (any hit), 0.5/n continuity correction
lo = lambda p, n: math.log((p + 0.5 / n) / (1 - p + 0.5 / n))
new = {m: {i: v[0] for i, v in H["2026"][m].items()} for m in JUDGES}
old = {m: {i: v[0] for i, v in H["old"][m].items()} for m in JUDGES}
rng = random.Random(0)
out = {"note": "difference in differences of probe hit rates, log-odds scale (judge minus Opus 4.5; 2026 tasks minus "
               "SWE-bench Verified), 0.5/n continuity correction, 2,000 bootstrap resamples"}
for m in ("sonnet55", "gpt62"):
    def did(a, b):
        pn = lambda mm: sum(new[mm][i] for i in a) / len(a); po = lambda mm: sum(old[mm][i] for i in b) / len(b)
        return (lo(pn(m), len(a)) - lo(pn("opus45"), len(a))) - (lo(po(m), len(b)) - lo(po("opus45"), len(b)))
    A, B = list(new[m]), list(old[m])
    bs = sorted(did([rng.choice(A) for _ in A], [rng.choice(B) for _ in B]) for _ in range(2000))
    out[m] = {"did_logodds": round(did(A, B), 2), "ci": [round(bs[50], 2), round(bs[1949], 2)]}
dump(out, "probe_did_logodds.json")

# 4. by repository age (creation date from the GitHub API, released as probe_repo_created.json)
created = json.load(open(f"{J}/probe_repo_created.json"))
P = probes["2026"]; res = {}
for name, cond in (("repo_before_2025", lambda d: d < "2025-01"), ("repo_2025_or_later", lambda d: d >= "2025-01")):
    S = [i for i, p in P.items() if cond(created[p["repo"]])]
    res[name] = {"n": len(S), **{m: round(100 * sum(new[m][i] for i in S) / len(S), 1) for m in JUDGES}}
dump(res, "probe_by_repo_age.json")

# 5. cost view and judge recovery split by probe hit
csv.field_size_limit(sys.maxsize)
out = {}
for ds in ("python_spring2026", "multilingual_2026_07"):
    path = f"{DER}/{ds}/runs.csv"
    fh = gzip.open(path + ".gz", "rt") if not os.path.exists(path) else open(path)
    g = collections.defaultdict(list); cost = collections.defaultdict(list)
    for r in csv.DictReader(fh):
        g[(r["agent_config_id"], r["instance_id"])].append(r["resolved"] == "1")
        try:
            x = float(r["cost_usd"])
        except ValueError:
            continue
        cost[r["agent_config_id"]].append(x)
    w, JC = 3.0, 0.09  # judge odds parameter (Table 4) and judge cost per group in USD
    cf = collections.defaultdict(list)
    for (c, t), v in g.items():
        if len(v) != 5:
            continue
        s = sum(v); cf[c].append((s / 5, (w * s) / (w * s + (5 - s)) if s else 0.0))
    rows = {c: (st.mean(x for x, _ in v), st.mean(y for _, y in v), st.mean(cost[c]))
            for c, v in cf.items() if cost.get(c) and st.mean(cost[c]) > 0.01}
    beaten = sum(any(p1d >= pj and kd <= 5 * k + JC for d, (p1d, _, kd) in rows.items() if d != c)
                 for c, (p1, pj, k) in rows.items())
    out[ds] = {"configs_with_cost": len(rows),
               "five_runs_plus_judge_beaten_by_one_run_of_another_config_at_no_higher_cost": beaten}
for m, files in (("sonnet55", ("claude.jsonl", "claude.perm.jsonl")), ("gpt62", ("gpt.jsonl", "gpt.perm.jsonl"))):
    hit = {i: bool(v) for i, v in new[m].items()}
    for ds in ("python_spring2026", "multilingual_2026_07"):
        items = {it["id"]: it for it in jl(f"{J}/{ds}.items.jsonl.gz")}
        o = [{d["id"]: d.get("pick") for d in jl(f"{J}/{ds}.{f}")} for f in files]
        acc = {True: [0, 0, 0], False: [0, 0, 0]}
        for i, it in items.items():
            t = it["instance_id"]
            if t not in hit or len(it["candidates"]) < 2:
                continue
            labs = [c["label"] for c in it["candidates"]]; acc[hit[t]][2] += 1
            for k, od in enumerate(o):
                p = od.get(i)
                if not p:
                    continue
                if k == 1:
                    p = labs[len(labs) - 1 - "ABCDE".index(p)]
                acc[hit[t]][0] += next(c["ok_mean"] for c in it["candidates"] if c["label"] == p) - it["group_ok_mean"]
                acc[hit[t]][1] += max(c["ok_mean"] for c in it["candidates"]) - it["group_ok_mean"]
        out[f"{m}_{ds}_probe_hit_vs_miss"] = {("hit" if h else "miss"): {"groups": n, "share": round(a / b, 2) if b else None}
                                             for h, (a, b, n) in acc.items()}
dump(out, "cost_and_probe_split.json")
print("contamination results written to", OUT)
