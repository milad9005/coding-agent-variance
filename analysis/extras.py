"""Additional analyses (post hoc). Usage:
  extras.py swe <runs.csv> <selector_gains.csv> <items.jsonl> <out.json> NAME=orig.jsonl[,rev.jsonl] ...
  extras.py tb  <runs.csv> <out.json>
SWE: (1) selector and judge recovery by number of successes in the pair (1/5..4/5), share of the gap per regime;
     (2) judge discrimination as one odds parameter w (a correct candidate is w times as likely to be picked as a
         wrong one), MLE with a task bootstrap; (3) model-based judged gain for k = 2, 3, 5 runs under that w;
     (4) run-noise SD of a single-run benchmark score and runs per arm needed to detect 3 points;
     (5) deployment diversity: best config x5 vs top-5 configs x1, both chosen on half the tasks, scored on the other.
TB:  (4), (5), and retry-once-after-timeout vs a single run (expected success and spend).
"""
import collections, csv, json, math, random, statistics as st, sys

csv.field_size_limit(sys.maxsize)
mode = sys.argv[1]
rng = random.Random(0)


def load_pairs(path, extra=False):
    g = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        g[(r["agent_config_id"], r["instance_id"])].append(r)
    return {k: sorted(v, key=lambda r: int(r.get("run_index") or 0))[:5] for k, v in g.items() if len(v) >= 5}


def noise_and_power(pairs):
    by_cfg = collections.defaultdict(list)
    for (c, t), v in pairs.items():
        s = sum(r["resolved"] == "1" for r in v)
        by_cfg[c].append(s * (5 - s) / 20)          # unbiased p(1-p) from 5 draws
    sds = sorted(100 * math.sqrt(sum(v)) / len(v) for v in by_cfg.values() if len(v) >= 30)
    sd = st.median(sds)
    z = 1.96 + 0.84
    n_needed = math.ceil(2 * z * z * sd * sd / 9)   # two arms, detect 3 points
    detect5 = z * math.sqrt(2 * sd * sd / 5)
    return {"median_single_run_sd_pp": round(sd, 2), "sd_range": [round(sds[0], 2), round(sds[-1], 2)],
            "runs_per_arm_to_detect_3pp": n_needed, "detectable_with_5_runs_pp": round(detect5, 1)}


def deployment(pairs, splits=200):
    p = collections.defaultdict(dict); anyok = collections.defaultdict(dict)
    for (c, t), v in pairs.items():
        s = sum(r["resolved"] == "1" for r in v); p[c][t] = s / 5; anyok[c][t] = float(s > 0)
    tasks = sorted({t for d in p.values() for t in d})
    cfgs = [c for c in p if len(p[c]) >= 0.9 * len(tasks)]
    r = random.Random(1); out = []
    for _ in range(splits):
        tt = tasks[:]; r.shuffle(tt); tr, te = set(tt[: len(tt) // 2]), tt[len(tt) // 2:]
        score = {c: st.mean(p[c][t] for t in tr if t in p[c]) for c in cfgs}
        top = sorted(cfgs, key=score.get, reverse=True)[:5]
        best = top[0]
        te_ok = [t for t in te if all(t in p[c] for c in top)]
        a = st.mean(anyok[best][t] for t in te_ok)
        b = st.mean(1 - math.prod(1 - p[c][t] for c in top) for t in te_ok)
        out.append((a, b))
    a = st.mean(x for x, _ in out); b = st.mean(y for _, y in out)
    d = sorted(y - x for x, y in out)
    return {"best_config_x5": round(100 * a, 1), "top5_mix_x1": round(100 * b, 1), "diff": round(100 * (b - a), 1),
            "diff_2.5_97.5": [round(100 * d[5], 1), round(100 * d[194], 1)]}


if mode == "tb":
    pairs = load_pairs(sys.argv[2]); OUT = sys.argv[3]
    single = cost1 = retry = cost2 = 0.0; n = 0
    for v in pairs.values():
        ok = [r["resolved"] == "1" for r in v]; to = [r.get("timed_out") == "1" for r in v]
        T = [float(r["tool_calls"] or 0) for r in v]
        for i in range(5):
            n += 1; single += ok[i]; cost1 += T[i]
            if not to[i]:
                retry += ok[i]; cost2 += T[i]
            else:  # retry once; submit the second result (graded even if it also times out)
                retry += sum(ok) / 5; cost2 += T[i] + sum(T) / 5
    res = {"retry_once_after_timeout": {"single_run_pct": round(100 * single / n, 2), "retry_pct": round(100 * retry / n, 2),
                                        "gain_pp": round(100 * (retry - single) / n, 2), "spend_ratio": round(cost2 / cost1, 2)},
           "noise": noise_and_power(pairs), "deployment": deployment(pairs)}
    # task-bootstrap CI for the retry gain
    bt = collections.defaultdict(list)
    for (c, t), v in pairs.items():
        bt[t].append(v)
    tasks = sorted(bt); gs = []
    for _ in range(1000):
        sm = [rng.choice(tasks) for _ in tasks]; s1 = s2 = m = 0.0
        for t in sm:
            for v in bt[t]:
                ok = [r["resolved"] == "1" for r in v]; to = [r.get("timed_out") == "1" for r in v]
                for i in range(5):
                    m += 1; s1 += ok[i]; s2 += ok[i] if not to[i] else sum(ok) / 5
        gs.append(100 * (s2 - s1) / m)
    gs.sort(); res["retry_once_after_timeout"]["gain_ci"] = [round(gs[25], 2), round(gs[974], 2)]
    json.dump(res, open(OUT, "w"), indent=1); print(json.dumps(res, indent=1)); sys.exit()

# ---------------------------------------------------------------- SWE
runs_csv, sel_csv, items_path, OUT = sys.argv[2:6]
pairs = load_pairs(runs_csv)
sel = {f'{r["config"]}|{r["instance_id"]}': r for r in csv.DictReader(open(sel_csv))}
items = {json.loads(l)["id"]: json.loads(l) for l in open(items_path)}
judges = [a.split("=", 1) for a in sys.argv[6:]]
F = collections.Counter(r["config"] for r in sel.values() if 0 < int(r["n_ok"]) < 5)
ids = sorted(items); n_c = collections.Counter(items[i]["config"] for i in ids)
W = {i: F[items[i]["config"]] / n_c[items[i]["config"]] for i in ids}
res = {"noise": noise_and_power(pairs), "deployment": deployment(pairs)}

# (1) regimes, all pairs, heuristics
gap_tot = sum(float(r["oracle"]) for r in sel.values())
reg = {}
for k in (1, 2, 3, 4):
    S = [r for r in sel.values() if int(r["n_ok"]) == k]
    o = sum(float(r["oracle"]) for r in S)
    reg[f"{k}/5"] = {"share_of_gap_held": round(o / gap_tot, 3),
                     **{h: round(sum(float(r[h]) for r in S) / o, 3) for h in ("largest", "medoid", "random")}}
res["regimes_heuristics"] = reg


def load(p):
    return {json.loads(l)["id"]: json.loads(l).get("pick") for l in open(p)}


def rev_to_orig(i, lab):
    labs = [c["label"] for c in items[i]["candidates"]]
    return labs[len(labs) - 1 - "ABCDE".index(lab)]


res["judges"] = {}
for name, paths in judges:
    orders = [load(p) for p in paths.split(",")]
    obs = []  # (task, nc, nw, picked_correct) per pick
    gain = {}
    for i in ids:
        it = items[i]; cands = it["candidates"]
        if len(cands) < 2:
            continue
        nc = sum(c["ok_mean"] for c in cands); nw = len(cands) - nc
        gs = []
        for k, o in enumerate(orders):
            p = o.get(i)
            if not p:
                continue
            if k == 1:
                p = rev_to_orig(i, p)
            okp = next(c["ok_mean"] for c in cands if c["label"] == p)
            obs.append((it["instance_id"], nc, nw, okp)); gs.append(okp - it["group_ok_mean"])
        if gs:
            gain[i] = sum(gs) / len(gs)
    # regimes for the judge (subset-oracle shares, HT weights)
    jr = {}
    for k in (1, 2, 3, 4):
        S = [i for i in gain if round(5 * items[i]["group_ok_mean"]) == k]
        o = sum(W[i] * float(sel[i]["oracle"]) for i in S)
        jr[f"{k}/5"] = {"n": len(S), "share": round(sum(W[i] * gain[i] for i in S) / o, 3) if o else None}

    def mle(sample):
        lo, hi = -3.0, 4.0  # log w
        def dll(lw):
            w = math.exp(lw)
            return sum(y * 1 - (w * nc) / (w * nc + nw) for _, nc, nw, y in sample if nc > 0 and nw > 0)
        for _ in range(60):
            mid = (lo + hi) / 2
            if dll(mid) > 0:
                lo = mid
            else:
                hi = mid
        return math.exp((lo + hi) / 2)
    w = mle(obs)
    bt = collections.defaultdict(list)
    for o in obs:
        bt[o[0]].append(o)
    tk = sorted(bt)
    ws = sorted(mle([o for t in [rng.choice(tk) for _ in tk] for o in bt[t]]) for _ in range(300))

    # (3) model-based judged gain over pass@1 for k runs (all pairs; distinct candidates assumed)
    def judged_gain(k):
        tot = 0.0; n = 0
        for v in pairs.values():
            s = sum(r["resolved"] == "1" for r in v); n += 1
            e = 0.0
            for j in range(max(0, k - (5 - s)), min(k, s) + 1):
                pj = math.comb(s, j) * math.comb(5 - s, k - j) / math.comb(5, k)
                e += pj * ((w * j) / (w * j + (k - j)) if j else 0.0)
            tot += e - s / 5
        return round(100 * tot / n, 2)
    res["judges"][name] = {"w": round(w, 2), "w_ci": [round(ws[7], 2), round(ws[292], 2)], "regimes": jr,
                           "model_judged_gain_pp": {f"k={k}": judged_gain(k) for k in (2, 3, 5)}}
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))
