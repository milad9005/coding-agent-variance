"""C1 (flakiness), C3 (run length) and C7 (correlated failures) from a generic runs table.

Usage: core_stats.py <runs.csv> <out.json> [--length-col tool_calls] [--k 5]
Needs columns: instance_id, agent_config_id, resolved (0/1), and the length column (any cost unit).
Only (config, task) pairs with exactly k runs are used (extra runs are cut to the first k by run_index).
All CIs: 95% bootstrap over tasks (2,000 resamples, seed 0).
"""
import argparse, collections, csv, json, math, random, statistics as st, sys

csv.field_size_limit(sys.maxsize)
ap = argparse.ArgumentParser()
ap.add_argument("runs"); ap.add_argument("out")
ap.add_argument("--length-col", default="tool_calls"); ap.add_argument("--k", type=int, default=5)
ap.add_argument("--exclude-col", default=None, help="drop rows where this column is non-empty (C3 sensitivity)")
a = ap.parse_args()
K, NB = a.k, 2000

raw = collections.defaultdict(list)
for r in csv.DictReader(open(a.runs)):
    try:
        ln = float(r[a.length_col])
    except (ValueError, TypeError, KeyError):
        ln = None
    raw[(r["agent_config_id"], r["instance_id"])].append(
        (int(r.get("run_index") or 0), int(r["resolved"]) == 1, ln, bool(a.exclude_col and r.get(a.exclude_col))))
groups = {k: sorted(v)[:K] for k, v in raw.items() if len(v) >= K}
by_task = collections.defaultdict(dict)
for (c, i), v in groups.items():
    by_task[i][c] = v
tasks = sorted(by_task)
rng = random.Random(0)
boots = [[rng.choice(tasks) for _ in tasks] for _ in range(NB)]


def ci(f):
    vals = sorted(f(b) for b in boots)
    return [round(vals[int(.025 * NB)], 2), round(vals[int(.975 * NB) - 1], 2)]


# C1 -------------------------------------------------------------------------------------------
def c1(sample):
    p1, p5, fl, n = 0.0, 0.0, 0, 0
    for i in sample:
        for runs in by_task[i].values():
            s = sum(x[1] for x in runs)
            p1 += s / K; p5 += s > 0; fl += 0 < s < K; n += 1
    return 100 * p1 / n, 100 * p5 / n, 100 * fl / n


p1, p5, fl = c1(tasks)
def passk(sample, k):
    tot = n = 0
    for i in sample:
        for runs in by_task[i].values():
            c = sum(x[1] for x in runs)
            tot += 1 - math.comb(K - c, k) / math.comb(K, k); n += 1
    return 100 * tot / n


C1 = {"pass_at_k": {k: round(passk(tasks, k), 2) for k in range(1, K + 1)},
      "n_pairs": len(groups), "n_configs": len({c for c, _ in groups}), "n_tasks": len(tasks),
      "pass1": round(p1, 2), "pass5": round(p5, 2), "gap_pp": round(p5 - p1, 2), "flaky_share": round(fl, 2),
      "gap_ci": ci(lambda b: (lambda r: r[1] - r[0])(c1(b))), "flaky_ci": ci(lambda b: c1(b)[2])}


# C3: within a (config, task) pair, runs longer than the pair's median vs shorter --------------------
def c3(sample, flaky_only=False):
    lo, hi = [], []
    for i in sample:
        for runs in by_task[i].values():
            if flaky_only and not (0 < sum(x[1] for x in runs) < K):
                continue
            rs = [x for x in runs if x[2] is not None and not x[3]]
            if len(rs) < 2:
                continue
            med = st.median(x[2] for x in rs)
            L = [x[1] for x in rs if x[2] > med]; S = [x[1] for x in rs if x[2] < med]
            if L and S:
                hi.append(st.mean(L)); lo.append(st.mean(S))
    if not hi:
        return float("nan"), float("nan"), 0
    return 100 * st.mean(hi), 100 * st.mean(lo), len(hi)


h, l, n3 = c3(tasks)
C3 = {"skipped": "no length values"} if n3 == 0 else {"longer_pp": round(h, 2), "shorter_pp": round(l, 2), "diff_pp": round(h - l, 2), "n_pairs": n3,
      "diff_ci": ci(lambda b: (lambda r: r[0] - r[1])(c3(b))), "length_col": a.length_col,
      "excluded_by": a.exclude_col}
if n3:
    hf, lf, nf = c3(tasks, True)
    C3["flaky_pairs"] = {"longer_pp": round(hf, 2), "shorter_pp": round(lf, 2), "diff_pp": round(hf - lf, 2), "n_pairs": nf,
                         "diff_ci": ci(lambda b: (lambda r: r[0] - r[1])(c3(b, True)))}

    # hazard view: success of runs still running at c x (config median) vs the pair's average run, flaky pairs
    med_cfg = {}
    for c in {c for c, _ in groups}:
        ls = [x[2] for (cc, _), v in groups.items() if cc == c for x in v if x[2] is not None]
        med_cfg[c] = st.median(ls) if ls else None

    def hazard(sample, mult):
        d = []
        for i in sample:
            for c, runs in by_task[i].items():
                if med_cfg.get(c) is None or not (0 < sum(x[1] for x in runs) < K):
                    continue
                long = [x[1] for x in runs if x[2] is not None and x[2] > mult * med_cfg[c]]
                if long:
                    d.append(st.mean(long) - st.mean(x[1] for x in runs))
        return 100 * st.mean(d) if d else float("nan"), len(d)

    C3["hazard_flaky"] = {}
    for mult in (0.5, 1.0, 1.5, 2.0):
        v, nn = hazard(tasks, mult)
        if nn:
            C3["hazard_flaky"][f"{mult}x"] = {"still_running_minus_pair_mean_pp": round(v, 2), "n_pairs": nn,
                                              "ci": ci(lambda b: hazard(b, mult)[0])}

# C7: at matched pass@1, k runs of one config vs one run from each of k different configs -----------
full = sorted(c for c in {c for c, _ in groups} if all(c in by_task[i] for i in tasks))
if len(full) < K:  # fall back to configs covering >= 90% of tasks
    full = sorted(c for c in {c for c, _ in groups} if sum(c in by_task[i] for i in tasks) >= .9 * len(tasks))


def c7(sample, draws=4000, seed=1):
    r = random.Random(seed)
    same = mixed = p1s = p1m = 0
    for _ in range(draws):
        i = r.choice(sample)
        avail = [c for c in full if c in by_task[i]]
        if len(avail) < K:
            continue
        c = r.choice(avail); runs = [x[1] for x in by_task[i][c]]
        same += max(runs); p1s += st.mean(runs)
        picks = [r.choice(by_task[i][x])[1] for x in r.sample(avail, K)]
        mixed += max(picks); p1m += st.mean(picks)
    return 100 * same / draws, 100 * mixed / draws, 100 * p1s / draws, 100 * p1m / draws


s, m, ps, pm = c7(tasks, draws=20000)
vals = sorted((lambda r: r[1] - r[0])(c7(b, 2000, j)) for j, b in enumerate(boots[:500]))
C7 = {"n_configs": len(full), "same_config_pass1": round(ps, 2), "mixed_pass1": round(pm, 2),
      "same_config_passk": round(s, 2), "mixed_passk": round(m, 2), "gain_pp": round(m - s, 2),
      "gain_ci": [round(vals[12], 2), round(vals[487], 2)], "ci_note": "500 bootstrap resamples x 2,000 draws"}

res = {"C1": C1, "C3": C3, "C7": C7}
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res, indent=1))
