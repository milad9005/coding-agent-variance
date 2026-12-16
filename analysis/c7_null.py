"""C7 v2: diversity gain, computed exactly, against an additive null.

Usage: c7_null.py <runs.csv> <out.json> [--k 5] [--nsim 200]
Question: with a budget of k runs at the same average pass@1, how much more coverage (pass@k) do you get by
drawing one run from each of k different configs instead of k runs of one config? And how much of that is
explained by main effects alone (task difficulty + config strength, additive logit, no interaction)?

- Observed same-config pass@k: share of (config, task) pairs with >= 1 success among their k runs.
- Observed mixed pass@k: exact average over all k-subsets of configs available on the task of
  1 - prod(1 - p_ic), with p_ic the pair's observed success rate (one random run from each config).
- Additive null: fit logit p_ic = a_i + b_c by maximum likelihood on the k-run counts, simulate k runs per pair
  from the fit (nsim times), recompute both statistics exactly as above. Excess = observed gain - null gain.
Within-pair serial dependence is not identifiable with exchangeable runs; this tests task-by-config interaction.
CIs: 95% bootstrap over tasks.
"""
import argparse, collections, csv, json, math, random, sys
import numpy as np

csv.field_size_limit(sys.maxsize)
ap = argparse.ArgumentParser()
ap.add_argument("runs"); ap.add_argument("out")
ap.add_argument("--k", type=int, default=5); ap.add_argument("--nsim", type=int, default=200)
a = ap.parse_args()
K = a.k

raw = collections.defaultdict(list)
for r in csv.DictReader(open(a.runs)):
    raw[(r["agent_config_id"], r["instance_id"])].append((int(r.get("run_index") or 0), int(r["resolved"]) == 1))
pairs = {k: sum(x[1] for x in sorted(v)[:K]) for k, v in raw.items() if len(v) >= K}
cfgs = sorted({c for c, _ in pairs}); tasks = sorted({i for _, i in pairs})
ntask = len(tasks)
cover = collections.Counter(c for c, _ in pairs)
cfgs = [c for c in cfgs if cover[c] >= 0.9 * ntask]          # same eligibility as core_stats
ci_ = {c: j for j, c in enumerate(cfgs)}; ti_ = {t: j for j, t in enumerate(tasks)}
S = np.full((ntask, len(cfgs)), np.nan)
for (c, i), s in pairs.items():
    if c in ci_:
        S[ti_[i], ci_[c]] = s
mask = ~np.isnan(S)


def esym(q, k):
    """elementary symmetric polynomial e_k of the values q."""
    e = np.zeros(k + 1); e[0] = 1.0
    for x in q:
        e[1:] = e[1:] + x * e[:-1]
    return e[k]


def stats(Smat, rows):
    """returns (same pass@k, mixed pass@k, pass@1) averaged over tasks in rows (with multiplicity)."""
    same = mixed = p1 = 0.0; n = 0
    for t in rows:
        m = mask[t]
        if m.sum() < K:
            continue
        s = Smat[t, m]
        same += np.mean(s > 0); p1 += np.mean(s / K)
        mixed += 1 - esym(1 - s / K, K) / math.comb(int(m.sum()), K)
        n += 1
    return 100 * same / n, 100 * mixed / n, 100 * p1 / n


def fit_additive(Smat, iters=60, rows_idx=None):
    A = np.zeros(ntask); B = np.zeros(len(cfgs))
    for _ in range(iters):
        for which in (0, 1):
            eta = A[:, None] + B[None, :]
            p = 1 / (1 + np.exp(-eta))
            g = np.where(mask, Smat - K * p, 0.0); h = np.where(mask, K * p * (1 - p), 0.0)
            if which == 0:
                A += g.sum(1) / (h.sum(1) + 1e-6); A = np.clip(A, -12, 12)
            else:
                B += g.sum(0) / (h.sum(0) + 1e-6); B -= B.mean()
    return 1 / (1 + np.exp(-(A[:, None] + B[None, :])))


def stats_rows(Smat, m):
    same = mixed = p1 = 0.0; n = 0
    for t in range(Smat.shape[0]):
        mm = m[t]
        if mm.sum() < K:
            continue
        sv = Smat[t, mm]
        same += np.mean(sv > 0); p1 += np.mean(sv / K)
        mixed += 1 - esym(1 - sv / K, K) / math.comb(int(mm.sum()), K); n += 1
    return 100 * same / n, 100 * mixed / n, 100 * p1 / n


def fit_on(Smat, m, iters=60):
    A = np.zeros(Smat.shape[0]); B = np.zeros(Smat.shape[1])
    for _ in range(iters):
        for which in (0, 1):
            p = 1 / (1 + np.exp(-(A[:, None] + B[None, :])))
            g = np.where(m, np.nan_to_num(Smat) - K * p, 0.0); h = np.where(m, K * p * (1 - p), 0.0)
            if which == 0:
                A += g.sum(1) / (h.sum(1) + 1e-6); A = np.clip(A, -12, 12)
            else:
                B += g.sum(0) / (h.sum(0) + 1e-6); B -= B.mean()
    return 1 / (1 + np.exp(-(A[:, None] + B[None, :])))


rows = list(range(ntask))
obs = stats(S, rows)
P = fit_additive(S)
rng = np.random.default_rng(0)
null = []
for _ in range(a.nsim):
    Ssim = np.where(mask, rng.binomial(K, P), np.nan)
    null.append(stats(Ssim, rows))
null = np.array(null)
r = random.Random(0)
boot = []
for _ in range(1000):
    b = [r.randrange(ntask) for _ in rows]
    s_, m_, _ = stats(S, b)
    boot.append(m_ - s_)
boot.sort()
gain = obs[1] - obs[0]
ngain = null[:, 1] - null[:, 0]
def allornone(Smat):
    v = Smat[mask]
    return 100 * float(np.mean((v == 0) | (v == K)))


res = {"levels": {"same_observed": round(obs[0], 2), "same_additive": round(float(null[:, 0].mean()), 2),
                  "mixed_observed": round(obs[1], 2), "mixed_additive": round(float(null[:, 1].mean()), 2),
                  "all_or_none_pairs_observed_pct": round(allornone(S), 1),
                  "all_or_none_pairs_additive_pct": round(float(np.mean([allornone(np.where(mask, rng.binomial(K, P), np.nan)) for _ in range(50)])), 1)},
       "n_configs": len(cfgs), "n_tasks": ntask, "pass1": round(obs[2], 2),
       "same_config_passk": round(obs[0], 2), "mixed_passk": round(obs[1], 2), "gain_pp": round(gain, 2),
       "gain_ci": [round(boot[25], 2), round(boot[974], 2)],
       "additive_null_gain_pp": round(float(ngain.mean()), 2),
       "additive_null_gain_range95": [round(float(np.quantile(ngain, .025)), 2), round(float(np.quantile(ngain, .975)), 2)],
       "excess_over_null_pp": round(gain - float(ngain.mean()), 2),
       "share_of_gain_from_interaction": round((gain - float(ngain.mean())) / gain, 3),
       "null_p_value": float(np.mean(ngain >= gain)), "null_exceedances": int(np.sum(ngain >= gain))}

# excess CI: resample tasks, refit the additive null on the resample, 20 simulations each
exc = []
for _ in range(200):
    b = [r.randrange(ntask) for _ in rows]
    Sb = S[b]; mb = mask[b]
    s_, m_, _ = stats_rows(Sb, mb)
    Pb = fit_on(Sb, mb)
    ng = []
    for _ in range(20):
        Ss = np.where(mb, rng.binomial(K, Pb), np.nan)
        a_, b_, _ = stats_rows(Ss, mb)
        ng.append(b_ - a_)
    exc.append((m_ - s_) - float(np.mean(ng)))
exc.sort()
res["excess_ci"] = [round(exc[5], 2), round(exc[194], 2)]
res["excess_share_note"] = "excess = coverage gain not reproduced by an additive logit (task + config) simulated with independent runs"
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res, indent=1))
