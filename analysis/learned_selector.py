"""M1 (prereg 04): cross-fitted learned selector over per-run features.

Usage: learned_selector.py <features.csv> <runs.csv> <out.json> [selector_gains.csv]
v2: adds a conditional-logit model trained only on flaky groups (within-group softmax,
so it can only learn what separates siblings), and compares every model with the unified largest-patch rule from
selector_gains.csv using a paired bootstrap over tasks.
Picks, in each (config, task) group of 5 runs, the run with the highest predicted success.
Models are trained only on other tasks (5 folds grouped by instance_id). numpy only.
"""
import csv, json, math, random, sys, collections
import numpy as np

csv.field_size_limit(sys.maxsize)
FEAT, RUNS, OUT = sys.argv[1:4]

NUM_F = ["crash", "n_src_files", "n_test_files", "n_doc_files", "src_lines", "src_hunks", "patch_empty",
         "n_calls", "n_edit_calls", "n_test_runs", "tested_after_last_edit", "made_repro_script"]
NUM_R = ["tool_calls", "steps", "cost_usd", "total_tokens", "wall_time_s"]


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


feat = {r["trajectory_id"]: r for r in csv.DictReader(open(FEAT))}
runs = {r["trajectory_id"]: r for r in csv.DictReader(open(RUNS))}
exits = collections.Counter(r["exit_status"] for r in feat.values())
EXITS = [e for e, _ in exits.most_common(8)]

groups = collections.defaultdict(list)
for tid, f in feat.items():
    r = runs.get(tid, {})
    raw = [fnum(f.get(k)) for k in NUM_F] + [fnum(r.get(k)) for k in NUM_R]
    groups[(f["agent_config_id"], f["instance_id"])].append(
        {"ok": int(f["resolved"]) == 1, "raw": raw, "exit": f["exit_status"],
         "src_lines": fnum(f.get("src_lines")), "crash": f.get("crash") == "1", "empty": f.get("patch_empty") == "1"})
groups = {k: v for k, v in groups.items() if len(v) == 5}


def rows(g):
    """Absolute features (log1p, missing -> 0 + indicator), exit one-hot, within-group ranks."""
    raw = np.array([x["raw"] for x in g], dtype=float)
    miss = np.isnan(raw).astype(float)
    a = np.log1p(np.nan_to_num(np.clip(raw, 0, None), nan=0.0))
    ranks = np.zeros_like(a)
    for j in range(a.shape[1]):
        col = a[:, j]
        ranks[:, j] = np.array([(np.sum(col < v) + 0.5 * (np.sum(col == v) - 1)) / 4 for v in col])
    ex = np.array([[float(x["exit"] == e) for e in EXITS] for x in g])
    return np.hstack([a, miss, ranks, ex])


keys = sorted(groups)
X = np.vstack([rows(groups[k]) for k in keys])
y = np.array([x["ok"] for k in keys for x in groups[k]], dtype=float)
gid = np.repeat(np.arange(len(keys)), 5)
inst = sorted({k[1] for k in keys})
rng = random.Random(0)
rng.shuffle(inst)
fold_of_inst = {iid: i % 5 for i, iid in enumerate(inst)}
fold = np.repeat([fold_of_inst[k[1]] for k in keys], 5)


def standardize(tr, te):
    mu, sd = tr.mean(0), tr.std(0) + 1e-9
    return (tr - mu) / sd, (te - mu) / sd


def logistic(Xtr, ytr, Xte, lam=1.0, iters=25):
    Xtr = np.hstack([Xtr, np.ones((len(Xtr), 1))]); Xte = np.hstack([Xte, np.ones((len(Xte), 1))])
    w = np.zeros(Xtr.shape[1]); R = lam * np.eye(len(w)); R[-1, -1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xtr @ w))
        H = (Xtr * (p * (1 - p))[:, None]).T @ Xtr + R
        w -= np.linalg.solve(H, Xtr.T @ (p - ytr) + R @ w)
    return Xte @ w


def stumps(Xtr, ytr, Xte, rounds=300, lr=0.1):
    qs = [np.unique(np.quantile(Xtr[:, j], np.linspace(0.1, 0.9, 9))) for j in range(Xtr.shape[1])]
    base = math.log((ytr.mean() + 1e-6) / (1 - ytr.mean() + 1e-6))
    ftr = np.full(len(Xtr), base); fte = np.full(len(Xte), base)
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-ftr)); g = ytr - p; h = p * (1 - p) + 1e-9
        best = None
        for j, ths in enumerate(qs):
            for t in ths:
                m = Xtr[:, j] <= t
                gl, hl, gr, hr = g[m].sum(), h[m].sum(), g[~m].sum(), h[~m].sum()
                score = gl * gl / (hl + 1) + gr * gr / (hr + 1)
                if best is None or score > best[0]:
                    best = (score, j, t, gl / (hl + 1), gr / (hr + 1))
        _, j, t, vl, vr = best
        ftr += lr * np.where(Xtr[:, j] <= t, vl, vr); fte += lr * np.where(Xte[:, j] <= t, vl, vr)
    return fte


def condlogit(Xtr, ytr, Xte, lam=1.0, iters=400, lr=0.05):
    """within-group softmax over the 5 runs; trained on flaky groups only (rows come in blocks of 5)."""
    G = Xtr.reshape(-1, 5, Xtr.shape[1]); Y = ytr.reshape(-1, 5)
    keep = (Y.sum(1) > 0) & (Y.sum(1) < 5)
    G, Y = G[keep], Y[keep]
    T = Y / Y.sum(1, keepdims=True)
    w = np.zeros(Xtr.shape[1]); m = np.zeros_like(w); v = np.zeros_like(w)
    for it in range(1, iters + 1):
        z = G @ w; z -= z.max(1, keepdims=True)
        P = np.exp(z); P /= P.sum(1, keepdims=True)
        grad = -np.einsum("gi,gid->d", T - P, G) / len(G) + lam * w / len(G)
        m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad ** 2
        w -= lr * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.999 ** it)) + 1e-8)
    return Xte @ w


def crossfit(model):
    s = np.zeros(len(y))
    for k in range(5):
        tr, te = fold != k, fold == k
        a, b = standardize(X[tr], X[te])
        s[te] = model(a, y[tr], b)
    return s


def gains(score):
    out = []
    for g in range(len(keys)):
        sl = slice(5 * g, 5 * g + 5); sc, ok = score[sl], y[sl]
        picks = np.flatnonzero(sc == sc.max())
        out.append(ok[picks].mean() - ok.mean())
    return np.array(out)


def largest_src(g):
    cand = [i for i, x in enumerate(g) if not x["crash"] and not x["empty"]] or list(range(5))
    m = max(np.nan_to_num(g[i]["src_lines"]) for i in cand)
    return np.array([float(i in cand and np.nan_to_num(g[i]["src_lines"]) == m) for i in range(5)])


okm = y.reshape(-1, 5)
gap_vec = okm.max(1) - okm.mean(1)
flaky = (okm.sum(1) > 0) & (okm.sum(1) < 5)
B = np.random.default_rng(0)
boot_idx = [B.integers(0, len(keys), len(keys)) for _ in range(2000)]


def summarize(gv, ref=None):
    gap = gap_vec.mean()
    share = np.array([gv[i].mean() / gap_vec[i].mean() for i in boot_idx])
    gm = np.array([gv[i].mean() for i in boot_idx])
    fl = np.flatnonzero(flaky)
    d = {"gain_all_pp": 100 * gv.mean(), "gain_all_ci": [100 * np.quantile(gm, .025), 100 * np.quantile(gm, .975)],
         "gain_flaky_pp": 100 * gv[fl].mean(), "recovered_share": gv.mean() / gap,
         "recovered_share_ci": [np.quantile(share, .025), np.quantile(share, .975)]}
    if ref is not None:
        diff = np.array([(gv[i] - ref[i]).mean() for i in boot_idx])
        d["minus_largest_pp"] = 100 * (gv - ref).mean()
        d["minus_largest_ci"] = [100 * np.quantile(diff, .025), 100 * np.quantile(diff, .975)]
    return d


ref_scores = np.concatenate([largest_src(groups[k]) for k in keys])
ref = gains(ref_scores)
if len(sys.argv) > 4:  # unified largest-patch rule from selectors_v2.py
    sg = {(r["config"], r["instance_id"]): float(r["largest"]) for r in csv.DictReader(open(sys.argv[4]))}
    ref = np.array([sg[k] for k in keys])
    task_of = [k[1] for k in keys]
    tasks_u = sorted(set(task_of)); tix = collections.defaultdict(list)
    for gi, t in enumerate(task_of):
        tix[t].append(gi)
    rb = random.Random(1)
    boot_idx = [np.array([gi for _ in tasks_u for gi in tix[rb.choice(tasks_u)]]) for _ in range(2000)]

res = {"largest_rule": "unified (selectors_v2)" if len(sys.argv) > 4 else "src_lines", "n_groups": len(keys), "n_flaky": int(flaky.sum()), "pass1": 100 * y.mean(),
       "pass5": 100 * okm.max(1).mean(), "gap_pp": 100 * gap_vec.mean(), "n_features": X.shape[1],
       "largest": summarize(ref),
       "logistic": summarize(gains(crossfit(logistic)), ref),
       "boosted_stumps": summarize(gains(crossfit(stumps)), ref),
       "conditional_logit_flaky": summarize(gains(crossfit(condlogit)), ref)}
json.dump(res, open(OUT, "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=lambda v: round(float(v), 4)))
