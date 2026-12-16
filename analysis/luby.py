"""Offline kill test for Luby restarts on coding-agent runs (see prereg/01_restarts_luby.md).

Exact expected resolve rate per instance for each restart policy, with restarts
modelled as independent draws from the instance's observed runs.
"""
import collections
import csv
import functools
import hashlib
import json
import random
import statistics as st
import sys

CRASH = {"error", "exit_context", "init", "missing_result_event"}
BUDGET_MULTS = [1.0, 2.0, 3.0]
CUT_GRID = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
UNIT_GRID = [0.125, 0.25, 0.5, 1.0]
N_BOOT = 2000


def luby(i: int) -> int:
    """i-th term (1-based) of the Luby sequence 1,1,2,1,1,2,4,..."""
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    while True:
        if i == (1 << k) - 1:
            return 1 << (k - 1)
        i -= (1 << (k - 1)) - 1
        k = 1
        while (1 << k) - 1 < i:
            k += 1


def expected_success(runs, budget, schedule, retry_crash):
    """runs: list of (T, S, crash). schedule(k) -> attempt cap (None = all remaining)."""
    n = len(runs)

    @functools.lru_cache(maxsize=None)
    def v(rem, k):
        if rem <= 0:
            return 0.0
        cap = schedule(k)
        cap = rem if cap is None else min(cap, rem)
        total = 0.0
        for t, s, crash in runs:
            if t > cap:                       # aborted at the cutoff
                if cap >= rem:                # budget exhausted
                    continue
                total += v(rem - cap, k + 1)
            elif crash:                       # detectable failure
                if retry_crash:
                    total += v(rem - max(t, 1), k + 1)
            elif s:
                total += 1.0
            # else: stopped with a wrong answer -> 0
        return total / n

    return v(budget, 1)


def policy_value(runs, budget, name, param, med):
    if name == "B0":
        return expected_success(runs, budget, lambda k: None if k == 1 else 0, False)
    if name == "B1":
        return expected_success(runs, budget, lambda k: None, True)
    if name == "F":
        c = max(1, round(param * med))
        return expected_success(runs, budget, lambda k: c, True)
    if name == "L":
        u = max(1, round(param * med))
        return expected_success(runs, budget, lambda k: u * luby(k), True)
    raise ValueError(name)


def fold_of(iid):
    return int(hashlib.sha256(iid.encode()).hexdigest(), 16) % 2


def crossfit(inst_runs, budget, name, grid, med):
    """Choose param on one fold, evaluate on the other. Returns {iid: value}, chosen params."""
    iids = sorted(inst_runs)
    vals = {p: {i: policy_value(inst_runs[i], budget, name, p, med) for i in iids} for p in grid}
    out, chosen = {}, {}
    for f in (0, 1):
        train = [i for i in iids if fold_of(i) != f]
        best = max(grid, key=lambda p: st.mean(vals[p][i] for i in train))
        chosen[f] = best
        for i in iids:
            if fold_of(i) == f:
                out[i] = vals[best][i]
    return out, chosen


csv.field_size_limit(sys.maxsize)


def main(csv_path, out_path):
    rows = list(csv.DictReader(open(csv_path)))
    by_cfg = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["tool_calls"] in ("", None):
            continue
        by_cfg[r["agent_config_id"]][r["instance_id"]].append(
            (int(r["tool_calls"]), int(r["resolved"]) == 1, r["exit_status"] in CRASH))
    cfgs = {c: d for c, d in by_cfg.items()
            if st.mean(len(v) for v in d.values()) >= 4}

    results = {}
    per_inst = {}  # (cfg, B) -> {policy: {iid: value}}
    for c, inst_runs in sorted(cfgs.items()):
        med = st.median(t for v in inst_runs.values() for t, _, _ in v)
        results[c] = {"median_tool_calls": med}
        for bm in BUDGET_MULTS:
            budget = max(1, round(bm * med))
            pol = {
                "B0": {i: policy_value(r, budget, "B0", None, med) for i, r in inst_runs.items()},
                "B1": {i: policy_value(r, budget, "B1", None, med) for i, r in inst_runs.items()},
            }
            pol["F"], chF = crossfit(inst_runs, budget, "F", CUT_GRID, med)
            pol["L"], chL = crossfit(inst_runs, budget, "L", UNIT_GRID, med)
            per_inst[(c, bm)] = pol
            results[c][f"B={bm}x"] = {
                **{k: round(100 * st.mean(v.values()), 2) for k, v in pol.items()},
                "chosen_cut": chF, "chosen_unit": chL,
            }
        print(c, json.dumps({k: v for k, v in results[c].items() if k != "median_tool_calls"}), flush=True)

    # Pooled paired bootstrap over instances
    iids = sorted({i for d in cfgs.values() for i in d})
    rng = random.Random(0)
    pooled = {}
    for bm in BUDGET_MULTS:
        for pol in ("B0", "F", "L"):
            def stat(sample):
                ds = []
                for c in cfgs:
                    p = per_inst[(c, bm)]
                    xs = [p[pol][i] - p["B1"][i] for i in sample if i in p["B1"]]
                    if xs:
                        ds.append(st.mean(xs))
                return 100 * st.mean(ds)
            point = stat(iids)
            boots = sorted(stat([rng.choice(iids) for _ in iids]) for _ in range(N_BOOT))
            pooled[f"B={bm}x {pol}-B1"] = {
                "delta_pp": round(point, 2),
                "ci95": [round(boots[int(0.025 * N_BOOT)], 2), round(boots[int(0.975 * N_BOOT) - 1], 2)],
            }
    print(json.dumps(pooled, indent=1))
    json.dump({"configs": results, "pooled": pooled, "n_configs": len(cfgs)},
              open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
