"""M2 v2: score LLM-judge picks against hidden-test outcomes.

Usage:
  judge_eval.py <items.jsonl> <selector_gains.csv> <out.json> NAME:FAMILY=picks.jsonl[,picks_reversed.jsonl] ...
  e.g. sonnet55:claude=py.claude.jsonl,py.claude.perm.jsonl  gpt62:gpt=py.gpt.jsonl

Estimator (stratified by config, because groups were sampled about equally per config):
  overall gain = (1 / N_pairs) * sum_c F_c * mean gain over the judged flaky groups of config c
  share        = overall gain / mean oracle gap over all pairs
  F_c = number of flaky groups of config c; N_pairs and the gap come from selector_gains.csv (all pairs).
Gain of a pick = success of the picked candidate - mean success of the group's 5 runs.
With two orders (original and reversed), a group's gain is the average over the two orders (order-debiased).
A missing pick (no valid answer) counts as a random pick (gain 0) and is reported.
CIs: 95% bootstrap resampling tasks among the judged groups (2,000 resamples); F_c, N_pairs and gap fixed.
Comparators on the same groups: largest patch and random non-empty run, from selector_gains.csv.
"""
import collections, csv, json, random, sys

items = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[1])}
sel = {f'{r["config"]}|{r["instance_id"]}': r for r in csv.DictReader(open(sys.argv[2]))}
OUT = sys.argv[3]
judges = {}
for spec in sys.argv[4:]:
    name_fam, paths = spec.split("=", 1)
    name, fam = name_fam.split(":")
    judges[name] = (fam, paths.split(","))

N = len(sel)
gap = sum(float(r["oracle"]) for r in sel.values()) / N
F = collections.Counter(r["config"] for r in sel.values() if 0 < int(r["n_ok"]) < 5)


def load(path):
    out = {}
    for l in open(path):
        d = json.loads(l)
        out[d["id"]] = d
    return out


def cand_gain(item, label, reversed_order=False):
    for c in item["candidates"]:
        lab = c["label"]
        if reversed_order:  # reversed file relabels; map back through orig_label stored in the perm items
            lab = c.get("rev_label", lab)
        if lab == label:
            return c["ok_mean"] - item["group_ok_mean"]
    return None


# reversed-order items: label k of the reversed file is candidate n-1-k of the original
def rev_to_orig(item, label):
    labs = [c["label"] for c in item["candidates"]]
    if label not in "ABCDE"[:len(labs)]:
        return None
    return labs[len(labs) - 1 - "ABCDE".index(label)]


ids = sorted(items)
tasks = sorted({items[i]["instance_id"] for i in ids})
by_task = collections.defaultdict(list)
for i in ids:
    by_task[items[i]["instance_id"]].append(i)
rng = random.Random(0)
boots = [[rng.choice(tasks) for _ in tasks] for _ in range(2000)]


n_c = collections.Counter(items[i]["config"] for i in ids)
W = {i: F[items[i]["config"]] / n_c[items[i]["config"]] for i in ids}   # inverse inclusion weight


def weighted(gains, sample_tasks):
    """Horvitz-Thompson total over sampled groups (inverse inclusion weights F_c / n_c), divided by N."""
    tot = sum(W[i] * gains[i] for t in sample_tasks for i in by_task[t] if i in gains)
    covered = sum(F[c] for c in {items[i]["config"] for i in gains})
    return tot / N, covered


def strat_ci(gains):
    """95% CI of the overall gain from the stratified-sampling variance, conditional on the panel (fixed F_c)."""
    per = collections.defaultdict(list)
    for i, g in gains.items():
        per[items[i]["config"]].append(g)
    var = 0.0
    for c, v in per.items():
        if len(v) > 1:
            m = sum(v) / len(v); s2 = sum((x - m) ** 2 for x in v) / (len(v) - 1)
            var += F[c] ** 2 * (1 - len(v) / F[c]) * s2 / len(v)
    g = weighted(gains, tasks)[0]; se = var ** 0.5 / N
    return [g - 1.96 * se, g + 1.96 * se]


oracle_all = {}


def subset_share(gains):
    """share of the oracle gain recovered within the same subset of groups (for family splits)."""
    sub = {i: oracle_all[i] for i in gains}
    g, _ = weighted(gains, tasks); o, _ = weighted(sub, tasks)
    bs = sorted(weighted(gains, b)[0] / max(weighted(sub, b)[0], 1e-9) for b in boots)
    return {"n_groups": len(gains), "share_of_subset_oracle": round(g / o, 3),
            "ci": [round(bs[50], 3), round(bs[1949], 3)]}


def summarize(gains, ref=None):
    g, covered = weighted(gains, tasks)
    bs = sorted(weighted(gains, b)[0] for b in boots)
    sc = strat_ci(gains)
    d = {"n_groups": len(gains), "flaky_groups_covered_share": round(covered / sum(F.values()), 3),
         "share_ci_stratified_conditional": [round(sc[0] / gap, 3), round(sc[1] / gap, 3)],
         "overall_gain_pp": round(100 * g, 2), "gain_ci": [round(100 * bs[50], 2), round(100 * bs[1949], 2)],
         "share": round(g / gap, 3), "share_ci": [round(bs[50] / gap, 3), round(bs[1949] / gap, 3)],
         "unweighted_flaky_gain_pp": round(100 * sum(gains.values()) / len(gains), 2)}
    if ref is not None:
        diff = {i: gains[i] - ref[i] for i in gains}
        dd = sorted(weighted(diff, b)[0] for b in boots)
        d["minus_largest_pp"] = round(100 * weighted(diff, tasks)[0], 2)
        d["minus_largest_ci"] = [round(100 * dd[50], 2), round(100 * dd[1949], 2)]
    return d


cfg_p1 = collections.defaultdict(list)
for r in sel.values():
    cfg_p1[r["config"]].append(int(r["n_ok"]) / 5)
cfg_p1 = {c: sum(v) / len(v) for c, v in cfg_p1.items()}
order_cfg = sorted(cfg_p1, key=cfg_p1.get)
tercile = {c: min(2, 3 * k // len(order_cfg)) for k, c in enumerate(order_cfg)}
largest = {i: float(sel[i]["largest"]) for i in ids}
oracle_all.update({i: float(sel[i]["oracle"]) for i in ids})
res = {"tercile_pass1_ranges": {f"T{t + 1}": [round(min(cfg_p1[c] for c in order_cfg if tercile[c] == t), 3),
                                               round(max(cfg_p1[c] for c in order_cfg if tercile[c] == t), 3)] for t in range(3)},
       "n_pairs": N, "gap_pp": round(100 * gap, 2), "n_flaky": sum(F.values()), "n_judged": len(ids),
       "n_tasks_judged": len(tasks),
       "n_trivial_single_candidate": sum(len(items[i]["candidates"]) == 1 for i in ids),
       "n_with_truncated_patch": sum(any("[patch truncated]" in c["patch"] for c in items[i]["candidates"]) for i in ids),
       "largest_patch": summarize(largest),
       "random_nonempty": summarize({i: float(sel[i]["random"]) for i in ids}),
       "oracle": summarize({i: float(sel[i]["oracle"]) for i in ids}),
       "judges": {}}

for name, (fam, paths) in judges.items():
    orders = [load(p) for p in paths]
    gains, missing, labels, agree = {}, 0, collections.Counter(), []
    for i in ids:
        item = items[i]; gs = []
        picks = []
        for k, o in enumerate(orders):
            p = o.get(i, {}).get("pick")
            if p and k == 1:
                p = rev_to_orig(item, p)
            picks.append(p)
            if p is None:
                missing += 1; gs.append(0.0)
            else:
                if k == 0:
                    labels[p] += 1
                gs.append(cand_gain(item, p))
        if len(picks) == 2 and all(picks) and len(item["candidates"]) > 1:
            agree.append(picks[0] == picks[1])
        gains[i] = sum(gs) / len(gs)
    fam_ids = [i for i in ids if fam in items[i]["model"].lower()]
    other = [i for i in ids if fam not in items[i]["model"].lower()]
    r = summarize(gains, largest)
    r.update({"family": fam, "orders": len(orders), "missing_picks": missing,
              "first_order_label_counts": dict(sorted(labels.items())),
              "order_agreement": round(sum(agree) / len(agree), 3) if agree else None,
              "same_family_agents": subset_share({i: gains[i] for i in fam_ids}) if len(fam_ids) >= 10 else None,
              "other_agents": subset_share({i: gains[i] for i in other}) if len(other) >= 10 else None,
              "largest_same_family": subset_share({i: largest[i] for i in fam_ids}) if len(fam_ids) >= 10 else None,
              "by_config_strength_tercile": {f"T{t + 1}": subset_share({i: gains[i] for i in ids if tercile[items[i]["config"]] == t})
                                             for t in range(3)},
              "largest_by_tercile": {f"T{t + 1}": subset_share({i: largest[i] for i in ids if tercile[items[i]["config"]] == t})
                                     for t in range(3)},
              "truncated_groups": subset_share({i: gains[i] for i in ids if any("[patch truncated]" in c["patch"] for c in items[i]["candidates"])}),
              "untruncated_groups": subset_share({i: gains[i] for i in ids if not any("[patch truncated]" in c["patch"] for c in items[i]["candidates"])})})
    if len(orders) == 2:
        for k in (0, 1):
            gk = {}
            for i in ids:
                p = orders[k].get(i, {}).get("pick")
                p = rev_to_orig(items[i], p) if (p and k == 1) else p
                gk[i] = cand_gain(items[i], p) if p else 0.0
            r[f"order_{k}_only"] = summarize(gk)
    res["judges"][name] = r

json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "judges"}, indent=1))
for k, v in res["judges"].items():
    print(k, {x: v[x] for x in ("overall_gain_pp", "gain_ci", "share", "share_ci", "minus_largest_pp", "minus_largest_ci",
                                "missing_picks", "order_agreement")})
