"""Failure taxonomy and paired feature differences in flaky (agent, task) pairs.

A pair is flaky if the same agent config solved the task in 1-4 of its 5 runs.
"""
import collections
import csv
import json
import random
import statistics as st
import sys

N_BOOT = 2000


csv.field_size_limit(sys.maxsize)


def main(path, out_path):
    rows = list(csv.DictReader(open(path)))
    pairs = collections.defaultdict(list)
    for r in rows:
        pairs[(r["agent_config_id"], r["instance_id"])].append(r)
    flaky = {k: v for k, v in pairs.items()
             if len(v) == 5 and 0 < sum(int(r["resolved"]) for r in v) < 5}
    print("flaky pairs:", len(flaky))

    # 1. Taxonomy of failed runs, using the successful runs of the same pair as reference
    tax = collections.Counter()
    tax_by_scaffold = collections.defaultdict(collections.Counter)
    succ_alone = collections.Counter()  # noise: is a success's location shared by other successes?
    for (cfg, iid), runs in flaky.items():
        succ = [r for r in runs if r["resolved"] == "1"]
        fail = [r for r in runs if r["resolved"] != "1"]
        succ_sets = [set(filter(None, r["src_files"].split("|"))) for r in succ]
        union = set().union(*succ_sets)
        for r in fail:
            files = set(filter(None, r["src_files"].split("|")))
            if r["crash"] == "1":
                cat = "crash / context exhausted"
            elif not files:
                cat = "no source change (empty or tests/docs only)"
            elif not files & union:
                cat = "wrong location (no file in common with any success)"
            elif files == union or files <= union:
                cat = "right files, wrong change"
            else:
                cat = "right files + extra files"
            tax[cat] += 1
            tax_by_scaffold[r["scaffold"]][cat] += 1
        if len(succ_sets) >= 2:
            for i, s in enumerate(succ_sets):
                others = set().union(*(x for j, x in enumerate(succ_sets) if j != i))
                succ_alone["disjoint from other successes" if s and not s & others else "shares a file"] += 1

    n_fail = sum(tax.values())
    taxonomy = {k: [v, round(100 * v / n_fail, 1)] for k, v in tax.most_common()}
    print("\nFailed runs in flaky pairs:", n_fail)
    for k, (v, p) in taxonomy.items():
        print(f"  {p:5.1f}%  {v:5d}  {k}")
    print("Noise check, successes vs other successes of the same pair:", dict(succ_alone))

    # 2. Paired differences (mean over failed runs minus mean over successful runs, per pair)
    feats = ["src_lines", "n_src_files", "src_hunks", "n_test_files", "n_doc_files",
             "n_calls", "n_test_runs", "tested_after_last_edit", "made_repro_script"]
    event_feats = {"n_calls", "n_test_runs", "tested_after_last_edit", "made_repro_script"}
    rng = random.Random(0)
    diffs = {}
    for f in feats:
        ds, succ_means = [], []
        for (cfg, iid), runs in flaky.items():
            if f in event_feats and runs[0]["scaffold"] == "junie":
                continue
            ok = [r for r in runs if r["crash"] != "1"]
            s = [float(r[f]) for r in ok if r["resolved"] == "1"]
            fl = [float(r[f]) for r in ok if r["resolved"] != "1"]
            if s and fl:
                ds.append(st.mean(fl) - st.mean(s))
                succ_means.append(st.mean(s))
        boots = sorted(st.mean(rng.choices(ds, k=len(ds))) for _ in range(N_BOOT))
        diffs[f] = {
            "success_mean": round(st.mean(succ_means), 3),
            "fail_minus_success": round(st.mean(ds), 3),
            "ci95": [round(boots[int(.025 * N_BOOT)], 3), round(boots[int(.975 * N_BOOT) - 1], 3)],
            "n_pairs": len(ds),
        }
    print("\nPaired (failed - successful) within flaky pairs, non-crash runs:")
    for f, d in diffs.items():
        print(f"  {f:24s} success={d['success_mean']:8.3f}  diff={d['fail_minus_success']:8.3f}  CI={d['ci95']}  n={d['n_pairs']}")

    json.dump({"n_flaky_pairs": len(flaky), "taxonomy": taxonomy,
               "taxonomy_by_scaffold": {k: dict(v) for k, v in tax_by_scaffold.items()},
               "success_location_noise": dict(succ_alone), "paired_diffs": diffs},
              open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
