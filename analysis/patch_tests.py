"""Kill tests (see prereg/02_omission_and_consensus.md): omission vs commission, and medoid selection.

Usage: python patch_tests.py "<parquet glob>" results.json
"""
import collections
import glob
import json
import random
import re
import statistics as st
import sys

import os
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import is_doc_path, is_test_path  # noqa: E402

CRASH = {"error", "exit_context", "init", "missing_result_event"}
N_BOOT = 2000





def parse(patch):
    """Return (edit_units, regions) for source files only."""
    units, regions = set(), set()
    cur = None
    for line in (patch or "").splitlines():
        if line.startswith("diff --git "):
            m = re.match(r"diff --git a/(\S+) b/(\S+)", line)
            f = m.group(2) if m else None
            cur = f if f and not is_test_path(f) and not is_doc_path(f) else None
            continue
        if cur is None:
            continue
        if line.startswith("@@"):
            m = re.match(r"@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@ ?(.*)", line)
            if m:
                ctx = m.group(2).strip()
                regions.add((cur, ctx if ctx else f"line~{int(m.group(1)) // 50}"))
            continue
        if line.startswith(("+++", "---")):
            continue
        if line[:1] in "+-":
            body = " ".join(line[1:].split())
            if not body or body.startswith("#"):
                continue
            units.add((cur, line[0], body))
    return units, regions


def jacc(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def boot_ci(xs, rng):
    b = sorted(st.mean(rng.choices(xs, k=len(xs))) for _ in range(N_BOOT))
    return [round(100 * b[int(.025 * N_BOOT)], 2), round(100 * b[int(.975 * N_BOOT) - 1], 2)]


def main(data_glob, out_path):
    pairs = collections.defaultdict(list)
    for path in sorted(glob.glob(data_glob)):
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["agent_config_id", "instance_id", "resolved",
                                               "exit_status", "model_patch"])
            for cfg, iid, res, ex, patch in zip(*(t.column(i).to_pylist() for i in range(5))):
                u, r = parse(patch)
                pairs[(cfg, iid)].append({"ok": int(res) == 1, "crash": ex in CRASH, "u": u, "r": r})
    pairs = {k: v for k, v in pairs.items() if len(v) == 5}
    flaky = {k: v for k, v in pairs.items() if 0 < sum(x["ok"] for x in v) < 5}
    print(f"pairs with 5 runs: {len(pairs)}, flaky: {len(flaky)}", flush=True)
    rng = random.Random(0)
    out = {"n_pairs": len(pairs), "n_flaky": len(flaky)}

    # Test 1: omission vs commission
    cats = collections.Counter()
    for runs in flaky.values():
        succ = [x for x in runs if x["ok"]]
        cnt = collections.Counter(reg for x in succ for reg in x["r"])
        core = {reg for reg, c in cnt.items() if c >= len(succ) / 2}
        union = set(cnt)
        for x in runs:
            if x["ok"] or x["crash"] or not x["r"]:
                continue
            rf = x["r"]
            if rf < core:
                cats["omission (strict subset of core regions)"] += 1
            elif rf == core:
                cats["same regions as core, different content"] += 1
            elif rf <= union:
                cats["within regions of successes, other combination"] += 1
            elif rf & union:
                cats["extra regions beyond any success"] += 1
            else:
                cats["disjoint from all successes"] += 1
    n1 = sum(cats.values())
    out["test1"] = {"n_failed_runs": n1, "shares": {k: [v, round(100 * v / n1, 1)] for k, v in cats.most_common()}}
    print("\nTEST 1 (non-crash failed runs with a source patch, flaky pairs):", n1)
    for k, (v, p) in out["test1"]["shares"].items():
        print(f"  {p:5.1f}%  {v:5d}  {k}")

    # Test 2a: attractors
    ss, ff, sf = [], [], []
    for runs in flaky.values():
        for i in range(5):
            for j in range(i + 1, 5):
                a, b = runs[i], runs[j]
                if a["crash"] or b["crash"] or not a["u"] or not b["u"]:
                    continue
                s = jacc(a["u"], b["u"])
                (ss if a["ok"] and b["ok"] else ff if not a["ok"] and not b["ok"] else sf).append(s)
    out["test2_similarity"] = {"success-success": round(st.mean(ss), 3), "fail-fail": round(st.mean(ff), 3),
                               "success-fail": round(st.mean(sf), 3), "n": [len(ss), len(ff), len(sf)]}
    print("\nTEST 2a mean patch similarity (Jaccard of edit units):", out["test2_similarity"])

    # Test 2b: medoid selection
    def medoid_gain(group):
        gains = []
        for runs in group.values():
            cand = [i for i, x in enumerate(runs) if x["u"]] or list(range(5))
            score = {i: st.mean(jacc(runs[i]["u"], runs[j]["u"]) for j in range(5) if j != i) for i in cand}
            best = max(score.values())
            picks = [i for i in cand if score[i] == best]
            pick_rate = st.mean(runs[i]["ok"] for i in picks)
            gains.append(pick_rate - st.mean(x["ok"] for x in runs))
        return gains

    for name, group in (("flaky", flaky), ("all", pairs)):
        g = medoid_gain(group)
        out[f"test2_medoid_{name}"] = {"gain_pp": round(100 * st.mean(g), 2), "ci95": boot_ci(g, rng), "n": len(g)}
        print(f"TEST 2b medoid vs random pick ({name}): {out[f'test2_medoid_{name}']}")
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
