"""M2 (prereg 04): build LLM-judge inputs for a stratified sample of flaky (config, task) groups.

Usage: judge_inputs.py "<parquet glob>" <out.jsonl> [n=240]
Issue text = the shortest first user message seen for that task across all runs (least scaffold wrapping).
Candidates = distinct non-empty patches of the group's 5 runs, labelled A.. in a random order (seed 0),
each truncated to 12,000 characters. Outcomes are stored next to the candidates but never shown to judges.
"""
import collections, glob, json, random, sys
import pyarrow.parquet as pq

PAT, OUT = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 240
CAP = 12000

issue = {}
groups = collections.defaultdict(list)
for path in sorted(glob.glob(PAT)):
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["instance_id", "agent_config_id", "canonical_model", "run_index",
                                           "resolved", "exit_status", "model_patch", "trajectory"])
        for iid, cfg, model, ri, res, ex, patch, traj in zip(*(t.column(i).to_pylist() for i in range(8))):
            groups[(cfg, iid)].append({"run": ri, "ok": int(res) == 1, "exit": ex, "patch": (patch or "").strip(),
                                       "model": model})
            try:
                ev = json.loads(traj)["events"]
                msgs = next(e for e in ev if e.get("type") == "prompt")["messages"]
                u = next(m["content"] for m in msgs if m.get("role") == "user")
                if isinstance(u, list):
                    u = "\n".join(x.get("text", "") for x in u if isinstance(x, dict))
                if u and (iid not in issue or len(u) < len(issue[iid])):
                    issue[iid] = u
            except Exception:
                pass

groups = {k: sorted(v, key=lambda x: x["run"]) for k, v in groups.items() if len(v) == 5}
flaky = [k for k, v in groups.items() if 0 < sum(x["ok"] for x in v) < 5 and k[1] in issue]
rng = random.Random(0)
by_cfg = collections.defaultdict(list)
for k in sorted(flaky):
    by_cfg[k[0]].append(k)
for v in by_cfg.values():
    rng.shuffle(v)
sample, cfgs = [], sorted(by_cfg)
while len(sample) < min(N, len(flaky)):
    for c in cfgs:
        if by_cfg[c] and len(sample) < N:
            sample.append(by_cfg[c].pop())

n_trunc = 0
with open(OUT, "w") as fh:
    for cfg, iid in sample:
        runs = groups[(cfg, iid)]
        distinct = collections.OrderedDict()
        for x in runs:
            if x["patch"]:
                distinct.setdefault(x["patch"], []).append(x)
        items = list(distinct.items())
        rng.shuffle(items)
        cands = []
        for lab, (p, rs) in zip("ABCDE", items):
            n_trunc += len(p) > CAP
            shown = p if len(p) <= CAP else p[:CAP] + "\n... [patch truncated]"
            cands.append({"label": lab, "patch": shown, "runs": [r["run"] for r in rs],
                          "ok_mean": sum(r["ok"] for r in rs) / len(rs)})
        fh.write(json.dumps({"id": f"{cfg}|{iid}", "config": cfg, "instance_id": iid, "model": runs[0]["model"],
                             "issue": issue[iid], "group_ok_mean": sum(x["ok"] for x in runs) / 5,
                             "n_flaky_groups": len(flaky), "n_groups": len(groups), "candidates": cands}) + "\n")
print(f"groups {len(groups)} flaky {len(flaky)} sampled {len(sample)} truncated_patches {n_trunc}", file=sys.stderr)
