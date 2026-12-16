"""Test-flakiness control: how often does the same patch get different outcomes?

Usage: test_noise.py "<parquet glob>" <out.json>
Within each (config, task) pair, groups runs by whitespace-normalized patch text and counts groups of identical
non-empty patches whose resolved labels disagree. Also across configs on the same task.
"""
import collections, glob, json, sys
import pyarrow.parquet as pq

PAT, OUT = sys.argv[1:3]
same = collections.defaultdict(list)
for path in sorted(glob.glob(PAT)):
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["agent_config_id", "instance_id", "resolved", "model_patch"])
        for cfg, iid, res, patch in zip(*(t.column(i).to_pylist() for i in range(4))):
            norm = "\n".join(" ".join(l.split()) for l in (patch or "").splitlines() if l.strip())
            if norm:
                same[(iid, norm)].append((cfg, int(res) == 1))
dup = {k: v for k, v in same.items() if len(v) > 1}
within = [v for v in dup.values() if len({c for c, _ in v}) < len(v)]
res = {"identical_patch_groups": len(dup), "runs_in_them": sum(len(v) for v in dup.values()),
       "groups_with_disagreeing_labels": sum(len({o for _, o in v}) > 1 for v in dup.values()),
       "runs_with_label_disagreeing_with_an_identical_patch": sum(len(v) for v in dup.values() if len({o for _, o in v}) > 1)}
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res))
