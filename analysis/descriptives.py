"""Descriptive numbers quoted in the paper's text (data sections, scaffold split, crash and timeout counts).

Usage: descriptives.py <derived_dir> <out.json>
  derived_dir data/derived with python_spring2026/{runs,features}.csv, multilingual_2026_07/{runs,features}.csv and
              tb2/{runs,runs_single}.csv (plain or .gz)
"""
import collections, csv, gzip, json, os, sys

DER, OUT = sys.argv[1:3]
csv.field_size_limit(sys.maxsize)
CRASH = {"error", "exit_context", "init", "missing_result_event"}
CLI = {"claude-code", "codex", "cursor"}
EXT = {".rs": "Rust", ".ts": "TypeScript", ".tsx": "TypeScript", ".java": "Java", ".go": "Go", ".py": "Python"}


def rows(path):
    p = path if os.path.exists(path) else path + ".gz"
    with (gzip.open(p, "rt") if p.endswith(".gz") else open(p)) as fh:
        yield from csv.DictReader(fh)


def pairs(runs, key="resolved"):
    g = collections.defaultdict(list)
    for r in runs:
        g[(r["agent_config_id"], r["instance_id"])].append(r[key] == "1")
    return {k: v for k, v in g.items() if len(v) == 5}


out = {}
for ds in ("python_spring2026", "multilingual_2026_07"):
    R = list(rows(f"{DER}/{ds}/runs.csv"))
    P = pairs(R)
    tasks = {r["instance_id"] for r in R}
    per_cfg = collections.Counter(c for c, _ in P)
    scaffold = {r["agent_config_id"]: r["scaffold"] for r in R}
    fam = lambda c: "cli" if scaffold[c] in CLI else ("swe_agent_style" if scaffold[c].startswith("swelike") else scaffold[c])
    by_fam = collections.defaultdict(lambda: [0, 0])
    for (c, _), v in P.items():
        by_fam[fam(c)][0] += 1; by_fam[fam(c)][1] += 0 < sum(v) < 5
    d = {"runs": len(R), "configs": len({r["agent_config_id"] for r in R}), "tasks": len(tasks),
         "configs_with_5_runs_on_at_least_106_tasks": sum(n >= 106 for n in per_cfg.values()),
         "configs_with_5_runs_on_all_tasks": sum(n == len(tasks) for n in per_cfg.values()),
         "pairs_with_5_runs": len(P), "distinct_model_strings": len({r["model"] for r in R}),
         "scaffolds": dict(collections.Counter(scaffold.values())),
         "flaky_share_by_scaffold_family": {f: {"pairs": n, "flaky_pct": round(100 * k / n, 1)} for f, (n, k) in by_fam.items()},
         "crash_coded_runs_resolved": sum(r["exit_status"] in CRASH and r["resolved"] == "1" for r in R)}
    if ds == "multilingual_2026_07":
        votes = collections.defaultdict(collections.Counter)
        for f in rows(f"{DER}/{ds}/features.csv"):
            for p in (f.get("src_files") or "").split(";"):
                lang = EXT.get(os.path.splitext(p.strip())[1])
                if lang:
                    votes[f["instance_id"]][lang] += 1
        d["tasks_by_language_from_edited_files"] = dict(collections.Counter(v.most_common(1)[0][0] for v in votes.values()))
        d["tasks_without_language_vote"] = len(tasks - set(votes))
    out[ds] = d

T = list(rows(f"{DER}/tb2/runs.csv"))
TP = pairs(T)
to = [r for r in T if r["timed_out"] == "1"]
single = pairs(rows(f"{DER}/tb2/runs_single.csv"))
out["terminal_bench2"] = {"trials": len(T), "configs": len({r["agent_config_id"] for r in T}),
                          "tasks": len({r["instance_id"] for r in T}), "pairs_with_5_runs": len(TP),
                          "timed_out_pct_of_trials": round(100 * len(to) / len(T), 1),
                          "timed_out_trials_passing_pct": round(100 * sum(r["resolved"] == "1" for r in to) / len(to), 1),
                          "single_job_configs": len({c for c, _ in single})}
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps(out, indent=1))
