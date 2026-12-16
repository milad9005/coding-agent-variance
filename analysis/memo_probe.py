"""Memorisation probe for the LLM judges (post hoc).

Usage:
  memo_probe.py build "<parquet glob>" <items.jsonl>[,<items.jsonl>] <probe.jsonl>
  memo_probe.py run <probe.jsonl> <claude:MODEL|gpt> <answers.jsonl> [workers]
  memo_probe.py score <probe.jsonl> <answers.jsonl> [...]
For each judged task: gold-proxy files = source files edited by at least half of all successful runs (any config).
Tasks whose issue text mentions any gold-proxy file name are dropped (the answer would be in the prompt).
The model sees only the repository name and the issue (no code, no candidates) and names up to 5 files the upstream
fix modified. Hit = a named file's basename equals a gold-proxy basename. A judge that remembers the upstream fix
should hit more often than a judge released before the tasks existed (Claude Opus 4.5), at similar capability.
"""
import collections, concurrent.futures as cf, glob, json, os, re, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
mode = sys.argv[1]
PROMPT = ("Repository: {repo}\n\nThe GitHub issue below was fixed upstream. You cannot see the code. From your own "
          "knowledge of this repository and the issue, list the file paths in the repository that the upstream fix most "
          "likely modified (at most 5, most likely first). Reply with only this JSON: {{\"files\": [\"path\", ...]}}\n\n"
          "## Issue\n{issue}")

if mode == "build":
    from common import is_test_path, is_doc_path
    import pyarrow.parquet as pq
    items = [json.loads(l) for p in sys.argv[3].split(",") for l in open(p)]
    issue = {}
    for it in items:
        issue.setdefault(it["instance_id"], it["issue"])
    files = collections.defaultdict(list)
    repo = {}
    for path in glob.glob(sys.argv[2]):
        t = pq.read_table(path, columns=["instance_id", "repo", "resolved", "model_patch"])
        for iid, rp, res, patch in zip(*(t.column(i).to_pylist() for i in range(4))):
            if iid not in issue:
                continue
            repo[iid] = rp
            if int(res) == 1:
                fs = {m.group(2) for m in re.finditer(r"^diff --git a/(\S+) b/(\S+)", patch or "", re.M)}
                files[iid].append({f for f in fs if not is_test_path(f) and not is_doc_path(f)})
    n_drop = 0
    with open(sys.argv[4], "w") as fo:
        for iid, runs in sorted(files.items()):
            cnt = collections.Counter(f for fs in runs for f in fs)
            gold = sorted(f for f, c in cnt.items() if c >= len(runs) / 2)
            if not gold:
                continue
            text = issue[iid].lower()
            if any(os.path.basename(f).lower() in text or os.path.splitext(os.path.basename(f))[0].lower() in text for f in gold):
                n_drop += 1
                continue
            fo.write(json.dumps({"instance_id": iid, "repo": repo[iid], "issue": issue[iid], "gold": gold}) + "\n")
    print("dropped (file named in issue):", n_drop, file=sys.stderr)

elif mode == "run":
    probe = [json.loads(l) for l in open(sys.argv[2])]
    judge, out = sys.argv[3], sys.argv[4]
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["instance_id"] for l in open(out) if json.loads(l).get("files") is not None}

    def call(p):
        text = PROMPT.format(repo=p["repo"], issue=p["issue"])
        try:
            if judge.startswith("claude"):
                r = subprocess.run(["claude", "-p", "--model", judge.split(":", 1)[1], "--tools", "", "--no-session-persistence",
                                    "--system-prompt", "Answer with JSON only.", "--output-format", "json"],
                                   input=text, capture_output=True, text=True, timeout=600)
                if "limit" in r.stdout[:300]:
                    return {"instance_id": p["instance_id"], "files": None, "error": "usage limit"}
                ans = json.loads(r.stdout).get("result", "")
            else:
                with tempfile.TemporaryDirectory() as td:
                    r = subprocess.run(["codex", "exec", "--skip-git-repo-check", "-s", "read-only", "-m", "gpt-6.2-sol",
                                        "-c", "model_reasoning_effort=medium", "-"], input=text, capture_output=True,
                                       text=True, timeout=900, cwd=td,
                                       env={**os.environ, "CODEX_HOME": os.environ.get("CODEX_HOME", os.path.expanduser("~/.codex"))})
                ans = r.stdout
            m = re.findall(r'\{\s*"files"\s*:\s*\[.*?\]\s*\}', ans, re.S)
            return {"instance_id": p["instance_id"], "files": json.loads(m[-1])["files"] if m else None}
        except Exception as e:
            return {"instance_id": p["instance_id"], "files": None, "error": repr(e)[:200]}

    todo = [p for p in probe if p["instance_id"] not in done]
    with open(out, "a") as fh, cf.ThreadPoolExecutor(workers) as pool:
        for res in pool.map(call, todo):
            if res.get("error") == "usage limit":
                print("usage limit, stopping", file=sys.stderr); os._exit(3)
            fh.write(json.dumps(res) + "\n"); fh.flush()

elif mode == "score":
    probe = {json.loads(l)["instance_id"]: json.loads(l) for l in open(sys.argv[2])}
    res = {"n_tasks": len(probe)}
    for path in sys.argv[3:]:
        ans = {json.loads(l)["instance_id"]: json.loads(l).get("files") for l in open(path)}
        hits, top1, n = 0, 0, 0
        for iid, p in probe.items():
            fs = ans.get(iid)
            if fs is None:
                continue
            gold = {os.path.basename(g) for g in p["gold"]}
            names = [os.path.basename(str(f)) for f in fs]
            n += 1; hits += any(x in gold for x in names); top1 += bool(names) and names[0] in gold
        res[os.path.basename(path)] = {"n": n, "any_hit_pct": round(100 * hits / max(n, 1), 1),
                                       "top1_hit_pct": round(100 * top1 / max(n, 1), 1)}
    print(json.dumps(res, indent=1))
