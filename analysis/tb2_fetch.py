"""Fetch per-trial outcomes and times from the Terminal-Bench 2.0 leaderboard (prereg 05).

Usage: tb2_fetch.py <out_dir> [--labels-only]
Writes <out_dir>/trials.csv (one row per trial listed in a job's result.json) and keeps no raw files.
Uses curl (system Python here lacks CA certificates). Resumable: trial times are cached in times.jsonl.
"""
import concurrent.futures as cf, csv, json, os, subprocess, sys, time

OUT = sys.argv[1]
LABELS_ONLY = "--labels-only" in sys.argv
REPO = "harborframework/terminal-bench-2-leaderboard"
REV = os.environ.get("REV", "572b2614be2c0cb2527e14f5b1e4026f1072e6c1")  # revision used in the paper (fetched 2026-12-15)
API = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/"
RES = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"
ROOT = "submissions/terminal-bench/2.0"
os.makedirs(OUT, exist_ok=True)


def get(url, tries=6):
    for i in range(tries):
        p = subprocess.run(["curl", "-sL", "-m", "60", "-w", "\n%{http_code}", url], capture_output=True, text=True)
        body, _, code = p.stdout.rpartition("\n")
        if code == "200":
            return body
        time.sleep(min(60, 2 ** i * (5 if code == "429" else 1)))
    raise RuntimeError(f"{url} -> {code}")


def ls(path):
    return json.loads(get(API + path))


rows = []
for sub in ls(ROOT):
    if sub["type"] != "directory":
        continue
    cfg = sub["path"].split("/")[-1]
    for job in ls(sub["path"]):
        if job["type"] != "directory":
            continue
        try:
            res = json.loads(get(RES + job["path"] + "/result.json"))
        except Exception as e:  # job without a result file
            print("skip", job["path"], e, file=sys.stderr)
            continue
        for ev_name, ev in res.get("stats", {}).get("evals", {}).items():
            exc = {t: k for k, ts in ev.get("exception_stats", {}).items() for t in ts}
            for reward, trials in ev.get("reward_stats", {}).get("reward", {}).items():
                for t in trials:
                    rows.append({"config": cfg, "job": job["path"].split("/")[-1], "eval": ev_name,
                                 "task": t.rsplit("__", 1)[0], "trial": t, "reward": reward,
                                 "exception": exc.get(t, ""), "path": job["path"] + "/" + t})
    print(cfg, len(rows), file=sys.stderr, flush=True)

times = {}
cache = os.path.join(OUT, "times.jsonl")
if os.path.exists(cache):
    for line in open(cache):
        d = json.loads(line)
        if "error" not in d:  # failed fetches are retried on the next run
            times[d["path"]] = d


def trial_time(path):
    try:
        d = json.loads(get(RES + path + "/result.json"))
    except Exception as e:
        return {"path": path, "error": str(e)[:200]}
    a = d.get("agent_result") or {}
    ex = d.get("agent_execution") or {}
    return {"path": path, "started_at": d.get("started_at"), "finished_at": d.get("finished_at"),
            "agent_started_at": ex.get("started_at"), "agent_finished_at": ex.get("finished_at"),
            "n_input_tokens": a.get("n_input_tokens"), "n_output_tokens": a.get("n_output_tokens"),
            "cost_usd": a.get("cost_usd")}


if not LABELS_ONLY:
    todo = [r["path"] for r in rows if r["path"] not in times]
    with open(cache, "a") as fh, cf.ThreadPoolExecutor(6) as pool:
        for i, d in enumerate(pool.map(trial_time, todo)):
            times[d["path"]] = d; fh.write(json.dumps(d) + "\n")
            if i % 500 == 0:
                fh.flush(); print("times", i, len(todo), file=sys.stderr, flush=True)

keys = ["config", "job", "eval", "task", "trial", "reward", "exception", "started_at", "finished_at",
        "agent_started_at", "agent_finished_at", "n_input_tokens", "n_output_tokens", "cost_usd"]
with open(os.path.join(OUT, "trials.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, keys, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({**r, **times.get(r["path"], {})})
print("rows", len(rows), file=sys.stderr)
