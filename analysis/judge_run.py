"""M2 (prereg 04): ask an LLM judge to pick one candidate patch per group. Resumable.

Usage: judge_run.py <items.jsonl> <claude|claude:<model>|gpt> <out.jsonl> [workers=2]
claude: Claude Sonnet 5.5 through `claude -p` (no tools, no session); claude:<model> picks another Claude model
        (claude:claude-opus-4-5 is the contamination control, prereg 04 addendum).
gpt:    gpt-6.2-sol (reasoning effort medium) through `codex exec` with the Codex profile in $CODEX_HOME, read-only sandbox.
"""
import concurrent.futures as cf, json, os, re, subprocess, sys, tempfile

ITEMS, JUDGE, OUT = sys.argv[1:4]
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 2

SYSTEM = ("You are an expert software engineer reviewing candidate fixes for a GitHub issue. "
          "You cannot run code. Answer with JSON only.")


def prompt(item):
    parts = ["## Issue\n", item["issue"].strip(), "\n\n## Candidate patches\n"]
    for c in item["candidates"]:
        parts += [f"\n### Candidate {c['label']}\n```diff\n{c['patch']}\n```\n"]
    labels = ", ".join(c["label"] for c in item["candidates"])
    parts += ["\n## Task\nThe candidates were written by the same coding agent in independent attempts. "
              "Hidden tests check whether the issue is resolved. Pick the single candidate most likely to "
              f"pass the hidden tests. Reply with only this JSON: {{\"pick\": \"<one of {labels}>\"}}"]
    return "".join(parts)


def call(item):
    labels = [c["label"] for c in item["candidates"]]
    if len(labels) == 1:
        return {"id": item["id"], "pick": labels[0], "trivial": True}
    p = prompt(item)
    for attempt in range(3):
        try:
            if JUDGE.startswith("claude"):
                model = JUDGE.split(":", 1)[1] if ":" in JUDGE else "claude-sonnet-5-5"
                r = subprocess.run(["claude", "-p", "--model", model, "--tools", "",
                                    "--no-session-persistence", "--system-prompt", SYSTEM, "--output-format", "json"],
                                   input=p, capture_output=True, text=True, timeout=600)
                if "limit" in r.stdout[:300] or "limit" in r.stderr[-300:]:
                    return {"id": item["id"], "pick": None, "error": "usage limit: " + (r.stdout[:200] or r.stderr[-200:])}
                d = json.loads(r.stdout)
                text, cost = d.get("result", ""), d.get("total_cost_usd")
            else:
                with tempfile.TemporaryDirectory() as td:
                    r = subprocess.run(["codex", "exec", "--skip-git-repo-check", "-s", "read-only",
                                        "-m", "gpt-6.2-sol", "-c", "model_reasoning_effort=medium", "-"],
                                       input=SYSTEM + "\n\n" + p, capture_output=True, text=True, timeout=900,
                                       cwd=td, env={**os.environ, "CODEX_HOME": os.environ.get("CODEX_HOME", os.path.expanduser("~/.codex"))})
                text, cost = r.stdout, None
            m = re.findall(r'\{\s*"pick"\s*:\s*"([A-E])"\s*\}', text)
            if m and m[-1] in labels:
                return {"id": item["id"], "pick": m[-1], "cost_usd": cost}
        except Exception as e:  # timeouts, bad JSON
            text = repr(e)
    return {"id": item["id"], "pick": None, "error": text[-300:]}


items = [json.loads(l) for l in open(ITEMS)]
done = set()
if os.path.exists(OUT):
    done = {json.loads(l)["id"] for l in open(OUT) if json.loads(l).get("pick")}
todo = [x for x in items if x["id"] not in done]
print(f"{JUDGE}: {len(done)} done, {len(todo)} to go", file=sys.stderr, flush=True)
with open(OUT, "a") as fh, cf.ThreadPoolExecutor(WORKERS) as pool:
    for i, res in enumerate(pool.map(call, todo)):
        if res.get("pick") is None and any(k in str(res.get("error", "")) for k in ("limit", "429", "rate")):
            print(f"{JUDGE}: usage limit hit, stopping (resumable)", file=sys.stderr, flush=True)
            os._exit(3)
        fh.write(json.dumps(res) + "\n"); fh.flush()
        if i % 20 == 0:
            print(f"{JUDGE}: {i + 1}/{len(todo)}", file=sys.stderr, flush=True)
