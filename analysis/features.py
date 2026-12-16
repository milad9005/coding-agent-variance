"""Per-run, scaffold-independent features for the flaky-pair failure analysis.

Writes features.csv (one row per trajectory, no trajectory text).
"""
import csv
import glob
import json
import re
import sys

import os
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import is_doc_path, is_test_path, TEST_RE  # noqa: E402

COLS = ["trajectory_id", "instance_id", "agent_config_id", "scaffold", "run_index",
        "resolved", "exit_status", "trajectory", "model_patch"]
CRASH = {"error", "exit_context", "init", "missing_result_event"}
EDIT_TOOLS = {"edit", "write", "replace", "create", "multiedit", "str_replace_editor",
              "edit_file", "apply_patch", "insert"}
EDIT_CMD_RE = re.compile(r"apply_patch|sed -i|\bperl -pi\b|(cat|tee)\b[^|\n]*>\s*\S+\.py|open\([^)]*['\"]w")
REPRO_RE = re.compile(r"(repro|reproduce|debug|scratch)[\w-]*\.py")





def patch_stats(patch):
    files, cur = {}, None
    for line in (patch or "").splitlines():
        if line.startswith("diff --git "):
            m = re.match(r"diff --git a/(\S+) b/(\S+)", line)
            cur = m.group(2) if m else None
            if cur:
                files[cur] = [0, 0, 0]  # added, removed, hunks
        elif cur and line.startswith("@@"):
            files[cur][2] += 1
        elif cur and line.startswith("+") and not line.startswith("+++"):
            files[cur][0] += 1
        elif cur and line.startswith("-") and not line.startswith("---"):
            files[cur][1] += 1
    src = {f: v for f, v in files.items() if not is_test_path(f) and not is_doc_path(f)}
    tst = {f: v for f, v in files.items() if is_test_path(f)}
    doc = {f: v for f, v in files.items() if is_doc_path(f)}
    return {
        "src_files": "|".join(sorted(src)),
        "n_src_files": len(src),
        "n_test_files": len(tst),
        "n_doc_files": len(doc),
        "src_lines": sum(a + r for a, r, _ in src.values()),
        "src_hunks": sum(h for _, _, h in src.values()),
        "patch_empty": int(not files),
    }


def command_of(e):
    inp = e.get("input")
    if isinstance(inp, dict):
        return str(inp.get("command") or inp.get("cmd") or "")
    return str(inp or "")


def event_stats(traj):
    calls = [e for e in traj.get("events", []) if e.get("type") == "tool_call"]
    last_edit = last_test = -1
    n_test = n_edit = 0
    repro = 0
    for idx, e in enumerate(calls):
        tool = str(e.get("tool") or "").lower()
        cmd = command_of(e)
        if tool in EDIT_TOOLS or tool.startswith("edit") or EDIT_CMD_RE.search(cmd):
            n_edit += 1
            last_edit = idx
        if TEST_RE.search(cmd):
            n_test += 1
            last_test = idx
        if REPRO_RE.search(cmd) or REPRO_RE.search(str(e.get("input"))):
            repro = 1
    return {
        "n_calls": len(calls),
        "n_edit_calls": n_edit,
        "n_test_runs": n_test,
        "tested_after_last_edit": int(last_test > last_edit >= 0),
        "made_repro_script": repro,
    }


def main(data_glob, out_path):
    out = None
    n = 0
    with open(out_path, "w", newline="") as fh:
        for path in sorted(glob.glob(data_glob)):
            pf = pq.ParquetFile(path)
            for rg in range(pf.num_row_groups):
                for row in pf.read_row_group(rg, columns=COLS).to_pylist():
                    traj = json.loads(row.pop("trajectory"))
                    rec = {k: row[k] for k in COLS if k not in ("trajectory", "model_patch")}
                    rec["crash"] = int(row["exit_status"] in CRASH)
                    rec.update(patch_stats(row["model_patch"]))
                    rec.update(event_stats(traj))
                    if out is None:
                        out = csv.DictWriter(fh, fieldnames=list(rec))
                        out.writeheader()
                    out.writerow(rec)
                    n += 1
            print(f"{path}: {n}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
