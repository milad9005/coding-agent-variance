"""Extract per-trajectory run length and outcome from SWE-rebench leaderboard parquet files.

Output: runs.csv with one row per trajectory (no trajectory text kept).
"""
import csv
import glob
import json
import sys

import pyarrow.parquet as pq

COLS = ["trajectory_id", "instance_id", "agent_config_id", "model", "scaffold",
        "reasoning_effort", "run_index", "resolved", "exit_status", "trajectory"]
OUT = ["trajectory_id", "instance_id", "agent_config_id", "model", "scaffold",
       "reasoning_effort", "run_index", "resolved", "exit_status",
       "tool_calls", "steps", "cost_usd", "total_tokens", "wall_time_s", "attempt"]


def main(data_glob: str, out_path: str) -> None:
    n = 0
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=OUT)
        w.writeheader()
        for path in sorted(glob.glob(data_glob)):
            pf = pq.ParquetFile(path)
            for rg in range(pf.num_row_groups):
                t = pf.read_row_group(rg, columns=COLS)
                for row in t.to_pylist():
                    traj = json.loads(row.pop("trajectory"))
                    usage = traj.get("usage") or {}
                    tokens = usage.get("tokens") or {}
                    row.update(
                        tool_calls=usage.get("tool_calls"),
                        steps=usage.get("steps"),
                        cost_usd=usage.get("cost_usd"),
                        total_tokens=tokens.get("total"),
                        wall_time_s=usage.get("wall_time_seconds"),
                        attempt=(traj.get("run") or {}).get("attempt"),
                    )
                    w.writerow(row)
                    n += 1
                del t
            print(f"{path}: total rows so far {n}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
