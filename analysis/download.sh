#!/usr/bin/env bash
# Download one config of nebius/SWE-rebench-leaderboard-trajectories (CC-BY-4.0) into data/swe-rebench/<config>/.
# Usage: analysis/download.sh <config>   (python_spring2026: 37 files, ~480 MB; multilingual_2026_07: 9 files, ~195 MB)
# Delete the folder after the analysis; derived tables are enough to rerun most steps.
set -euo pipefail
CFG="$1"
# Pinned to the revision used in the paper (downloaded 2026-12-14); override with REV=main for the latest.
REV="${REV:-ed7fa382d5a6bbdd1524a0fde184f76fc88982e8}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data/swe-rebench/$CFG"
mkdir -p "$DEST"
FILES=$(curl -s "https://huggingface.co/api/datasets/nebius/SWE-rebench-leaderboard-trajectories/revision/$REV" \
  | python3 -I -c "import sys,json;print('\n'.join(s['rfilename'] for s in json.load(sys.stdin)['siblings'] if s['rfilename'].startswith('data/$CFG/')))")
for f in $FILES; do
  out="$DEST/$(basename "$f")"
  [ -s "$out" ] || curl -sL -m 900 -o "$out" "https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard-trajectories/resolve/$REV/$f"
done
ls "$DEST" | wc -l
du -sh "$DEST"
