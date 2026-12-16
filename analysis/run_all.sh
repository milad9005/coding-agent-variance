#!/usr/bin/env bash
# Reproduce every number in the paper (v2 analyses). Usage: analysis/run_all.sh
# Needs: data/swe-rebench/<config>/*.parquet (analysis/download.sh <config>) and data/derived/tb2/trials.csv
# (analysis/tb2_fetch.py data/derived/tb2). Judge picks are in release/judge/ (rerunning judges costs API money).
# Optional: GATE="<wrapper> --" prefixes every step (e.g. a job queue); PY selects the interpreter.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/.." && pwd)"; PY="${PY:-python3}"
GATE="${GATE-}"
run() { $GATE nice -n 10 "$PY" -I "$@"; }
for CFG in python_spring2026 multilingual_2026_07; do
  DATA="$ROOT/data/swe-rebench/$CFG"; DER="$ROOT/data/derived/$CFG"; OUT="$HERE/../results/$CFG"; mkdir -p "$DER" "$OUT"
  run "$HERE/extract.py" "$DATA/*.parquet" "$DER/runs.csv"
  run "$HERE/features.py" "$DATA/*.parquet" "$DER/features.csv"
  run "$HERE/luby2.py" "$DER/runs.csv" "$OUT/01b_restarts_v2.json"
  run "$HERE/core_stats.py" "$DER/runs.csv" "$OUT/06_core_stats.json"
  run "$HERE/c7_null.py" "$DER/runs.csv" "$OUT/07_c7_null.json"
  run "$HERE/selectors_v2.py" "$DATA/*.parquet" "$DER/selector_gains.csv" "$OUT/08_selectors_v2.json"
  run "$HERE/learned_selector.py" "$DER/features.csv" "$DER/runs.csv" "$OUT/05_learned_selector.json" "$DER/selector_gains.csv"
  run "$HERE/c4_v2.py" "$DATA/*.parquet" "$OUT/09_c4_v2.json"
  run "$HERE/c5_v2.py" "$DER/features.csv" "$OUT/10_c5_v2.json"
  run "$HERE/test_noise.py" "$DATA/*.parquet" "$OUT/11_test_noise.json"
  run "$HERE/continue_vs_fresh.py" "$DER/runs.csv" "$OUT/13_continue_vs_fresh.json"
  J="$HERE/../release/judge"
  run "$HERE/judge_eval.py" <(gunzip -c "$J/$CFG.items.jsonl.gz") "$DER/selector_gains.csv" "$OUT/12_judges.json" \
      "sonnet55:claude=$J/$CFG.claude.jsonl,$J/$CFG.claude.perm.jsonl" "gpt62:gpt=$J/$CFG.gpt.jsonl,$J/$CFG.gpt.perm.jsonl" \
      "opus45:claude=$J/$CFG.opus45.jsonl"
  JA=("sonnet55=$J/$CFG.claude.jsonl,$J/$CFG.claude.perm.jsonl" "gpt62=$J/$CFG.gpt.jsonl,$J/$CFG.gpt.perm.jsonl")
  run "$HERE/judge_vote.py" <(gunzip -c "$J/$CFG.items.jsonl.gz") "$DER/selector_gains.csv" "$OUT/12b_judge_vote.json" \
      "$J/$CFG.claude.jsonl" "$J/$CFG.claude.perm.jsonl:rev" "$J/$CFG.gpt.jsonl" "$J/$CFG.gpt.perm.jsonl:rev"
  run "$HERE/judge_extras.py" <(gunzip -c "$J/$CFG.items.jsonl.gz") "$DER/selector_gains.csv" "$DATA/*.parquet" "$OUT/14_judge_extras.json" "${JA[@]}"
  run "$HERE/extras.py" swe "$DER/runs.csv" "$DER/selector_gains.csv" <(gunzip -c "$J/$CFG.items.jsonl.gz") "$OUT/16_extras.json" \
      "${JA[@]}" "opus45=$J/$CFG.opus45.jsonl"
  run "$HERE/judge_subset.py" <(gunzip -c "$J/$CFG.items.jsonl.gz") "$DER/selector_gains.csv" "$OUT/17_opus_same_groups.json" \
      "opus45=$J/$CFG.opus45.jsonl" "${JA[@]}"
done
NP="$ROOT/data/derived/multilingual_nonpy"; OUT="$HERE/../results/multilingual_nonpy"; mkdir -p "$OUT"
run "$HERE/make_nonpy.py" "$ROOT/data/swe-rebench/multilingual_2026_07/*.parquet" "$ROOT/data/derived/multilingual_2026_07" "$NP"
run "$HERE/core_stats.py" "$NP/runs.csv" "$OUT/06_core_stats.json"
run "$HERE/c7_null.py" "$NP/runs.csv" "$OUT/07_c7_null.json"
TB="$ROOT/data/derived/tb2"; OUT="$HERE/../results/terminal_bench2"; mkdir -p "$OUT"
run "$HERE/tb2_to_runs.py" "$TB/trials.csv" "$TB/runs.csv"
run "$HERE/core_stats.py" "$TB/runs.csv" "$OUT/06_core_stats.json"
run "$HERE/core_stats.py" "$TB/runs.csv" "$OUT/06_core_stats_notimeout.json" --exclude-col timed_out
run "$HERE/c7_null.py" "$TB/runs.csv" "$OUT/07_c7_null.json"
run "$HERE/luby2.py" "$TB/runs.csv" "$OUT/01b_restarts_v2.json"
run "$HERE/continue_vs_fresh.py" "$TB/runs.csv" "$OUT/13_continue_vs_fresh.json"
run "$HERE/extras.py" tb "$TB/runs.csv" "$OUT/16_extras.json"
run "$HERE/tb2_to_runs.py" "$TB/trials.csv" "$TB/runs_single.csv" --single-job
mkdir -p "$HERE/../results/terminal_bench2_single"
run "$HERE/core_stats.py" "$TB/runs_single.csv" "$HERE/../results/terminal_bench2_single/06_core_stats.json"
run "$HERE/c7_null.py" "$TB/runs_single.csv" "$HERE/../results/terminal_bench2_single/07_c7_null.json"
run "$HERE/contamination.py" "$HERE/../release/judge" "$ROOT/data/derived" "$HERE/../results/contamination"
run "$HERE/descriptives.py" "$ROOT/data/derived" "$HERE/../results/descriptives.json"
run "$HERE/figures.py" "$HERE/../results" "$HERE/../paper"
